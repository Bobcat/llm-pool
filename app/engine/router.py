from __future__ import annotations

from dataclasses import replace
import gc
from importlib import import_module
import threading
import time

from app.config import AppSettings
from app.config import ModelSettings
from app.schemas import AdminLoadRequest
from app.schemas import EngineResult
from app.schemas import ResponseMetrics
from app.schemas import ResponseRequest

from .common import LOGGER
from .common import _empty_cuda_allocator_cache
from .common import _estimate_model_artifact_size_mib
from .common import _exception_message
from .common import _load_constraints_for_backend
from .common import _load_recommendations_for_backend
from .common import _model_definition_payload
from .common import _model_response_formats
from .common import _model_supports_file_inputs
from .common import _model_supports_multi_turn
from .common import _model_supports_ordered_system_messages
from .common import _model_supports_tool_calling
from .common import _model_thinking_modes
from .common import _normalize_gguf_cache_type_name
from .common import _normalize_gguf_flash_attn_mode
from .common import _query_gpu_memory
from .common import _query_primary_gpu_used_mib
from .common import _resolve_gguf_cache_type_constant
from .common import _request_explicitly_enables_thinking
from .common import ModelRuntimeState
from .common import ModelStateError
from .common import RequestAdmissionError
from .common import SettingsReloadConflictError
from .common import SettingsReloadValidationError
from .common import UnknownModelError
from .scheduler import ExecutorSnapshot
from .scheduler import ReplicaRegistration
from .scheduler import RuntimeScheduler
from .scheduler import ScheduledStream


class _RoutedStream:
    def __init__(
        self,
        *,
        scheduled: ScheduledStream,
        started_at: float,
        release_request,
    ) -> None:
        self._scheduled = scheduled
        self._started_at = started_at
        self._release_request = release_request
        self._result: EngineResult | None = None
        self._error: Exception | None = None
        self._finalized = threading.Event()
        scheduled.add_done_callback(self._finalize)

    def _finalize(self, _future) -> None:
        try:
            result = self._scheduled.result()
            total_ms = max(0.0, (time.perf_counter() - self._started_at) * 1000.0)
            metrics_payload = (
                result.metrics.model_dump()
                if hasattr(result.metrics, "model_dump")
                else result.metrics.dict()
            )
            metrics_payload["engine_total_wall_ms"] = total_ms
            metrics_payload["pool_total_wall_ms"] = total_ms
            backend_wall_ms = metrics_payload.get("backend_inference_wall_ms")
            if backend_wall_ms is not None:
                metrics_payload["engine_outside_backend_wall_ms"] = max(
                    0.0,
                    total_ms - float(backend_wall_ms),
                )
            self._result = EngineResult(
                text=result.text,
                metrics=ResponseMetrics(**metrics_payload),
                reasoning_text=result.reasoning_text,
                metadata=result.metadata,
                tool_calls=result.tool_calls,
            )
        except Exception as exc:
            self._error = exc
        finally:
            self._release_request()
            self._finalized.set()

    def poll(self):
        return self._scheduled.poll()

    @property
    def done(self) -> bool:
        return self._scheduled.done and self._finalized.is_set()

    def result(self) -> EngineResult:
        self._finalized.wait()
        if self._error is not None:
            raise self._error
        if self._result is None:
            raise RuntimeError("stream completed without a result")
        return self._result

    def cancel(self) -> None:
        self._scheduled.cancel()

    def add_done_callback(self, callback) -> None:
        def _invoke(_future) -> None:
            self._finalized.wait()
            callback()

        self._scheduled.add_done_callback(_invoke)


class ModelRouterEngine:
    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self._runtime_service_settings = settings.service
        self._configured_models = dict(settings.engine.models)
        self._models: dict[str, object] = {}
        self._model_engines: dict[str, object] = {}
        self._loaded_replica_ids: dict[str, list[str]] = {}
        self._model_states: dict[str, ModelRuntimeState] = {}
        self._scheduler = RuntimeScheduler(settings.engine.fairness)
        self._state_lock = threading.RLock()
        self._state_changed = threading.Condition(self._state_lock)
        for model_name, model_settings in settings.engine.models.items():
            backend = self._resolve_model_backend(settings.engine.backend, model_settings)
            self._model_states[model_name] = ModelRuntimeState(
                resolved_backend=backend,
                configured_enabled=model_settings.enabled,
            )

        for model_name, model_settings in self._configured_models.items():
            if not model_settings.enabled:
                continue
            try:
                self.load_model(model_name)
            except Exception:
                LOGGER.exception("Failed to initialize model '%s'.", model_name)

    def list_models_payload(self) -> dict[str, object]:
        with self._state_lock:
            models = sorted(
                model_name
                for model_name, state in self._model_states.items()
                if state.lifecycle == "loaded"
            )
        return {"models": models}

    def complete(self, request: ResponseRequest) -> EngineResult:
        started_at = time.perf_counter()
        with self._state_lock:
            executor = self._admit_request_locked(request)
            state = self._model_states[request.model]
            state.inflight_requests += 1
        try:
            result_future = executor.enqueue(request)
            result = result_future.result()
            total_ms = max(0.0, (time.perf_counter() - started_at) * 1000.0)
            metrics_payload = (
                result.metrics.model_dump()
                if hasattr(result.metrics, "model_dump")
                else result.metrics.dict()
            )
            metrics_payload["engine_total_wall_ms"] = total_ms
            metrics_payload["pool_total_wall_ms"] = total_ms
            backend_wall_ms = metrics_payload.get("backend_inference_wall_ms")
            if backend_wall_ms is not None:
                metrics_payload["engine_outside_backend_wall_ms"] = max(0.0, total_ms - float(backend_wall_ms))
            return EngineResult(
                text=result.text,
                metrics=ResponseMetrics(**metrics_payload),
                reasoning_text=result.reasoning_text,
                metadata=result.metadata,
                tool_calls=result.tool_calls,
            )
        finally:
            self._release_inflight_request(request.model)

    def stream(self, request: ResponseRequest) -> _RoutedStream | None:
        started_at = time.perf_counter()
        with self._state_lock:
            if request.model not in self._configured_models:
                raise UnknownModelError(request.model)
            state = self._model_states[request.model]
            if state.resolved_backend not in {"vllm_serve", "openai_remote"}:
                return None
            executor = self._admit_request_locked(request)
            remote = state.resolved_backend == "openai_remote"
            if remote:
                # All replicas share the same model settings. Estimate outside
                # the router lock before handing the stream to the scheduler.
                replica = self._loaded_replica_ids[request.model][0]
                engine = self._model_engines[replica]
                runtime = self._models[replica]
            state.inflight_requests += 1
        try:
            if remote:
                engine.check_stream_context(runtime, request)
            scheduled = executor.enqueue_stream(request)
        except Exception:
            self._release_inflight_request(request.model)
            raise
        return _RoutedStream(
            scheduled=scheduled,
            started_at=started_at,
            release_request=lambda: self._release_inflight_request(request.model),
        )

    def _admit_request_locked(self, request: ResponseRequest):
        if request.model not in self._configured_models:
            raise UnknownModelError(request.model)
        model_settings = self._configured_models[request.model]
        state = self._model_states[request.model]
        if state.lifecycle != "loaded":
            raise ModelStateError(request.model, self._lifecycle_error_code(state.lifecycle))
        if state.resolved_backend in {
            "anthropic_remote",
            "openai_remote",
        } and not request.allow_remote:
            raise RequestAdmissionError(
                code="remote_execution_disallowed",
                status_code=403,
                message="remote execution is not allowed for this request",
            )
        if not _model_supports_ordered_system_messages(state.resolved_backend, model_settings) and any(
            message.role == "system" for message in request.messages or ()
        ):
            raise RequestAdmissionError(
                code="ordered_system_messages_unsupported",
                status_code=400,
                message=f"model {request.model!r} does not support ordered system messages",
            )
        if request.has_file_content and not _model_supports_file_inputs(
            state.resolved_backend,
            model_settings.remote_file_mode,
        ):
            raise RequestAdmissionError(
                code="file_input_unsupported",
                status_code=400,
                message=f"model {request.model!r} does not support file inputs",
            )
        thinking_modes = _model_thinking_modes(
            state.resolved_backend,
            model_settings.prompt_format,
            model_settings.remote_thinking,
        )
        if request.thinking != "default" and request.thinking not in thinking_modes:
            raise RequestAdmissionError(
                code="thinking_unsupported",
                status_code=400,
                message=f"model {request.model!r} does not support request-level thinking",
            )
        max_tokens = request.decoding.max_tokens or self._settings.engine.decoding.max_tokens
        if max_tokens > model_settings.max_output_tokens:
            raise RequestAdmissionError(
                code="max_tokens_out_of_range",
                status_code=400,
                message=f"decoding.max_tokens must be at most {model_settings.max_output_tokens} for model {request.model!r}",
            )
        self._validate_reasoning_controls(request, model_settings)
        if request.decoding.use_recommended and state.resolved_backend not in {"vllm_serve", "openai_remote"}:
            raise RequestAdmissionError(
                code="recommended_decoding_unsupported",
                status_code=400,
                message=f"model {request.model!r} does not support recommended decoding",
            )
        if request.decoding.min_p is not None and state.resolved_backend != "vllm_serve":
            raise RequestAdmissionError(
                code="min_p_unsupported",
                status_code=400,
                message=f"model {request.model!r} does not support min_p",
            )
        if request.decoding.use_recommended and state.resolved_backend == "openai_remote" and (
            request.decoding.top_k is not None or request.decoding.repetition_penalty is not None
        ):
            raise RequestAdmissionError(
                code="sampling_parameter_unsupported",
                status_code=400,
                message="recommended remote sampling supports only temperature and top_p",
            )
        if request.decoding.presence_penalty is not None and state.resolved_backend != "vllm_serve":
            raise RequestAdmissionError(
                code="presence_penalty_unsupported",
                status_code=400,
                message=f"model {request.model!r} does not support presence_penalty",
            )
        if request.decoding.skip_special_tokens is not None and state.resolved_backend != "vllm_serve":
            raise RequestAdmissionError(
                code="skip_special_tokens_unsupported",
                status_code=400,
                message=f"model {request.model!r} does not support skip_special_tokens",
            )
        # Against the settings the running server was launched with, which a load override
        # such as vllm_max_pixels may have changed; a loaded model always records them.
        self._validate_mm_processor_kwargs(
            request, state.resolved_backend, state.effective_settings
        )
        response_formats = _model_response_formats(state.resolved_backend)
        if (
            request.response_format is not None
            and request.response_format.type not in response_formats
        ):
            raise RequestAdmissionError(
                code="response_format_unsupported",
                status_code=400,
                message=f"model {request.model!r} does not support response_format",
            )
        if request.uses_tools and not _model_supports_tool_calling(
            state.resolved_backend, state.effective_settings
        ):
            raise RequestAdmissionError(
                code="tools_unsupported",
                status_code=400,
                message=f"model {request.model!r} does not support tool calling",
            )
        executor = self._scheduler.get(request.model)
        if executor is None:
            raise ModelStateError(request.model, "model_not_loaded")
        return executor

    def _release_inflight_request(self, model_name: str) -> None:
        with self._state_lock:
            state = self._model_states.get(model_name)
            if state is not None and state.inflight_requests > 0:
                state.inflight_requests -= 1
                self._state_changed.notify_all()

    @staticmethod
    def _validate_mm_processor_kwargs(
        request: ResponseRequest,
        backend: str,
        model_settings: ModelSettings,
    ) -> None:
        requested = request.mm_processor_kwargs
        if not requested:
            return
        # The server sized its multimodal budget for the configured values at launch: a request
        # may lower a value, not raise it, and only vllm_serve forwards it.
        configured = dict(model_settings.vllm_mm_processor_kwargs)
        for key, value in requested.items():
            if backend != "vllm_serve" or key not in configured:
                raise RequestAdmissionError(
                    code="mm_processor_kwargs_unsupported",
                    status_code=400,
                    message=f"model {request.model!r} does not support mm_processor_kwargs[{key!r}]",
                )
            if value > configured[key]:
                raise RequestAdmissionError(
                    code="mm_processor_kwargs_out_of_range",
                    status_code=400,
                    message=(
                        f"mm_processor_kwargs[{key!r}] must be at most {configured[key]} for "
                        f"model {request.model!r}"
                    ),
                )

    def _validate_reasoning_controls(
        self,
        request: ResponseRequest,
        model_settings: ModelSettings,
    ) -> None:
        effort = request.reasoning_effort
        if effort is not None:
            if effort not in model_settings.reasoning_efforts:
                raise RequestAdmissionError(
                    code="reasoning_effort_unsupported",
                    status_code=400,
                    message=f"model {request.model!r} does not support reasoning_effort={effort!r}",
                )
            if effort == "none" and request.thinking == "enabled":
                raise RequestAdmissionError(
                    code="reasoning_control_conflict",
                    status_code=400,
                    message="reasoning_effort='none' conflicts with thinking='enabled'",
                )
            if effort != "none" and request.thinking == "disabled":
                raise RequestAdmissionError(
                    code="reasoning_control_conflict",
                    status_code=400,
                    message="a non-'none' reasoning_effort conflicts with thinking='disabled'",
                )

        budget = request.thinking_token_budget
        if budget is None:
            return
        maximum = model_settings.thinking_token_budget_max
        if maximum is None:
            raise RequestAdmissionError(
                code="thinking_token_budget_unsupported",
                status_code=400,
                message=f"model {request.model!r} does not support thinking_token_budget",
            )
        if budget > maximum:
            raise RequestAdmissionError(
                code="thinking_token_budget_out_of_range",
                status_code=400,
                message=(
                    f"thinking_token_budget must be at most {maximum} for model "
                    f"{request.model!r}"
                ),
            )
        if not _request_explicitly_enables_thinking(request):
            raise RequestAdmissionError(
                code="thinking_token_budget_requires_thinking",
                status_code=400,
                message="thinking_token_budget requires enabled thinking",
            )
        max_tokens = request.decoding.max_tokens or self._settings.engine.decoding.max_tokens
        if budget >= max_tokens:
            raise RequestAdmissionError(
                code="thinking_token_budget_exhausts_output",
                status_code=400,
                message="thinking_token_budget must be lower than decoding.max_tokens",
            )

    def admin_models_payload(self) -> dict[str, object]:
        with self._state_lock:
            models: list[dict[str, object]] = []
            for model_name, model_settings in self._configured_models.items():
                models.append(self._admin_model_entry_locked(model_name, model_settings))
            return {"models": models}

    def admin_gpu_memory_payload(self) -> dict[str, object]:
        gpus, error = _query_gpu_memory()
        with self._state_lock:
            models: list[dict[str, object]] = []
            for model_name, model_settings in self._configured_models.items():
                models.append(self._admin_gpu_model_entry_locked(model_name, model_settings))
        return {"gpus": gpus, "models": models, "error": error}

    def load_model(
        self,
        model_name: str,
        load_request: AdminLoadRequest | None = None,
    ) -> dict[str, object]:
        load_override = self._load_override_payload(load_request)
        requested_replica_count = self._replica_count_from_load_request(load_request)

        with self._state_lock:
            runtime_settings = self._settings
            model_settings = self._configured_models.get(model_name)
            if model_settings is None:
                raise UnknownModelError(model_name)
            state = self._model_states[model_name]
            if state.lifecycle == "unloading":
                raise ModelStateError(model_name, "model_unloading")
            if state.lifecycle in {"loaded", "loading"}:
                if load_override or requested_replica_count is not None:
                    raise ValueError(
                        "replica count and load overrides can only be applied while the model is unloaded or failed; unload first"
                    )
                return self._admin_model_entry_locked(model_name, model_settings)
            replica_count = self._resolve_replica_count(model_name, model_settings, requested_replica_count)
            state.lifecycle = "loading"
            state.last_error = None
            resolved_backend = state.resolved_backend
            scoped_model_settings = self._apply_load_override(
                model_settings,
                resolved_backend=resolved_backend,
                load_override=load_override,
            )
            state.load_override = dict(load_override)
        gpu_used_before_mib = _query_primary_gpu_used_mib()
        replica_ids = self._replica_ids_for_model(model_name, replica_count)
        scoped_settings = replace(
            runtime_settings,
            engine=replace(
                runtime_settings.engine,
                backend=resolved_backend,
                models={replica_id: scoped_model_settings for replica_id in replica_ids},
            ),
        )

        try:
            backend_engine = self._build_backend_engine(resolved_backend, scoped_settings)
        except Exception as exc:
            message = _exception_message(exc)
            with self._state_lock:
                state = self._model_states[model_name]
                state.lifecycle = "failed"
                state.last_error = message
            LOGGER.exception(
                "Failed to load model '%s' from %s.",
                model_name,
                model_settings.model_path,
            )
            raise RuntimeError(message) from exc

        loaded_models = getattr(backend_engine, "_models", {})
        load_errors = getattr(backend_engine, "_load_errors", {})
        loaded_replicas = {
            replica_id: loaded_models[replica_id]
            for replica_id in replica_ids
            if replica_id in loaded_models
        }
        if len(loaded_replicas) != len(replica_ids):
            for runtime in loaded_replicas.values():
                self._cleanup_runtime(runtime)
            missing_replica_ids = [replica_id for replica_id in replica_ids if replica_id not in loaded_replicas]
            message = self._replica_load_error_message(missing_replica_ids, load_errors)
            with self._state_lock:
                state = self._model_states[model_name]
                state.lifecycle = "failed"
                state.last_error = message
            raise RuntimeError(message)

        gpu_used_after_mib = _query_primary_gpu_used_mib()
        observed_vram_mib: int | None = None
        if (
            gpu_used_before_mib is not None
            and gpu_used_after_mib is not None
            and gpu_used_after_mib >= gpu_used_before_mib
        ):
            delta = gpu_used_after_mib - gpu_used_before_mib
            if delta > 0:
                observed_vram_mib = delta

        with self._state_lock:
            existing_engine = self._find_backend_engine_locked(resolved_backend)
            target_engine = existing_engine or backend_engine
            if existing_engine is not None:
                for replica_id, runtime in loaded_replicas.items():
                    existing_engine._models[replica_id] = runtime
                if hasattr(existing_engine, "_load_errors"):
                    for replica_id in replica_ids:
                        existing_engine._load_errors.pop(replica_id, None)
            for replica_id, runtime in loaded_replicas.items():
                self._models[replica_id] = runtime
                self._model_engines[replica_id] = target_engine
            self._loaded_replica_ids[model_name] = list(replica_ids)
            self._register_executor_group(
                model_name=model_name,
                backend_engine=target_engine,
                replica_ids=replica_ids,
                target_inflight=scoped_model_settings.target_inflight,
            )
            state = self._model_states[model_name]
            state.lifecycle = "loaded"
            state.last_error = None
            state.load_override = dict(load_override)
            state.effective_settings = scoped_model_settings
            if observed_vram_mib is not None:
                state.observed_vram_mib = observed_vram_mib
                state.observed_vram_replicas = replica_count
            return self._admin_model_entry_locked(model_name, model_settings)

    def reload_settings(self, settings: AppSettings) -> dict[str, object]:
        with self._state_lock:
            old_settings = self._settings
            old_models = self._configured_models
            new_models = settings.engine.models
            try:
                new_backends = {
                    model_name: self._resolve_model_backend(settings.engine.backend, model_settings)
                    for model_name, model_settings in new_models.items()
                }
            except ValueError as exc:
                raise SettingsReloadValidationError(str(exc)) from exc

            active_models = {
                model_name
                for model_name, state in self._model_states.items()
                if state.lifecycle not in {"unloaded", "failed"}
            }
            conflicts: list[str] = []

            if active_models and settings.engine.decoding != old_settings.engine.decoding:
                conflicts.append("engine.decoding")
            if active_models and settings.engine.fairness != old_settings.engine.fairness:
                conflicts.append("engine.fairness")

            for model_name in sorted(active_models):
                old_model = old_models[model_name]
                new_model = new_models.get(model_name)
                if new_model is None:
                    conflicts.append(f"engine.models.{model_name}")
                    continue
                if self._runtime_definition_changed(
                    old_model,
                    new_model,
                    old_backend=self._model_states[model_name].resolved_backend,
                    new_backend=new_backends[model_name],
                ):
                    conflicts.append(f"engine.models.{model_name}")

            if conflicts:
                raise SettingsReloadConflictError(conflicts)

            old_names = set(old_models)
            new_names = set(new_models)
            added_models = sorted(new_names - old_names)
            removed_models = sorted(old_names - new_names)
            updated_models = sorted(
                model_name
                for model_name in old_names & new_names
                if old_models[model_name] != new_models[model_name]
                or self._model_states[model_name].resolved_backend != new_backends[model_name]
            )
            unchanged_models = sorted((old_names & new_names) - set(updated_models))

            new_model_states: dict[str, ModelRuntimeState] = {}
            configured_enabled_updates: list[tuple[ModelRuntimeState, bool]] = []
            for model_name, model_settings in new_models.items():
                old_model = old_models.get(model_name)
                if old_model is None:
                    new_model_states[model_name] = ModelRuntimeState(
                        resolved_backend=new_backends[model_name],
                        configured_enabled=model_settings.enabled,
                    )
                    continue

                old_state = self._model_states[model_name]
                if self._runtime_definition_changed(
                    old_model,
                    model_settings,
                    old_backend=old_state.resolved_backend,
                    new_backend=new_backends[model_name],
                ):
                    new_model_states[model_name] = ModelRuntimeState(
                        resolved_backend=new_backends[model_name],
                        configured_enabled=model_settings.enabled,
                    )
                else:
                    new_model_states[model_name] = old_state
                    configured_enabled_updates.append((old_state, model_settings.enabled))

            new_scheduler = self._scheduler
            if settings.engine.fairness != old_settings.engine.fairness:
                new_scheduler = RuntimeScheduler(settings.engine.fairness)
                self._scheduler.close()

            for state, configured_enabled in configured_enabled_updates:
                state.configured_enabled = configured_enabled
            self._configured_models = dict(new_models)
            self._model_states = new_model_states
            self._scheduler = new_scheduler
            self._settings = settings

            payload: dict[str, object] = {
                "added_models": added_models,
                "removed_models": removed_models,
                "updated_models": updated_models,
                "unchanged_models": unchanged_models,
                "service_restart_required": settings.service != self._runtime_service_settings,
            }
            return payload

    @staticmethod
    def _runtime_definition_changed(
        old_model: ModelSettings,
        new_model: ModelSettings,
        *,
        old_backend: str,
        new_backend: str,
    ) -> bool:
        old_with_new_metadata = replace(
            old_model,
            enabled=new_model.enabled,
            display=new_model.display,
            tool_loop_reasoning=new_model.tool_loop_reasoning,
        )
        return old_with_new_metadata != new_model or old_backend != new_backend

    def unload_model(self, model_name: str) -> dict[str, object]:
        executor = None
        with self._state_lock:
            model_settings = self._configured_models.get(model_name)
            if model_settings is None:
                raise UnknownModelError(model_name)
            state = self._model_states[model_name]
            if state.lifecycle == "loading":
                raise ModelStateError(model_name, "model_loading")
            if state.lifecycle in {"unloaded", "failed", "unloading"}:
                return self._admin_model_entry_locked(model_name, model_settings)

            state.lifecycle = "unloading"
            executor = self._scheduler.get(model_name)
        if executor is not None:
            executor.begin_shutdown()
        with self._state_lock:
            while state.inflight_requests > 0:
                self._state_changed.wait()

            replica_ids = list(self._loaded_replica_ids.pop(model_name, []))
            runtimes = []
            for replica_id in replica_ids:
                runtimes.append(self._models.pop(replica_id, None))
                backend_engine = self._model_engines.pop(replica_id, None)
                if backend_engine is not None:
                    backend_engine._models.pop(replica_id, None)
                    if hasattr(backend_engine, "_load_errors"):
                        backend_engine._load_errors.pop(replica_id, None)
            executor = self._scheduler.unregister(model_name)

        if executor is not None:
            executor.join(timeout=1.0)
        for runtime in runtimes:
            self._cleanup_runtime(runtime)

        with self._state_lock:
            state = self._model_states[model_name]
            state.lifecycle = "unloaded"
            state.last_error = None
            state.load_override = {}
            state.effective_settings = None
            self._state_changed.notify_all()
            return self._admin_model_entry_locked(model_name, model_settings)

    def _admin_model_entry_locked(self, model_name: str, model_settings: ModelSettings) -> dict[str, object]:
        state = self._model_states[model_name]
        executor_snapshot = self._executor_snapshot_locked(model_name)
        (
            vram_estimate_mib,
            vram_estimate_replica_count,
            vram_estimate_source,
        ) = self._vram_estimate_locked(model_name, model_settings)
        current_replica_count = self._current_replica_count_locked(model_name, model_settings)
        thinking_modes = _model_thinking_modes(
            state.resolved_backend, model_settings.prompt_format, model_settings.remote_thinking
        )
        reasoning_default = model_settings.reasoning_default
        if not model_settings.reasoning_efforts and "enabled" in thinking_modes:
            if model_settings.enable_thinking is not None:
                reasoning_default = "enabled" if model_settings.enable_thinking else "disabled"
            elif model_settings.remote_thinking in thinking_modes:
                reasoning_default = model_settings.remote_thinking
        context_limit_tokens = model_settings.context_limit_tokens
        if state.resolved_backend == "vllm_serve":
            limits = [
                getattr(self._models[replica_id], "context_window", None)
                for replica_id in self._loaded_replica_ids.get(model_name, ())
            ]
            context_limit_tokens = min(limits) if limits and all(limit is not None for limit in limits) else None
        return {
            "name": model_name,
            "display": model_settings.display,
            "resolved_backend": state.resolved_backend,
            "context_limit_tokens": context_limit_tokens,
            "configured_enabled": state.configured_enabled,
            "runtime_state": state.lifecycle,
            "is_loaded": state.lifecycle == "loaded",
            "replicas": current_replica_count,
            "replica_max": model_settings.replica_max,
            "loaded_replicas": executor_snapshot.loaded_replicas,
            "inflight_requests": state.inflight_requests,
            "queue_depth": executor_snapshot.queue_depth,
            "runtime_inflight": executor_snapshot.runtime_inflight,
            "configured_target_inflight": executor_snapshot.configured_target_inflight,
            "effective_target_inflight": executor_snapshot.effective_target_inflight,
            "fairness": {
                "rejected_per_key_limit": executor_snapshot.fairness_rejected_per_key_limit,
                "rejected_executor_limit": executor_snapshot.fairness_rejected_executor_limit,
                "keys": [
                    {
                        "fairness_key": key_snapshot.fairness_key,
                        "pending": key_snapshot.pending,
                        "active": key_snapshot.active,
                        "weight": key_snapshot.weight,
                        "score": key_snapshot.score,
                        "rejected_per_key_limit": key_snapshot.rejected_per_key_limit,
                        "rejected_executor_limit": key_snapshot.rejected_executor_limit,
                    }
                    for key_snapshot in executor_snapshot.fairness_keys
                ],
            },
            "last_error": state.last_error,
            "vram_estimate_mib": vram_estimate_mib,
            "vram_estimate_replica_count": vram_estimate_replica_count,
            "vram_estimate_source": vram_estimate_source,
            "load_constraints": _load_constraints_for_backend(state.resolved_backend),
            "load_recommendations": _load_recommendations_for_backend(state.resolved_backend),
            "load_override": dict(state.load_override),
            "capabilities": {
                "modalities": list(model_settings.modalities),
                "file_inputs": _model_supports_file_inputs(
                    state.resolved_backend,
                    model_settings.remote_file_mode,
                ),
                "multi_turn": _model_supports_multi_turn(
                    state.resolved_backend,
                    model_settings.prompt_format,
                ),
                "thinking_modes": thinking_modes,
                "reasoning_efforts": list(model_settings.reasoning_efforts),
                "reasoning_default": reasoning_default,
                "tool_loop_reasoning": model_settings.tool_loop_reasoning,
                "max_output_tokens": model_settings.max_output_tokens,
                "thinking_token_budget": (
                    {"minimum": 1, "maximum": model_settings.thinking_token_budget_max}
                    if model_settings.thinking_token_budget_max is not None
                    else None
                ),
                "response_formats": _model_response_formats(state.resolved_backend),
                "ordered_system_messages": _model_supports_ordered_system_messages(
                    state.resolved_backend, model_settings
                ),
                "tool_calling": _model_supports_tool_calling(
                    state.resolved_backend, state.effective_settings or model_settings
                ),
            },
            "definition": _model_definition_payload(
                model_settings,
                resolved_backend=state.resolved_backend,
            ),
        }

    def _admin_gpu_model_entry_locked(self, model_name: str, model_settings: ModelSettings) -> dict[str, object]:
        state = self._model_states[model_name]
        executor_snapshot = self._executor_snapshot_locked(model_name)
        (
            vram_estimate_mib,
            vram_estimate_replica_count,
            vram_estimate_source,
        ) = self._vram_estimate_locked(model_name, model_settings)
        return {
            "name": model_name,
            "runtime_state": state.lifecycle,
            "is_loaded": state.lifecycle == "loaded",
            "configured_target_inflight": executor_snapshot.configured_target_inflight,
            "effective_target_inflight": executor_snapshot.effective_target_inflight,
            "vram_estimate_mib": vram_estimate_mib,
            "vram_estimate_replica_count": vram_estimate_replica_count,
            "vram_estimate_source": vram_estimate_source,
        }

    def _vram_estimate_locked(
        self,
        model_name: str,
        model_settings: ModelSettings,
    ) -> tuple[int | None, int | None, str]:
        state = self._model_states[model_name]
        if state.observed_vram_mib is not None:
            return (
                state.observed_vram_mib,
                state.observed_vram_replicas,
                "observed_load_delta",
            )
        if state.artifact_size_mib is None:
            state.artifact_size_mib = _estimate_model_artifact_size_mib(model_settings.model_path)
        if state.artifact_size_mib is not None:
            return state.artifact_size_mib, 1, "model_artifact_size"
        return None, None, "unavailable"

    def _find_backend_engine_locked(self, backend: str):
        for replica_id, engine in self._model_engines.items():
            public_model_name = self._public_model_from_replica_id(replica_id)
            state = self._model_states.get(public_model_name)
            if state is not None and state.resolved_backend == backend:
                return engine
        return None

    def _executor_snapshot_locked(self, model_name: str) -> ExecutorSnapshot:
        executor = self._scheduler.get(model_name)
        configured_target_inflight = self._configured_models[model_name].target_inflight
        if executor is None:
            return ExecutorSnapshot(
                queue_depth=0,
                runtime_inflight=0,
                configured_target_inflight=configured_target_inflight,
                effective_target_inflight=min(configured_target_inflight, 1),
                accepting_new_requests=False,
                loaded_replicas=0,
            )
        return executor.snapshot()

    def _register_executor_group(
        self,
        *,
        model_name: str,
        backend_engine: object,
        replica_ids: list[str],
        target_inflight: int,
    ) -> None:
        self._scheduler.register(
            model_name=model_name,
            replicas=[
                ReplicaRegistration(
                    replica_id=replica_id,
                    complete_fn=self._runtime_complete_fn(backend_engine, replica_id),
                    stream_fn=self._runtime_stream_fn(backend_engine, replica_id),
                    runtime_capability=self._runtime_capability_for_model(
                        model_name,
                        backend_engine,
                        target_inflight=target_inflight,
                    ),
                )
                for replica_id in replica_ids
            ],
            configured_target_inflight=target_inflight,
        )

    def _runtime_complete_fn(self, backend_engine: object, replica_id: str):
        def _complete(request: ResponseRequest) -> EngineResult:
            return backend_engine.complete(self._request_for_replica(request, replica_id))

        return _complete

    def _runtime_stream_fn(self, backend_engine: object, replica_id: str):
        stream = getattr(backend_engine, "stream", None)
        if not callable(stream):
            return None

        def _stream(request: ResponseRequest, emit, cancellation) -> EngineResult:
            return stream(
                self._request_for_replica(request, replica_id),
                emit,
                cancellation,
            )

        return _stream

    def _runtime_capability_for_model(
        self,
        model_name: str,
        backend_engine: object,
        *,
        target_inflight: int,
    ) -> int:
        del backend_engine
        state = self._model_states[model_name]
        if state.resolved_backend in {
            "anthropic_remote",
            "llama_server",
            "openai_remote",
            "sglang_serve",
            "trtllm_serve",
            "vllm_serve",
        }:
            return target_inflight
        return 1

    def _cleanup_runtime(self, runtime: object | None) -> None:
        if runtime is None:
            _empty_cuda_allocator_cache()
            gc.collect()
            return

        close_runtime = getattr(runtime, "close", None)
        if callable(close_runtime):
            try:
                close_runtime()
            except Exception:
                LOGGER.warning("Failed to close runtime during cleanup.", exc_info=True)

        generator = getattr(runtime, "generator", None)
        clear_queue = getattr(generator, "clear_queue", None)
        if callable(clear_queue):
            try:
                clear_queue()
            except Exception:
                LOGGER.warning("Failed to clear backend queue during runtime cleanup.", exc_info=True)

        llm = getattr(runtime, "llm", None)
        close = getattr(llm, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                LOGGER.warning("Failed to close llama_cpp runtime during cleanup.", exc_info=True)

        model = getattr(runtime, "model", None)
        cache = getattr(runtime, "cache", None)

        unload_model = getattr(model, "unload", None)
        if callable(unload_model):
            try:
                unload_model()
            except Exception:
                LOGGER.warning("Failed to unload ExLlamaV3 model during cleanup.", exc_info=True)

        detach_cache = getattr(cache, "detach_from_model", None)
        if callable(detach_cache):
            try:
                if model is not None:
                    detach_cache(model)
                else:
                    detach_cache()
            except Exception:
                LOGGER.warning("Failed to detach ExLlamaV3 cache during cleanup.", exc_info=True)

        if model is not None or cache is not None or generator is not None:
            try:
                from exllamav3.util.tensor import g_tensor_cache  # type: ignore

                g_tensor_cache.drop_all()
            except Exception:
                pass
            try:
                from exllamav3.util.memory import free_mem as exllama_free_mem  # type: ignore

                exllama_free_mem()
            except Exception:
                pass

        for attr_name in (
            "generator",
            "llm",
            "cache",
            "model",
            "tokenizer",
            "job_class",
            "sampler_class",
        ):
            if hasattr(runtime, attr_name):
                try:
                    setattr(runtime, attr_name, None)
                except Exception:
                    pass

        _empty_cuda_allocator_cache()
        gc.collect()

    def _lifecycle_error_code(self, lifecycle: str) -> str:
        if lifecycle == "loading":
            return "model_loading"
        if lifecycle == "unloading":
            return "model_unloading"
        if lifecycle == "failed":
            return "model_failed"
        return "model_not_loaded"

    def _resolve_model_backend(self, default_backend: str, model_settings: ModelSettings) -> str:
        backend = model_settings.backend or default_backend
        backend = backend.strip().lower()
        if backend == "":
            raise ValueError("backend cannot be empty")
        return backend

    def _replica_count_from_load_request(self, load_request: AdminLoadRequest | None) -> int | None:
        if load_request is None:
            return None
        fields_set = getattr(load_request, "model_fields_set", None)
        if fields_set is None:
            fields_set = getattr(load_request, "__fields_set__", set())
        if "replicas" not in fields_set:
            return None
        return load_request.replicas

    def _resolve_replica_count(
        self,
        model_name: str,
        model_settings: ModelSettings,
        requested_replica_count: int | None,
    ) -> int:
        replica_count = model_settings.replicas if requested_replica_count is None else int(requested_replica_count)
        if replica_count <= 0:
            raise ValueError("replica count must be a positive integer")
        if replica_count > model_settings.replica_max:
            raise ValueError(
                f"replica count {replica_count} exceeds replica_max {model_settings.replica_max} for model '{model_name}'"
            )
        return replica_count

    def _replica_ids_for_model(self, model_name: str, replica_count: int) -> list[str]:
        return [f"{model_name}#{index}" for index in range(1, max(1, int(replica_count)) + 1)]

    def _public_model_from_replica_id(self, replica_id: str) -> str:
        if "#" not in replica_id:
            return replica_id
        return replica_id.rsplit("#", 1)[0]

    def _replica_load_error_message(
        self,
        missing_replica_ids: list[str],
        load_errors: dict[str, object],
    ) -> str:
        detailed_errors = [
            f"{replica_id}: {load_errors[replica_id]}"
            for replica_id in missing_replica_ids
            if replica_id in load_errors
        ]
        if detailed_errors:
            return "; ".join(str(item) for item in detailed_errors)
        return "replica group failed to load completely"

    def _current_replica_count_locked(self, model_name: str, model_settings: ModelSettings) -> int:
        replica_ids = self._loaded_replica_ids.get(model_name, [])
        if replica_ids:
            return len(replica_ids)
        return model_settings.replicas

    def _request_for_replica(self, request: ResponseRequest, replica_id: str) -> ResponseRequest:
        if hasattr(request, "model_copy"):
            return request.model_copy(update={"model": replica_id})
        return request.copy(update={"model": replica_id})

    def _load_override_payload(self, load_request: AdminLoadRequest | None) -> dict[str, object | None]:
        if load_request is None:
            return {}
        fields_set = getattr(load_request, "model_fields_set", None)
        if fields_set is None:
            fields_set = getattr(load_request, "__fields_set__", set())
        payload: dict[str, object | None] = {}
        for field_name in fields_set:
            if field_name == "replicas":
                continue
            payload[field_name] = getattr(load_request, field_name)
        has_exllama_k_bits = "exllama_cache_k_bits" in payload
        has_exllama_v_bits = "exllama_cache_v_bits" in payload
        if has_exllama_k_bits or has_exllama_v_bits:
            if "exllama_cache_quant" in payload:
                raise ValueError(
                    "exllama_cache_quant cannot be combined with exllama_cache_k_bits/exllama_cache_v_bits"
                )
            if not (has_exllama_k_bits and has_exllama_v_bits):
                raise ValueError("exllama_cache_k_bits and exllama_cache_v_bits must be provided together")
            k_bits = payload.pop("exllama_cache_k_bits")
            v_bits = payload.pop("exllama_cache_v_bits")
            if k_bits is None and v_bits is None:
                payload["exllama_cache_quant"] = None
            elif isinstance(k_bits, int) and isinstance(v_bits, int):
                payload["exllama_cache_quant"] = f"{k_bits},{v_bits}"
            else:
                raise ValueError("exllama_cache_k_bits and exllama_cache_v_bits must both be integers or both be null")
        if "gguf_flash_attn" in payload:
            gguf_flash_attn = payload["gguf_flash_attn"]
            if gguf_flash_attn is None or not isinstance(gguf_flash_attn, str):
                raise ValueError("gguf_flash_attn load override must be one of: on, off, auto")
            payload["gguf_flash_attn"] = _normalize_gguf_flash_attn_mode(gguf_flash_attn)
        return payload

    def _apply_load_override(
        self,
        model_settings: ModelSettings,
        *,
        resolved_backend: str,
        load_override: dict[str, object | None],
    ) -> ModelSettings:
        if not load_override:
            return replace(model_settings, enabled=True)

        load_override = dict(load_override)
        if "target_inflight" in load_override:
            if resolved_backend not in {
                "anthropic_remote",
                "llama_server",
                "openai_remote",
                "sglang_serve",
                "trtllm_serve",
                "vllm_serve",
            }:
                raise ValueError(
                    f"unsupported load override for {resolved_backend} backend: target_inflight"
                )
            target_inflight = load_override.pop("target_inflight")
            if not isinstance(target_inflight, int) or target_inflight <= 0:
                raise ValueError("target_inflight load override must be a positive integer")
            model_settings = replace(
                model_settings,
                enabled=True,
                target_inflight=target_inflight,
            )
            if not load_override:
                return model_settings

        if resolved_backend == "llama_cpp":
            unsupported = sorted(
                field_name
                for field_name in load_override
                if field_name not in {"gguf_n_ctx", "gguf_flash_attn", "gguf_type_k", "gguf_type_v"}
            )
            if unsupported:
                names = ", ".join(unsupported)
                raise ValueError(f"unsupported load override for llama_cpp backend: {names}")

            replacement_kwargs: dict[str, object | None] = {"enabled": True}

            if "gguf_n_ctx" in load_override:
                gguf_n_ctx = load_override["gguf_n_ctx"]
                if not isinstance(gguf_n_ctx, int):
                    raise ValueError("gguf_n_ctx load override must be a positive integer")
                replacement_kwargs["gguf_n_ctx"] = gguf_n_ctx

            if "gguf_flash_attn" in load_override:
                gguf_flash_attn = load_override["gguf_flash_attn"]
                if not isinstance(gguf_flash_attn, str):
                    raise ValueError("gguf_flash_attn load override must be one of: on, off, auto")
                replacement_kwargs["gguf_flash_attn"] = _normalize_gguf_flash_attn_mode(gguf_flash_attn)

            if "gguf_type_k" in load_override:
                gguf_type_k = load_override["gguf_type_k"]
                if gguf_type_k is not None and not isinstance(gguf_type_k, str):
                    raise ValueError("gguf_type_k load override must be a string or null")
                if isinstance(gguf_type_k, str):
                    normalized_gguf_type_k = _normalize_gguf_cache_type_name(gguf_type_k)
                    self._validate_gguf_cache_type_name(normalized_gguf_type_k)
                    replacement_kwargs["gguf_type_k"] = normalized_gguf_type_k
                else:
                    replacement_kwargs["gguf_type_k"] = None

            if "gguf_type_v" in load_override:
                gguf_type_v = load_override["gguf_type_v"]
                if gguf_type_v is not None and not isinstance(gguf_type_v, str):
                    raise ValueError("gguf_type_v load override must be a string or null")
                if isinstance(gguf_type_v, str):
                    normalized_gguf_type_v = _normalize_gguf_cache_type_name(gguf_type_v)
                    self._validate_gguf_cache_type_name(normalized_gguf_type_v)
                    replacement_kwargs["gguf_type_v"] = normalized_gguf_type_v
                else:
                    replacement_kwargs["gguf_type_v"] = None

            return replace(model_settings, **replacement_kwargs)

        if resolved_backend == "exllamav3":
            unsupported = sorted(
                field_name
                for field_name in load_override
                if field_name not in {"exllama_cache_size", "exllama_cache_quant", "exllama_max_rq_tokens"}
            )
            if unsupported:
                names = ", ".join(unsupported)
                raise ValueError(f"unsupported load override for exllamav3 backend: {names}")

            replacement_kwargs: dict[str, object | None] = {"enabled": True}

            if "exllama_cache_size" in load_override:
                cache_size = load_override["exllama_cache_size"]
                if not isinstance(cache_size, int):
                    raise ValueError("exllama_cache_size load override must be a positive integer")
                if cache_size <= 0 or cache_size % 256 != 0:
                    raise ValueError("exllama_cache_size load override must be a positive multiple of 256")
                replacement_kwargs["exllama_cache_size"] = cache_size

            if "exllama_cache_quant" in load_override:
                cache_quant = load_override["exllama_cache_quant"]
                if cache_quant is not None and not isinstance(cache_quant, str):
                    raise ValueError("exllama_cache_quant load override must be a string or null")
                if isinstance(cache_quant, str):
                    self._parse_exllama_cache_quant(cache_quant)
                replacement_kwargs["exllama_cache_quant"] = cache_quant

            if "exllama_max_rq_tokens" in load_override:
                max_rq_tokens = load_override["exllama_max_rq_tokens"]
                if max_rq_tokens is not None and not isinstance(max_rq_tokens, int):
                    raise ValueError("exllama_max_rq_tokens load override must be a positive integer or null")
                replacement_kwargs["exllama_max_rq_tokens"] = max_rq_tokens

            return replace(model_settings, **replacement_kwargs)

        if resolved_backend in {"vllm", "vllm_serve"}:
            unsupported = sorted(
                field_name
                for field_name in load_override
                if field_name
                not in {
                    "vllm_max_model_len",
                    "vllm_kv_cache_dtype",
                    "vllm_kv_cache_memory_bytes",
                    "vllm_max_pixels",
                    "vllm_speculative_method",
                    "vllm_speculative_model",
                    "vllm_speculative_moe_backend",
                    "vllm_speculative_attention_backend",
                    "vllm_num_speculative_tokens",
                }
            )
            if unsupported:
                names = ", ".join(unsupported)
                raise ValueError(f"unsupported load override for {resolved_backend} backend: {names}")

            replacement_kwargs: dict[str, object | None] = {"enabled": True}

            if "vllm_max_model_len" in load_override:
                max_model_len = load_override["vllm_max_model_len"]
                if not isinstance(max_model_len, int) or max_model_len <= 0:
                    raise ValueError("vllm_max_model_len load override must be a positive integer")
                replacement_kwargs["vllm_max_model_len"] = max_model_len

            if "vllm_kv_cache_dtype" in load_override:
                kv_cache_dtype = load_override["vllm_kv_cache_dtype"]
                if not isinstance(kv_cache_dtype, str) or kv_cache_dtype.strip() == "":
                    raise ValueError("vllm_kv_cache_dtype load override must be a non-empty string")
                replacement_kwargs["vllm_kv_cache_dtype"] = kv_cache_dtype.strip()

            if "vllm_kv_cache_memory_bytes" in load_override:
                kv_cache_bytes = load_override["vllm_kv_cache_memory_bytes"]
                if not isinstance(kv_cache_bytes, int) or kv_cache_bytes <= 0:
                    raise ValueError("vllm_kv_cache_memory_bytes load override must be a positive integer")
                replacement_kwargs["vllm_kv_cache_memory_bytes"] = kv_cache_bytes

            if "vllm_max_pixels" in load_override:
                max_pixels = load_override["vllm_max_pixels"]
                if not isinstance(max_pixels, int) or max_pixels <= 0:
                    raise ValueError("vllm_max_pixels load override must be a positive integer")
                mm_kwargs = {key: value for key, value in model_settings.vllm_mm_processor_kwargs}
                mm_kwargs["max_pixels"] = max_pixels
                replacement_kwargs["vllm_mm_processor_kwargs"] = tuple(mm_kwargs.items())

            if "vllm_speculative_method" in load_override:
                speculative_method = load_override["vllm_speculative_method"]
                if speculative_method is not None and not isinstance(speculative_method, str):
                    raise ValueError("vllm_speculative_method load override must be a string or null")
                if isinstance(speculative_method, str):
                    speculative_method = speculative_method.strip()
                    if speculative_method == "":
                        raise ValueError("vllm_speculative_method load override must be a non-empty string or null")
                replacement_kwargs["vllm_speculative_method"] = speculative_method

            if "vllm_speculative_model" in load_override:
                speculative_model = load_override["vllm_speculative_model"]
                if speculative_model is not None and not isinstance(speculative_model, str):
                    raise ValueError("vllm_speculative_model load override must be a string or null")
                if isinstance(speculative_model, str):
                    speculative_model = speculative_model.strip()
                    if speculative_model == "":
                        raise ValueError("vllm_speculative_model load override must be a non-empty string or null")
                replacement_kwargs["vllm_speculative_model"] = speculative_model

            if "vllm_speculative_moe_backend" in load_override:
                speculative_moe_backend = load_override["vllm_speculative_moe_backend"]
                if speculative_moe_backend is not None and not isinstance(speculative_moe_backend, str):
                    raise ValueError("vllm_speculative_moe_backend load override must be a string or null")
                if isinstance(speculative_moe_backend, str):
                    speculative_moe_backend = speculative_moe_backend.strip()
                    if speculative_moe_backend == "":
                        raise ValueError("vllm_speculative_moe_backend load override must be a non-empty string or null")
                replacement_kwargs["vllm_speculative_moe_backend"] = speculative_moe_backend

            if "vllm_speculative_attention_backend" in load_override:
                speculative_attention_backend = load_override["vllm_speculative_attention_backend"]
                if speculative_attention_backend is not None and not isinstance(speculative_attention_backend, str):
                    raise ValueError("vllm_speculative_attention_backend load override must be a string or null")
                if isinstance(speculative_attention_backend, str):
                    speculative_attention_backend = speculative_attention_backend.strip()
                    if speculative_attention_backend == "":
                        raise ValueError(
                            "vllm_speculative_attention_backend load override must be a non-empty string or null"
                        )
                replacement_kwargs["vllm_speculative_attention_backend"] = speculative_attention_backend

            if "vllm_num_speculative_tokens" in load_override:
                num_speculative_tokens = load_override["vllm_num_speculative_tokens"]
                if not isinstance(num_speculative_tokens, int) or num_speculative_tokens <= 0:
                    raise ValueError("vllm_num_speculative_tokens load override must be a positive integer")
                replacement_kwargs["vllm_num_speculative_tokens"] = num_speculative_tokens

            return replace(model_settings, **replacement_kwargs)

        if resolved_backend == "trtllm_serve":
            supported = {
                "trtllm_max_seq_len",
                "trtllm_kv_cache_memory_bytes",
                "trtllm_max_num_tokens",
                "trtllm_enable_chunked_prefill",
                "trtllm_kv_cache_dtype",
            }
            unsupported = sorted(
                field_name
                for field_name in load_override
                if field_name not in supported
            )
            if unsupported:
                names = ", ".join(unsupported)
                raise ValueError(f"unsupported load override for trtllm_serve backend: {names}")

            replacement_kwargs: dict[str, object | None] = {"enabled": True}
            positive_integer_fields = {
                "trtllm_max_seq_len",
                "trtllm_kv_cache_memory_bytes",
                "trtllm_max_num_tokens",
            }
            for field_name in positive_integer_fields & load_override.keys():
                value = load_override[field_name]
                if not isinstance(value, int) or value <= 0:
                    raise ValueError(f"{field_name} load override must be a positive integer")
                replacement_kwargs[field_name] = value

            if "trtllm_enable_chunked_prefill" in load_override:
                chunked_prefill = load_override["trtllm_enable_chunked_prefill"]
                if not isinstance(chunked_prefill, bool):
                    raise ValueError(
                        "trtllm_enable_chunked_prefill load override must be a boolean"
                    )
                replacement_kwargs["trtllm_enable_chunked_prefill"] = chunked_prefill

            if "trtllm_kv_cache_dtype" in load_override:
                kv_cache_dtype = load_override["trtllm_kv_cache_dtype"]
                if not isinstance(kv_cache_dtype, str):
                    raise ValueError(
                        "trtllm_kv_cache_dtype load override must be one of: auto, fp8, nvfp4"
                    )
                normalized_dtype = kv_cache_dtype.strip().lower()
                if normalized_dtype not in {"auto", "fp8", "nvfp4"}:
                    raise ValueError(
                        "trtllm_kv_cache_dtype load override must be one of: auto, fp8, nvfp4"
                    )
                replacement_kwargs["trtllm_kv_cache_dtype"] = normalized_dtype

            return replace(model_settings, **replacement_kwargs)

        if resolved_backend == "sglang_serve":
            supported = {
                "sglang_context_length",
                "sglang_mem_fraction_static",
                "sglang_max_total_tokens",
                "sglang_chunked_prefill_size",
                "sglang_kv_cache_dtype",
                "sglang_speculative_algorithm",
                "sglang_speculative_draft_model",
                "sglang_speculative_num_steps",
                "sglang_speculative_num_draft_tokens",
                "sglang_speculative_eagle_topk",
            }
            unsupported = sorted(set(load_override) - supported)
            if unsupported:
                names = ", ".join(unsupported)
                raise ValueError(f"unsupported load override for sglang_serve backend: {names}")

            replacement_kwargs: dict[str, object | None] = {"enabled": True}
            positive_integer_fields = {
                "sglang_context_length",
                "sglang_max_total_tokens",
                "sglang_speculative_num_steps",
                "sglang_speculative_num_draft_tokens",
                "sglang_speculative_eagle_topk",
            }
            for field_name in positive_integer_fields & load_override.keys():
                value = load_override[field_name]
                if not isinstance(value, int) or value <= 0:
                    raise ValueError(f"{field_name} load override must be a positive integer")
                replacement_kwargs[field_name] = value

            if "sglang_mem_fraction_static" in load_override:
                value = load_override["sglang_mem_fraction_static"]
                if (
                    not isinstance(value, (float, int))
                    or isinstance(value, bool)
                    or value <= 0.0
                    or value > 1.0
                ):
                    raise ValueError(
                        "sglang_mem_fraction_static load override must be greater than 0 and at most 1"
                    )
                replacement_kwargs["sglang_mem_fraction_static"] = float(value)

            if "sglang_chunked_prefill_size" in load_override:
                value = load_override["sglang_chunked_prefill_size"]
                if not isinstance(value, int) or value == 0 or value < -1:
                    raise ValueError(
                        "sglang_chunked_prefill_size load override must be -1 or a positive integer"
                    )
                replacement_kwargs["sglang_chunked_prefill_size"] = value

            string_or_null_fields = {
                "sglang_speculative_algorithm",
                "sglang_speculative_draft_model",
            }
            for field_name in string_or_null_fields & load_override.keys():
                value = load_override[field_name]
                if value is not None:
                    if not isinstance(value, str) or value.strip() == "":
                        raise ValueError(
                            f"{field_name} load override must be a non-empty string or null"
                        )
                    value = value.strip()
                replacement_kwargs[field_name] = value

            if "sglang_kv_cache_dtype" in load_override:
                value = load_override["sglang_kv_cache_dtype"]
                if not isinstance(value, str) or value.strip() == "":
                    raise ValueError(
                        "sglang_kv_cache_dtype load override must be a non-empty string"
                    )
                replacement_kwargs["sglang_kv_cache_dtype"] = value.strip().lower()

            effective_settings = replace(model_settings, **replacement_kwargs)
            if (
                effective_settings.sglang_speculative_algorithm is not None
                and effective_settings.sglang_speculative_eagle_topk == 1
            ):
                expected_draft_tokens = (
                    effective_settings.sglang_speculative_num_steps + 1
                )
                if (
                    "sglang_speculative_num_draft_tokens" in load_override
                    and effective_settings.sglang_speculative_num_draft_tokens
                    != expected_draft_tokens
                ):
                    raise ValueError(
                        "sglang_speculative_num_draft_tokens must equal "
                        "sglang_speculative_num_steps + 1 when "
                        "sglang_speculative_eagle_topk is 1"
                    )
                effective_settings = replace(
                    effective_settings,
                    sglang_speculative_num_draft_tokens=expected_draft_tokens,
                )
            return effective_settings

        if resolved_backend == "llama_server":
            unsupported = sorted(
                field_name
                for field_name in load_override
                if field_name
                not in {
                    "llama_server_n_ctx",
                    "llama_server_image_max_tokens",
                    "llama_server_spec_type",
                    "llama_server_spec_draft_n_max",
                    "llama_server_spec_draft_p_min",
                }
            )
            if unsupported:
                names = ", ".join(unsupported)
                raise ValueError(f"unsupported load override for llama_server backend: {names}")

            replacement_kwargs: dict[str, object | None] = {"enabled": True}

            if "llama_server_n_ctx" in load_override:
                n_ctx = load_override["llama_server_n_ctx"]
                if n_ctx is not None and (not isinstance(n_ctx, int) or n_ctx <= 0):
                    raise ValueError("llama_server_n_ctx load override must be a positive integer or null")
                replacement_kwargs["llama_server_n_ctx"] = n_ctx

            if "llama_server_image_max_tokens" in load_override:
                image_max_tokens = load_override["llama_server_image_max_tokens"]
                if image_max_tokens is not None and (
                    not isinstance(image_max_tokens, int) or image_max_tokens <= 0
                ):
                    raise ValueError("llama_server_image_max_tokens load override must be a positive integer or null")
                replacement_kwargs["llama_server_image_max_tokens"] = image_max_tokens

            if "llama_server_spec_type" in load_override:
                spec_type = load_override["llama_server_spec_type"]
                if spec_type is not None:
                    if not isinstance(spec_type, str) or spec_type.strip() != "draft-mtp":
                        raise ValueError("llama_server_spec_type load override must be 'draft-mtp' or null")
                    spec_type = spec_type.strip()
                replacement_kwargs["llama_server_spec_type"] = spec_type

            if "llama_server_spec_draft_n_max" in load_override:
                draft_n_max = load_override["llama_server_spec_draft_n_max"]
                if draft_n_max is not None and (
                    not isinstance(draft_n_max, int) or draft_n_max < 1 or draft_n_max > 6
                ):
                    raise ValueError(
                        "llama_server_spec_draft_n_max load override must be an integer between 1 and 6 or null"
                    )
                replacement_kwargs["llama_server_spec_draft_n_max"] = draft_n_max

            if "llama_server_spec_draft_p_min" in load_override:
                draft_p_min = load_override["llama_server_spec_draft_p_min"]
                if draft_p_min is not None and (
                    not isinstance(draft_p_min, (float, int)) or draft_p_min < 0.0 or draft_p_min > 1.0
                ):
                    raise ValueError(
                        "llama_server_spec_draft_p_min load override must be between 0.0 and 1.0 or null"
                    )
                replacement_kwargs["llama_server_spec_draft_p_min"] = (
                    float(draft_p_min) if draft_p_min is not None else None
                )

            return replace(model_settings, **replacement_kwargs)

        raise ValueError(f"load overrides are not supported for backend: {resolved_backend!r}")

    def _build_backend_engine(self, backend: str, settings: AppSettings):
        engine_module = import_module("app.engine")
        if backend == "anthropic_remote":
            return engine_module.AnthropicRemoteEngine(settings)
        if backend == "ct2":
            return engine_module.Ct2Engine(settings)
        if backend == "exllamav3":
            return engine_module.ExLlamaV3Engine(settings)
        if backend == "llama_cpp":
            return engine_module.LlamaCppEngine(settings)
        if backend == "llama_server":
            return engine_module.LlamaServerEngine(settings)
        if backend == "openai_remote":
            return engine_module.OpenAIRemoteEngine(settings)
        if backend == "sglang_serve":
            return engine_module.SglangServeEngine(settings)
        if backend == "trtllm_serve":
            return engine_module.TrtllmServeEngine(settings)
        if backend == "vllm":
            return engine_module.VllmEngine(settings)
        if backend == "vllm_serve":
            return engine_module.VllmServeEngine(settings)
        if backend == "stub":
            return engine_module.StubEngine(settings)
        raise ValueError(f"unsupported engine backend: {backend!r}")

    def _parse_exllama_cache_quant(self, cache_quant: str) -> tuple[int, int]:
        split = [part.strip() for part in cache_quant.split(",") if part.strip() != ""]
        if len(split) == 1:
            bits = int(split[0])
            return bits, bits
        if len(split) == 2:
            return int(split[0]), int(split[1])
        raise ValueError("exllama_cache_quant load override must be '<bits>' or '<k_bits>,<v_bits>'")

    def _validate_gguf_cache_type_name(self, cache_type_name: str) -> None:
        try:
            import llama_cpp as llama_cpp_module
        except ImportError:
            return
        _resolve_gguf_cache_type_constant(cache_type_name, llama_cpp_module=llama_cpp_module)

    def close(self) -> None:
        self._scheduler.close()
        with self._state_lock:
            runtimes = list(self._models.values())
            self._models.clear()
            self._model_engines.clear()
            self._loaded_replica_ids.clear()
            for state in self._model_states.values():
                if state.lifecycle in {"loaded", "loading", "unloading"}:
                    state.lifecycle = "unloaded"
                    state.inflight_requests = 0
                    state.effective_settings = None
            self._state_changed.notify_all()
        for runtime in runtimes:
            self._cleanup_runtime(runtime)
