from __future__ import annotations

import builtins
from concurrent.futures import CancelledError
import importlib.util
import sys
import threading
import time
import types
import unittest
from unittest import mock

HAS_PYDANTIC = importlib.util.find_spec("pydantic") is not None

if HAS_PYDANTIC:
    from app.config import AppSettings
    from app.config import EngineSettings
    from app.config import FairnessSettings
    from app.config import ModelSettings
    from app.config import ServiceSettings
    import app.engine as engine_module
    import app.engine.router as router_module
    from app.engine.common import _model_definition_payload
    from app.engine.scheduler import EngineStreamEvent
    from app.engine import ModelRouterEngine
    from app.engine import build_engine
    from app.schemas import AdminLoadRequest
    from app.schemas import EngineResult
    from app.schemas import FileContent
    from app.schemas import FileSpec
    from app.schemas import ResponseRequest
    from app.schemas import ResponseMetrics


@unittest.skipUnless(HAS_PYDANTIC, "pydantic not installed")
class ModelRouterEngineTests(unittest.TestCase):
    def test_model_definition_scopes_thinking_budget_to_vllm_serve(self) -> None:
        model = ModelSettings(
            model_path=None,
            backend="vllm_serve",
            thinking_token_budget_max=512,
        )

        self.assertIn(
            "thinking_token_budget_max",
            _model_definition_payload(model, resolved_backend="vllm_serve"),
        )
        self.assertNotIn(
            "thinking_token_budget_max",
            _model_definition_payload(model, resolved_backend="ct2"),
        )

    def test_dispatches_by_model_backend(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "ct2-model": ModelSettings(model_path="/models/ct2"),
                    "exl-model": ModelSettings(model_path="/models/exl3", backend="exllamav3"),
                },
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"ct2:{request.model}")

        class FakeExLlamaV3Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"exl3:{request.model}")

        with (
            mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine),
            mock.patch.object(engine_module, "ExLlamaV3Engine", FakeExLlamaV3Engine),
        ):
            engine = ModelRouterEngine(settings)
            ct2_result = engine.complete(ResponseRequest(model="ct2-model", input="hello"))
            exl_result = engine.complete(ResponseRequest(model="exl-model", input="hello"))

        self.assertEqual(ct2_result.text, "ct2:ct2-model#1")
        self.assertEqual(exl_result.text, "exl3:exl-model#1")
        self.assertEqual(sorted(engine._models.keys()), ["ct2-model#1", "exl-model#1"])

    def test_dispatches_llama_cpp_backend(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "ct2-model": ModelSettings(model_path="/models/ct2"),
                    "gguf-model": ModelSettings(
                        model_path="/models/test.gguf",
                        backend="llama_cpp",
                    ),
                },
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"ct2:{request.model}")

        class FakeLlamaCppEngine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"gguf:{request.model}")

        with (
            mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine),
            mock.patch.object(engine_module, "LlamaCppEngine", FakeLlamaCppEngine),
        ):
            engine = ModelRouterEngine(settings)
            gguf_result = engine.complete(ResponseRequest(model="gguf-model", input="hello"))

        self.assertEqual(gguf_result.text, "gguf:gguf-model#1")

    def test_rejects_thinking_override_when_model_has_no_thinking_capability(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "gguf-model": ModelSettings(
                        model_path="/models/test.gguf",
                        backend="llama_cpp",
                        prompt_format="generic",
                    ),
                },
            ),
        )

        class FakeLlamaCppEngine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"gguf:{request.model}")

        with mock.patch.object(engine_module, "LlamaCppEngine", FakeLlamaCppEngine):
            engine = ModelRouterEngine(settings)

            with self.assertRaises(engine_module.RequestAdmissionError) as exc_info:
                engine.complete(
                    ResponseRequest(
                        model="gguf-model",
                        input="hello",
                        thinking="enabled",
                    )
                )

        self.assertEqual(exc_info.exception.code, "thinking_unsupported")

    def test_rejects_file_input_when_model_does_not_advertise_it(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "local-model": ModelSettings(model_path="/models/ct2"),
                },
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=request.model)

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)
            with self.assertRaises(engine_module.RequestAdmissionError) as exc_info:
                engine.complete(
                    ResponseRequest(
                        model="local-model",
                        input=[
                            FileContent(
                                file=FileSpec(
                                    filename="paper.pdf",
                                    file_data="data:application/pdf;base64,JVBERi0=",
                                )
                            )
                        ],
                    )
                )

        self.assertEqual(exc_info.exception.code, "file_input_unsupported")

    def test_rejects_vllm_serve_only_controls_on_other_backends(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={"local-model": ModelSettings(model_path="/models/ct2")},
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}

            def complete(self, request: ResponseRequest) -> EngineResult:
                raise AssertionError("unsupported request must not reach the backend")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)
            for fields, code in (
                ({"response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "result", "schema": {"type": "object"}},
                }}, "response_format_unsupported"),
                ({"decoding": {"use_recommended": True}}, "recommended_decoding_unsupported"),
                ({"decoding": {"min_p": 0}}, "min_p_unsupported"),
                ({"decoding": {"presence_penalty": 1.5}}, "presence_penalty_unsupported"),
                ({"decoding": {"skip_special_tokens": False}}, "skip_special_tokens_unsupported"),
            ):
                with self.subTest(code=code):
                    with self.assertRaises(engine_module.RequestAdmissionError) as exc_info:
                        engine.complete(ResponseRequest.model_validate(
                            {"model": "local-model", "input": "hello", **fields}
                        ))
                    self.assertEqual(exc_info.exception.code, code)

    def test_rejects_mm_processor_kwargs_before_an_unsupported_backend(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={"local-model": ModelSettings(model_path="/models/ct2")},
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}

            def complete(self, request: ResponseRequest) -> EngineResult:
                raise AssertionError("unsupported request must not reach the backend")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)
            with self.assertRaises(engine_module.RequestAdmissionError) as exc_info:
                engine.complete(
                    ResponseRequest(
                        model="local-model",
                        input="hello",
                        mm_processor_kwargs={"max_soft_tokens": 560},
                    )
                )

        self.assertEqual(exc_info.exception.code, "mm_processor_kwargs_unsupported")

    def test_dispatches_openai_remote_backend_with_remote_admission(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "remote-model": ModelSettings(
                        model_path=None,
                        backend="openai_remote",
                        remote_api_kind="chat_completions",
                        remote_base_url="https://api.example.com/v1",
                        remote_api_key_env="EXAMPLE_API_KEY",
                        remote_model="provider-model",
                        ordered_system_messages=True,
                        target_inflight=3,
                    ),
                    "remote-default": ModelSettings(
                        model_path=None,
                        backend="openai_remote",
                        remote_api_kind="chat_completions",
                        remote_base_url="https://api.example.com/v1",
                        remote_api_key_env="EXAMPLE_API_KEY",
                        remote_model="provider-default",
                    ),
                },
            ),
        )

        class FakeOpenAIRemoteEngine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"remote:{request.model}")

        with mock.patch.object(engine_module, "OpenAIRemoteEngine", FakeOpenAIRemoteEngine):
            engine = ModelRouterEngine(settings)
            self.addCleanup(engine.close)
            messages = [
                {"role": "user", "content": "Hello."},
                {"role": "assistant", "content": "Hello."},
                {"role": "system", "content": "Current turn context."},
                {"role": "user", "content": "What time is it?"},
            ]

            with self.assertRaises(engine_module.RequestAdmissionError) as exc_info:
                engine.complete(ResponseRequest(model="remote-model", messages=messages))
            with self.assertRaises(engine_module.RequestAdmissionError) as ordered_error:
                engine.complete(ResponseRequest(model="remote-default", messages=messages, allow_remote=True))

            remote_result = engine.complete(
                ResponseRequest(
                    model="remote-model",
                    messages=messages,
                    allow_remote=True,
                )
            )

        self.assertEqual(exc_info.exception.code, "remote_execution_disallowed")
        self.assertEqual(ordered_error.exception.code, "ordered_system_messages_unsupported")
        self.assertEqual(remote_result.text, "remote:remote-model#1")
        models = {model["name"]: model for model in engine.admin_models_payload()["models"]}
        self.assertEqual(models["remote-model"]["effective_target_inflight"], 3)
        self.assertTrue(models["remote-model"]["capabilities"]["ordered_system_messages"])
        self.assertFalse(models["remote-default"]["capabilities"]["ordered_system_messages"])

    def test_dispatches_anthropic_remote_backend_with_remote_admission(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "claude-model": ModelSettings(
                        model_path=None,
                        backend="anthropic_remote",
                        remote_api_kind="messages",
                        remote_base_url="https://api.anthropic.com/v1",
                        remote_api_key_env="ANTHROPIC_API_KEY",
                        remote_model="claude-sonnet-5-5",
                        remote_thinking="disabled",
                        target_inflight=2,
                    ),
                },
            ),
        )

        class FakeAnthropicRemoteEngine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"claude:{request.model}")

        with mock.patch.object(
            engine_module,
            "AnthropicRemoteEngine",
            FakeAnthropicRemoteEngine,
        ):
            engine = ModelRouterEngine(settings)

            with self.assertRaises(engine_module.RequestAdmissionError) as remote_exc:
                engine.complete(ResponseRequest(model="claude-model", input="hello"))

            with self.assertRaises(engine_module.RequestAdmissionError) as thinking_exc:
                engine.complete(
                    ResponseRequest(
                        model="claude-model",
                        input="hello",
                        allow_remote=True,
                        thinking="enabled",
                    )
                )

            result = engine.complete(
                ResponseRequest(
                    model="claude-model",
                    input="hello",
                    allow_remote=True,
                    thinking="disabled",
                )
            )
            model = engine.admin_models_payload()["models"][0]

        self.assertEqual(remote_exc.exception.code, "remote_execution_disallowed")
        self.assertEqual(thinking_exc.exception.code, "thinking_unsupported")
        self.assertEqual(result.text, "claude:claude-model#1")
        self.assertEqual(model["resolved_backend"], "anthropic_remote")
        self.assertEqual(model["effective_target_inflight"], 2)
        self.assertEqual(
            model["capabilities"]["thinking_modes"],
            ["default", "disabled"],
        )
        self.assertEqual(
            model["load_constraints"]["target_inflight"]["minimum"],
            1,
        )

    def test_dispatches_llama_server_backend_as_local_runtime(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "llama-model": ModelSettings(
                        model_path="/models/model.gguf",
                        backend="llama_server",
                        target_inflight=3,
                    ),
                },
            ),
        )
        runtime = types.SimpleNamespace(closed=False)

        def close_runtime() -> None:
            runtime.closed = True

        runtime.close = close_runtime

        class FakeLlamaServerEngine:
            def __init__(self, scoped_settings):
                self._models = {name: runtime for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"llama-server:{request.model}")

        with mock.patch.object(engine_module, "LlamaServerEngine", FakeLlamaServerEngine):
            engine = ModelRouterEngine(settings)
            result = engine.complete(ResponseRequest(model="llama-model", input="hello"))
            model = engine.admin_models_payload()["models"][0]
            entry = engine.unload_model("llama-model")

        self.assertEqual(result.text, "llama-server:llama-model#1")
        self.assertEqual(model["effective_target_inflight"], 3)
        self.assertEqual(entry["runtime_state"], "unloaded")
        self.assertTrue(runtime.closed)

    def test_dispatches_vllm_serve_backend_as_local_runtime(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "vllm-model": ModelSettings(
                        model_path=None,
                        backend="vllm_serve",
                        prompt_format="gemma4_template",
                        vllm_model="/models/gemma4",
                        thinking_token_budget_max=512,
                        target_inflight=3,
                    ),
                },
            ),
        )
        runtime = types.SimpleNamespace(closed=False)

        def close_runtime() -> None:
            runtime.closed = True

        runtime.close = close_runtime

        class FakeVllmServeEngine:
            def __init__(self, scoped_settings):
                self._models = {name: runtime for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"vllm-serve:{request.model}")

        with mock.patch.object(engine_module, "VllmServeEngine", FakeVllmServeEngine):
            engine = ModelRouterEngine(settings)
            result = engine.complete(
                ResponseRequest(model="vllm-model", input="hello", thinking="enabled")
            )
            model = engine.admin_models_payload()["models"][0]
            entry = engine.unload_model("vllm-model")

        self.assertEqual(result.text, "vllm-serve:vllm-model#1")
        self.assertEqual(model["effective_target_inflight"], 3)
        self.assertEqual(
            model["capabilities"]["thinking_modes"],
            ["default", "enabled", "disabled"],
        )
        self.assertEqual(
            model["capabilities"]["thinking_token_budget"],
            {"minimum": 1, "maximum": 512},
        )
        self.assertEqual(entry["runtime_state"], "unloaded")
        self.assertTrue(runtime.closed)

    def test_vllm_serve_stream_uses_scheduler_and_preserves_deltas(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "vllm-model": ModelSettings(
                        model_path=None,
                        backend="vllm_serve",
                        vllm_model="/models/gemma4",
                        target_inflight=2,
                    ),
                },
            ),
        )
        runtime = types.SimpleNamespace(close=lambda: None)

        class FakeVllmServeEngine:
            def __init__(self, scoped_settings):
                self._models = {name: runtime for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                raise AssertionError(f"stream request used complete(): {request.model}")

            def stream(self, request, emit, cancellation) -> EngineResult:
                del cancellation
                emit(EngineStreamEvent("output_text.delta", "Hel"))
                emit(EngineStreamEvent("output_text.delta", "lo"))
                return EngineResult(
                    text="Hello",
                    metrics=ResponseMetrics(
                        engine_output_tokens=2,
                        engine_finish_reason="stop",
                    ),
                )

        with mock.patch.object(engine_module, "VllmServeEngine", FakeVllmServeEngine):
            engine = ModelRouterEngine(settings)
            stream = engine.stream(
                ResponseRequest(model="vllm-model", input="hello", stream=True)
            )
            self.assertIsNotNone(stream)
            events = []
            deadline = time.monotonic() + 1.0
            while not stream.done and time.monotonic() < deadline:
                event = stream.poll()
                if event is not None:
                    events.append(event)
                else:
                    time.sleep(0.001)
            while (event := stream.poll()) is not None:
                events.append(event)
            result = stream.result()
            model = engine.admin_models_payload()["models"][0]
            engine.close()

        self.assertEqual([event.delta for event in events], ["Hel", "lo"])
        self.assertEqual(result.text, "Hello")
        self.assertEqual(result.metrics.engine_finish_reason, "stop")
        self.assertIsNotNone(result.metrics.engine_queue_wait_ms)
        self.assertIsNotNone(result.metrics.backend_inference_wall_ms)
        self.assertIsNotNone(result.metrics.engine_total_wall_ms)
        self.assertEqual(model["runtime_inflight"], 0)
        self.assertEqual(model["inflight_requests"], 0)

    def test_queued_stream_cancellation_releases_router_inflight_count(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                models={
                    "vllm-model": ModelSettings(
                        model_path=None,
                        backend="vllm_serve",
                        vllm_model="/models/gemma4",
                        target_inflight=1,
                    ),
                },
            ),
        )
        running_started = threading.Event()
        runtime = types.SimpleNamespace(close=lambda: None)

        class FakeVllmServeEngine:
            def __init__(self, scoped_settings):
                self._models = {name: runtime for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                raise AssertionError(f"stream request used complete(): {request.model}")

            def stream(self, request, emit, cancellation) -> EngineResult:
                if request.input != "running":
                    raise AssertionError("cancelled queued stream reached the backend")
                running_started.set()
                emit(EngineStreamEvent("output_text.delta", "partial"))
                while not cancellation.cancelled:
                    time.sleep(0.001)
                return EngineResult(
                    text="partial",
                    metrics=ResponseMetrics(engine_finish_reason="cancelled"),
                )

        with mock.patch.object(engine_module, "VllmServeEngine", FakeVllmServeEngine):
            engine = ModelRouterEngine(settings)
        try:
            running = engine.stream(
                ResponseRequest(model="vllm-model", input="running", stream=True)
            )
            self.assertTrue(running_started.wait(timeout=1.0))
            queued = engine.stream(
                ResponseRequest(model="vllm-model", input="queued", stream=True)
            )
            model = engine.admin_models_payload()["models"][0]
            self.assertEqual(model["inflight_requests"], 2)
            self.assertEqual(model["queue_depth"], 1)

            queued.cancel()

            with self.assertRaises(CancelledError):
                queued.result()
            model = engine.admin_models_payload()["models"][0]
            self.assertEqual(model["inflight_requests"], 1)
            self.assertEqual(model["queue_depth"], 0)

            running.cancel()
            self.assertEqual(
                running.result().metrics.engine_finish_reason,
                "cancelled",
            )
            self.assertEqual(
                engine.admin_models_payload()["models"][0]["inflight_requests"],
                0,
            )
        finally:
            engine.close()

    def test_admin_advertises_reasoning_defaults_for_both_kinds_of_controls(self) -> None:
        models = {
            "effort": ModelSettings(model_path=None, backend="vllm_serve", enabled=False,
                                    reasoning_efforts=("none", "low"), reasoning_default="low"),
            "binary": ModelSettings(model_path=None, backend="vllm_serve", enabled=False,
                                    prompt_format="gemma4_template", enable_thinking=False),
        }
        engine = ModelRouterEngine(AppSettings(engine=EngineSettings(models=models)))
        try:
            entries = engine.admin_models_payload()["models"]
            self.assertEqual({item["name"]: item["capabilities"]["reasoning_default"] for item in entries},
                             {"effort": "low", "binary": "disabled"})
        finally:
            engine.close()

    def test_rejects_unsupported_reasoning_controls(self) -> None:
        engine = ModelRouterEngine.__new__(ModelRouterEngine)
        engine._settings = AppSettings(engine=EngineSettings())
        model_settings = ModelSettings(
            model_path=None,
            reasoning_efforts=("none", "low"),
            thinking_token_budget_max=512,
        )

        with self.assertRaises(engine_module.RequestAdmissionError) as exc_info:
            engine._validate_reasoning_controls(
                ResponseRequest(model="gemma4", input="hello", reasoning_effort="high"),
                model_settings,
            )
        self.assertEqual(exc_info.exception.code, "reasoning_effort_unsupported")

        with self.assertRaises(engine_module.RequestAdmissionError) as exc_info:
            engine._validate_reasoning_controls(
                ResponseRequest(
                    model="gemma4",
                    input="hello",
                    thinking="enabled",
                    thinking_token_budget=256,
                ),
                model_settings,
            )
        self.assertEqual(exc_info.exception.code, "thinking_token_budget_exhausts_output")

        engine._validate_reasoning_controls(
            ResponseRequest(
                model="gemma4",
                input="hello",
                reasoning_effort="low",
                thinking_token_budget=128,
            ),
            model_settings,
        )

    def test_mm_processor_kwargs_may_lower_a_configured_value_on_vllm_serve(self) -> None:
        model_settings = ModelSettings(
            model_path=None,
            backend="vllm_serve",
            vllm_mm_processor_kwargs=(("max_soft_tokens", 1120),),
        )

        def request(values):
            return ResponseRequest(model="gemma4", input="hello", mm_processor_kwargs=values)

        ModelRouterEngine._validate_mm_processor_kwargs(
            request({"max_soft_tokens": 560}), "vllm_serve", model_settings
        )
        ModelRouterEngine._validate_mm_processor_kwargs(
            request({"max_soft_tokens": 1120}), "vllm_serve", model_settings
        )
        for values, backend, code in (
            ({"max_soft_tokens": 1121}, "vllm_serve", "mm_processor_kwargs_out_of_range"),
            ({"max_pixels": 1000}, "vllm_serve", "mm_processor_kwargs_unsupported"),
            ({"max_soft_tokens": 560}, "vllm", "mm_processor_kwargs_unsupported"),
        ):
            with self.assertRaises(engine_module.RequestAdmissionError) as exc_info:
                ModelRouterEngine._validate_mm_processor_kwargs(
                    request(values), backend, model_settings
                )
            self.assertEqual(exc_info.exception.code, code)
            self.assertEqual(exc_info.exception.status_code, 400)

        with self.assertRaises(engine_module.RequestAdmissionError) as exc_info:
            ModelRouterEngine._validate_mm_processor_kwargs(
                request({"max_soft_tokens": 560}),
                "vllm_serve",
                ModelSettings(model_path=None, backend="vllm_serve"),
            )
        self.assertEqual(exc_info.exception.code, "mm_processor_kwargs_unsupported")

    def test_mm_processor_kwargs_are_admitted_against_the_loaded_override(self) -> None:
        # A vllm_max_pixels load override changes the value the server launches with, so
        # admission follows the loaded settings, lowered or raised, not the catalog entry.
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "vision-model": ModelSettings(
                        model_path=None,
                        backend="vllm_serve",
                        vllm_model="/models/vision",
                        enabled=False,
                        vllm_mm_processor_kwargs=(("max_pixels", 1_572_864),),
                    ),
                },
            ),
        )
        launched = []
        sent = []

        class FakeVllmServeEngine:
            def __init__(self, scoped_settings):
                launched.extend(
                    dict(model.vllm_mm_processor_kwargs)
                    for model in scoped_settings.engine.models.values()
                )
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                sent.append(request.mm_processor_kwargs)
                return EngineResult(text="ok")

        def request(max_pixels: int) -> ResponseRequest:
            return ResponseRequest(
                model="vision-model", input="hello", mm_processor_kwargs={"max_pixels": max_pixels}
            )

        with mock.patch.object(engine_module, "VllmServeEngine", FakeVllmServeEngine):
            engine = ModelRouterEngine(settings)
            engine.load_model("vision-model", AdminLoadRequest(vllm_max_pixels=1_000_000))
            engine.complete(request(1_000_000))
            with self.assertRaises(engine_module.RequestAdmissionError) as lowered:
                engine.complete(request(1_200_000))
            engine.unload_model("vision-model")
            engine.load_model("vision-model", AdminLoadRequest(vllm_max_pixels=2_000_000))
            engine.complete(request(1_800_000))
            engine.unload_model("vision-model")
            unloaded = engine._model_states["vision-model"].effective_settings
            engine.load_model("vision-model")
            with self.assertRaises(engine_module.RequestAdmissionError) as catalog:
                engine.complete(request(1_800_000))
            engine.close()
            closed = engine._model_states["vision-model"].effective_settings

        self.assertIsNone(unloaded)
        self.assertIsNone(closed)

        self.assertEqual(
            launched,
            [{"max_pixels": 1_000_000}, {"max_pixels": 2_000_000}, {"max_pixels": 1_572_864}],
        )
        self.assertEqual(lowered.exception.code, "mm_processor_kwargs_out_of_range")
        self.assertEqual(catalog.exception.code, "mm_processor_kwargs_out_of_range")
        self.assertEqual(sent, [{"max_pixels": 1_000_000}, {"max_pixels": 1_800_000}])

    def test_dispatches_trtllm_serve_backend_as_local_runtime(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "trtllm-model": ModelSettings(
                        model_path=None,
                        backend="trtllm_serve",
                        prompt_format="gemma4_template",
                        trtllm_model="/models/gemma4",
                        target_inflight=3,
                    ),
                },
            ),
        )
        runtime = types.SimpleNamespace(closed=False)

        def close_runtime() -> None:
            runtime.closed = True

        runtime.close = close_runtime

        class FakeTrtllmServeEngine:
            def __init__(self, scoped_settings):
                self._models = {name: runtime for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"trtllm-serve:{request.model}")

        with mock.patch.object(
            engine_module,
            "TrtllmServeEngine",
            FakeTrtllmServeEngine,
        ):
            engine = ModelRouterEngine(settings)
            result = engine.complete(
                ResponseRequest(model="trtllm-model", input="hello")
            )
            model = engine.admin_models_payload()["models"][0]
            entry = engine.unload_model("trtllm-model")

        self.assertEqual(result.text, "trtllm-serve:trtllm-model#1")
        self.assertEqual(model["effective_target_inflight"], 3)
        self.assertEqual(
            model["capabilities"]["thinking_modes"],
            ["default", "enabled", "disabled"],
        )
        self.assertEqual(model["capabilities"]["response_formats"], ["text"])
        self.assertEqual(model["definition"]["trtllm_model"], "/models/gemma4")
        self.assertEqual(entry["runtime_state"], "unloaded")
        self.assertTrue(runtime.closed)

    def test_dispatches_sglang_serve_backend_as_local_runtime(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "sglang-model": ModelSettings(
                        model_path=None,
                        backend="sglang_serve",
                        prompt_format="gemma4_template",
                        sglang_model="/models/gemma4",
                        target_inflight=4,
                    ),
                },
            ),
        )
        runtime = types.SimpleNamespace(closed=False)

        def close_runtime() -> None:
            runtime.closed = True

        runtime.close = close_runtime

        class FakeSglangServeEngine:
            def __init__(self, scoped_settings):
                self._models = {name: runtime for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"sglang-serve:{request.model}")

        with mock.patch.object(
            engine_module,
            "SglangServeEngine",
            FakeSglangServeEngine,
        ):
            engine = ModelRouterEngine(settings)
            result = engine.complete(
                ResponseRequest(model="sglang-model", input="hello")
            )
            model = engine.admin_models_payload()["models"][0]
            entry = engine.unload_model("sglang-model")

        self.assertEqual(result.text, "sglang-serve:sglang-model#1")
        self.assertEqual(model["effective_target_inflight"], 4)
        self.assertEqual(
            model["capabilities"]["thinking_modes"],
            ["default", "enabled", "disabled"],
        )
        self.assertEqual(model["definition"]["sglang_model"], "/models/gemma4")
        self.assertEqual(entry["runtime_state"], "unloaded")
        self.assertTrue(runtime.closed)

    def test_build_engine_uses_model_router_for_non_stub_backends(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "ct2-model": ModelSettings(model_path="/models/ct2"),
                },
            ),
        )

        with mock.patch.object(engine_module.ModelRouterEngine, "__init__", return_value=None) as router_init:
            engine = build_engine(settings)

        self.assertIsInstance(engine, ModelRouterEngine)
        router_init.assert_called_once_with(settings)

    def test_build_engine_uses_model_router_for_empty_stub_catalog(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(backend="stub", models={}),
        )

        engine = build_engine(settings)

        self.assertIsInstance(engine, ModelRouterEngine)
        self.assertEqual(engine.admin_models_payload(), {"models": []})
        engine.close()

    def test_admin_models_payload_reports_loaded_failed_and_unloaded(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "ct2-model": ModelSettings(model_path="/models/ct2"),
                    "broken-model": ModelSettings(model_path="/models/broken"),
                    "disabled-model": ModelSettings(model_path="/models/disabled", enabled=False),
                },
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {}
                self._load_errors = {}
                for model_name in scoped_settings.engine.models:
                    if model_name.startswith("broken-model#"):
                        self._load_errors[model_name] = "boom"
                    else:
                        self._models[model_name] = object()

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"ct2:{request.model}")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)

        payload = engine.admin_models_payload()

        self.assertEqual(len(payload["models"]), 3)

        loaded_model = payload["models"][0]
        self.assertEqual(loaded_model["name"], "ct2-model")
        self.assertEqual(loaded_model["runtime_state"], "loaded")
        self.assertTrue(loaded_model["is_loaded"])
        self.assertEqual(loaded_model["replicas"], 1)
        self.assertEqual(loaded_model["replica_max"], 1)
        self.assertEqual(loaded_model["loaded_replicas"], 1)
        self.assertIsNone(loaded_model["last_error"])
        self.assertEqual(loaded_model["queue_depth"], 0)
        self.assertEqual(loaded_model["runtime_inflight"], 0)
        self.assertEqual(loaded_model["configured_target_inflight"], 1)
        self.assertEqual(loaded_model["effective_target_inflight"], 1)
        self.assertIn("vram_estimate_mib", loaded_model)
        self.assertIn("vram_estimate_source", loaded_model)
        self.assertEqual(loaded_model["load_constraints"], {})
        self.assertEqual(loaded_model["load_recommendations"], {})
        self.assertIn("device", loaded_model["definition"])
        self.assertIn("compute_type", loaded_model["definition"])
        self.assertNotIn("exllama_cache_size", loaded_model["definition"])
        self.assertNotIn("gguf_n_ctx", loaded_model["definition"])

        failed_model = payload["models"][1]
        self.assertEqual(failed_model["name"], "broken-model")
        self.assertEqual(failed_model["runtime_state"], "failed")
        self.assertFalse(failed_model["is_loaded"])
        self.assertEqual(failed_model["replicas"], 1)
        self.assertEqual(failed_model["replica_max"], 1)
        self.assertEqual(failed_model["loaded_replicas"], 0)
        self.assertEqual(failed_model["last_error"], "broken-model#1: boom")
        self.assertEqual(failed_model["queue_depth"], 0)
        self.assertEqual(failed_model["runtime_inflight"], 0)
        self.assertEqual(failed_model["configured_target_inflight"], 1)
        self.assertEqual(failed_model["effective_target_inflight"], 1)
        self.assertIn("vram_estimate_mib", failed_model)
        self.assertIn("vram_estimate_source", failed_model)
        self.assertEqual(failed_model["load_constraints"], {})
        self.assertEqual(failed_model["load_recommendations"], {})
        self.assertIn("device", failed_model["definition"])
        self.assertIn("compute_type", failed_model["definition"])
        self.assertNotIn("exllama_cache_size", failed_model["definition"])
        self.assertNotIn("gguf_n_ctx", failed_model["definition"])

        unloaded_model = payload["models"][2]
        self.assertEqual(unloaded_model["name"], "disabled-model")
        self.assertEqual(unloaded_model["runtime_state"], "unloaded")
        self.assertFalse(unloaded_model["is_loaded"])
        self.assertEqual(unloaded_model["replicas"], 1)
        self.assertEqual(unloaded_model["replica_max"], 1)
        self.assertEqual(unloaded_model["loaded_replicas"], 0)
        self.assertIsNone(unloaded_model["last_error"])
        self.assertEqual(unloaded_model["queue_depth"], 0)
        self.assertEqual(unloaded_model["runtime_inflight"], 0)
        self.assertEqual(unloaded_model["configured_target_inflight"], 1)
        self.assertEqual(unloaded_model["effective_target_inflight"], 1)
        self.assertIn("vram_estimate_mib", unloaded_model)
        self.assertIn("vram_estimate_source", unloaded_model)
        self.assertEqual(unloaded_model["load_constraints"], {})
        self.assertEqual(unloaded_model["load_recommendations"], {})
        self.assertIn("device", unloaded_model["definition"])
        self.assertIn("compute_type", unloaded_model["definition"])
        self.assertNotIn("exllama_cache_size", unloaded_model["definition"])
        self.assertNotIn("gguf_n_ctx", unloaded_model["definition"])

    def test_admin_models_payload_reports_gguf_load_constraints(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="llama_cpp",
                models={
                    "gguf-model": ModelSettings(model_path="/models/test.gguf", backend="llama_cpp"),
                },
            ),
        )

        class FakeLlamaCppEngine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"gguf:{request.model}")

        with mock.patch.object(engine_module, "LlamaCppEngine", FakeLlamaCppEngine):
            engine = ModelRouterEngine(settings)

        payload = engine.admin_models_payload()
        self.assertEqual(
            payload["models"][0]["load_constraints"],
            {
                "gguf_n_ctx": {
                    "kind": "integer",
                    "minimum": 1,
                    "step": 1,
                },
                "gguf_flash_attn": {
                    "kind": "enum",
                    "default": "auto",
                    "allowed_values": ["on", "off", "auto"],
                    "examples": ["auto", "on", "off"],
                },
                "gguf_type_k": {
                    "kind": "string_or_null",
                    "format": "ggml_type_name",
                    "default": "f16",
                    "allowed_values": ["f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"],
                    "examples": ["f16", "q8_0", "q4_0"],
                },
                "gguf_type_v": {
                    "kind": "string_or_null",
                    "format": "ggml_type_name",
                    "default": "f16",
                    "allowed_values": ["f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"],
                    "examples": ["f16", "q8_0", "q4_0"],
                },
            },
        )
        self.assertIn("gguf_n_ctx", payload["models"][0]["definition"])
        self.assertIn("gguf_flash_attn", payload["models"][0]["definition"])
        self.assertIn("gguf_type_k", payload["models"][0]["definition"])
        self.assertIn("gguf_type_v", payload["models"][0]["definition"])
        self.assertEqual(
            payload["models"][0]["load_recommendations"],
            {
                "gguf_cache_type_pairs": {
                    "kind": "pair_presets",
                    "fields": ["gguf_type_k", "gguf_type_v"],
                    "recommended_pairs": [
                        {
                            "label": "f16/f16",
                            "gguf_type_k": "f16",
                            "gguf_type_v": "f16",
                        },
                        {
                            "label": "q8_0/q8_0",
                            "gguf_type_k": "q8_0",
                            "gguf_type_v": "q8_0",
                        },
                        {
                            "label": "q4_0/q4_0",
                            "gguf_type_k": "q4_0",
                            "gguf_type_v": "q4_0",
                        },
                    ],
                    "notes": [
                        "Service-curated presets for GGUF cache types.",
                        "Prefer symmetric GGUF K/V pairs by default; asymmetric pairs may reduce or disable GPU offload in upstream llama.cpp.",
                    ],
                }
            },
        )
        self.assertNotIn("device", payload["models"][0]["definition"])
        self.assertNotIn("compute_type", payload["models"][0]["definition"])
        self.assertNotIn("exllama_cache_size", payload["models"][0]["definition"])

    def test_admin_models_payload_reports_exllamav3_load_constraints(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="exllamav3",
                models={
                    "exl-model": ModelSettings(model_path="/models/exl3", backend="exllamav3"),
                },
            ),
        )

        class FakeExLlamaV3Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"exllamav3:{request.model}")

        with mock.patch.object(engine_module, "ExLlamaV3Engine", FakeExLlamaV3Engine):
            engine = ModelRouterEngine(settings)

        payload = engine.admin_models_payload()
        self.assertEqual(
            payload["models"][0]["load_constraints"],
            {
                "exllama_cache_size": {
                    "kind": "integer",
                    "minimum": 256,
                    "step": 256,
                },
                "exllama_max_rq_tokens": {
                    "kind": "integer",
                    "minimum": 1,
                    "step": 1,
                },
                "exllama_cache_k_bits": {
                    "kind": "integer_or_null",
                    "minimum": 2,
                    "maximum": 8,
                    "default": None,
                    "null_means": "fp16",
                    "allowed_values": [2, 3, 4, 5, 6, 7, 8],
                },
                "exllama_cache_v_bits": {
                    "kind": "integer_or_null",
                    "minimum": 2,
                    "maximum": 8,
                    "default": None,
                    "null_means": "fp16",
                    "allowed_values": [2, 3, 4, 5, 6, 7, 8],
                },
                "exllama_cache_quant": {
                    "kind": "string_or_null",
                    "format": "<bits>|<k_bits>,<v_bits>",
                },
            },
        )
        self.assertIn("device", payload["models"][0]["definition"])
        self.assertIn("exllama_cache_size", payload["models"][0]["definition"])
        self.assertIn("exllama_max_rq_tokens", payload["models"][0]["definition"])
        self.assertEqual(
            payload["models"][0]["load_recommendations"],
            {
                "exllama_cache_bit_pairs": {
                    "kind": "pair_presets",
                    "fields": ["exllama_cache_k_bits", "exllama_cache_v_bits"],
                    "recommended_pairs": [
                        {
                            "label": "fp16",
                            "exllama_cache_k_bits": None,
                            "exllama_cache_v_bits": None,
                        },
                        {
                            "label": "8/8",
                            "exllama_cache_k_bits": 8,
                            "exllama_cache_v_bits": 8,
                        },
                        {
                            "label": "8/4",
                            "exllama_cache_k_bits": 8,
                            "exllama_cache_v_bits": 4,
                        },
                    ],
                    "notes": [
                        "Service-curated presets for ExLlamaV3 cache bits.",
                        "These presets are not an exhaustive list of valid ExLlamaV3 K/V bit pairs.",
                    ],
                }
            },
        )
        self.assertNotIn("compute_type", payload["models"][0]["definition"])
        self.assertNotIn("gguf_n_ctx", payload["models"][0]["definition"])

    def test_tracks_inflight_requests_around_complete(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "ct2-model": ModelSettings(model_path="/models/ct2"),
                },
            ),
        )
        gate = threading.Event()
        entered = threading.Event()

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                entered.set()
                gate.wait(timeout=1.0)
                return EngineResult(text=f"ct2:{request.model}")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)

        result_holder: dict[str, EngineResult] = {}

        def run_complete() -> None:
            result_holder["result"] = engine.complete(ResponseRequest(model="ct2-model", input="hello"))

        thread = threading.Thread(target=run_complete)
        thread.start()
        entered.wait(timeout=1.0)

        payload = engine.admin_models_payload()
        self.assertEqual(payload["models"][0]["inflight_requests"], 1)
        self.assertEqual(payload["models"][0]["queue_depth"], 0)
        self.assertEqual(payload["models"][0]["runtime_inflight"], 1)

        gate.set()
        thread.join(timeout=1.0)

        self.assertEqual(result_holder["result"].text, "ct2:ct2-model#1")
        self.assertIsNotNone(result_holder["result"].metrics.engine_queue_wait_ms)
        self.assertIsNotNone(result_holder["result"].metrics.backend_inference_wall_ms)
        self.assertIsNotNone(result_holder["result"].metrics.engine_total_wall_ms)
        self.assertIsNotNone(result_holder["result"].metrics.engine_outside_backend_wall_ms)
        self.assertIsNotNone(result_holder["result"].metrics.pool_total_wall_ms)
        self.assertGreaterEqual(result_holder["result"].metrics.engine_total_wall_ms, 0.0)
        self.assertGreaterEqual(result_holder["result"].metrics.pool_total_wall_ms, 0.0)
        self.assertGreaterEqual(result_holder["result"].metrics.backend_inference_wall_ms, 0.0)
        payload = engine.admin_models_payload()
        self.assertEqual(payload["models"][0]["inflight_requests"], 0)
        self.assertEqual(payload["models"][0]["queue_depth"], 0)
        self.assertEqual(payload["models"][0]["runtime_inflight"], 0)

    def test_scheduler_tracks_queued_work_separately_from_runtime_inflight(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "ct2-model": ModelSettings(model_path="/models/ct2", target_inflight=4),
                },
            ),
        )
        gate = threading.Event()
        entered = threading.Event()

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                entered.set()
                gate.wait(timeout=1.0)
                return EngineResult(text=f"ct2:{request.model}")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)

        results: list[EngineResult] = []

        def run_complete() -> None:
            result = engine.complete(ResponseRequest(model="ct2-model", input="hello"))
            results.append(result)

        first_thread = threading.Thread(target=run_complete)
        second_thread = threading.Thread(target=run_complete)
        first_thread.start()
        entered.wait(timeout=1.0)
        second_thread.start()
        time.sleep(0.05)

        payload = engine.admin_models_payload()["models"][0]
        self.assertEqual(payload["inflight_requests"], 2)
        self.assertEqual(payload["queue_depth"], 1)
        self.assertEqual(payload["runtime_inflight"], 1)
        self.assertEqual(payload["configured_target_inflight"], 4)
        self.assertEqual(payload["effective_target_inflight"], 1)
        self.assertEqual(payload["fairness"]["rejected_per_key_limit"], 0)
        self.assertEqual(payload["fairness"]["rejected_executor_limit"], 0)
        self.assertEqual(len(payload["fairness"]["keys"]), 1)
        self.assertIsNone(payload["fairness"]["keys"][0]["fairness_key"])
        self.assertEqual(payload["fairness"]["keys"][0]["pending"], 1)
        self.assertEqual(payload["fairness"]["keys"][0]["active"], 1)
        self.assertEqual(payload["fairness"]["keys"][0]["weight"], 1.0)
        self.assertGreaterEqual(payload["fairness"]["keys"][0]["score"], 0.0)

        gate.set()
        first_thread.join(timeout=1.0)
        second_thread.join(timeout=1.0)
        self.assertEqual([result.text for result in results], ["ct2:ct2-model#1", "ct2:ct2-model#1"])
        self.assertTrue(all(result.metrics.engine_total_wall_ms is not None for result in results))
        self.assertTrue(all(result.metrics.pool_total_wall_ms is not None for result in results))
        self.assertTrue(all(result.metrics.backend_inference_wall_ms is not None for result in results))
        self.assertTrue(any((result.metrics.engine_queue_wait_ms or 0.0) > 0.0 for result in results))
        self.assertTrue(
            all(
                (result.metrics.engine_total_wall_ms or 0.0) >= (result.metrics.backend_inference_wall_ms or 0.0)
                for result in results
            )
        )
        self.assertTrue(
            all(
                (result.metrics.pool_total_wall_ms or 0.0) >= (result.metrics.engine_total_wall_ms or 0.0)
                for result in results
            )
        )

    def test_unload_cancels_queued_work_and_drains_running_work(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "ct2-model": ModelSettings(model_path="/models/ct2"),
                },
            ),
        )
        gate = threading.Event()
        entered = threading.Event()

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                entered.set()
                gate.wait(timeout=1.0)
                return EngineResult(text=f"ct2:{request.model}")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)

        running_result: dict[str, str] = {}
        queued_error: dict[str, str] = {}
        unload_result: dict[str, dict[str, object]] = {}

        def run_first() -> None:
            running_result["text"] = engine.complete(ResponseRequest(model="ct2-model", input="first")).text

        def run_second() -> None:
            try:
                engine.complete(ResponseRequest(model="ct2-model", input="second"))
            except engine_module.ModelStateError as exc:
                queued_error["code"] = exc.code

        def run_unload() -> None:
            unload_result["entry"] = engine.unload_model("ct2-model")

        first_thread = threading.Thread(target=run_first)
        second_thread = threading.Thread(target=run_second)
        unload_thread = threading.Thread(target=run_unload)
        first_thread.start()
        entered.wait(timeout=1.0)
        second_thread.start()
        time.sleep(0.05)
        unload_thread.start()
        time.sleep(0.05)

        payload = engine.admin_models_payload()["models"][0]
        self.assertEqual(payload["runtime_state"], "unloading")
        self.assertEqual(payload["queue_depth"], 0)
        self.assertEqual(payload["runtime_inflight"], 1)

        gate.set()
        first_thread.join(timeout=1.0)
        second_thread.join(timeout=1.0)
        unload_thread.join(timeout=1.0)

        self.assertEqual(running_result["text"], "ct2:ct2-model#1")
        self.assertEqual(queued_error["code"], "model_unloading")
        self.assertEqual(unload_result["entry"]["runtime_state"], "unloaded")

    def test_load_model_can_load_disabled_model(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "enabled-model": ModelSettings(model_path="/models/enabled"),
                    "disabled-model": ModelSettings(model_path="/models/disabled", enabled=False),
                },
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"ct2:{request.model}")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)
            entry = engine.load_model("disabled-model")

        self.assertEqual(entry["name"], "disabled-model")
        self.assertEqual(entry["runtime_state"], "loaded")
        self.assertTrue(entry["is_loaded"])
        self.assertEqual(entry["loaded_replicas"], 1)
        self.assertIn("disabled-model#1", engine._models)
        self.assertEqual(engine.admin_models_payload()["models"][1]["runtime_state"], "loaded")

    def test_load_model_can_load_configured_replica_group(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "replica-model": ModelSettings(
                        model_path="/models/replica",
                        enabled=False,
                        replicas=2,
                        replica_max=3,
                    ),
                },
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"ct2:{request.model}")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)
            entry = engine.load_model("replica-model")

        self.assertEqual(entry["runtime_state"], "loaded")
        self.assertEqual(entry["replicas"], 2)
        self.assertEqual(entry["replica_max"], 3)
        self.assertEqual(entry["loaded_replicas"], 2)
        self.assertEqual(sorted(engine._models.keys()), ["replica-model#1", "replica-model#2"])
        self.assertEqual(engine.list_models_payload(), {"models": ["replica-model"]})

    def test_load_model_can_override_replica_count_while_unloaded(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "replica-model": ModelSettings(
                        model_path="/models/replica",
                        enabled=False,
                        replicas=1,
                        replica_max=3,
                    ),
                },
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"ct2:{request.model}")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)
            entry = engine.load_model("replica-model", AdminLoadRequest(replicas=2))

        self.assertEqual(entry["replicas"], 2)
        self.assertEqual(entry["replica_max"], 3)
        self.assertEqual(entry["loaded_replicas"], 2)
        self.assertEqual(sorted(engine._models.keys()), ["replica-model#1", "replica-model#2"])

    def test_load_model_can_override_target_inflight_while_unloaded(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "trtllm-model": ModelSettings(
                        model_path=None,
                        backend="trtllm_serve",
                        trtllm_model="/models/gemma4",
                        enabled=False,
                        target_inflight=2,
                    ),
                },
            ),
        )
        captured: dict[str, int] = {}

        class FakeTrtllmServeEngine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}
                captured["target_inflight"] = next(
                    iter(scoped_settings.engine.models.values())
                ).target_inflight

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"trtllm-serve:{request.model}")

        with mock.patch.object(
            engine_module,
            "TrtllmServeEngine",
            FakeTrtllmServeEngine,
        ):
            engine = ModelRouterEngine(settings)
            loaded = engine.load_model(
                "trtllm-model",
                AdminLoadRequest(target_inflight=6),
            )
            unloaded = engine.unload_model("trtllm-model")

        self.assertEqual(captured["target_inflight"], 6)
        self.assertEqual(loaded["configured_target_inflight"], 6)
        self.assertEqual(loaded["effective_target_inflight"], 6)
        self.assertEqual(loaded["load_override"], {"target_inflight": 6})
        self.assertEqual(loaded["definition"]["target_inflight"], 2)
        self.assertEqual(unloaded["configured_target_inflight"], 2)
        self.assertEqual(unloaded["effective_target_inflight"], 1)
        self.assertEqual(unloaded["load_override"], {})

    def test_target_inflight_load_override_is_rejected_for_clamped_backend(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported load override"):
            ModelRouterEngine.__new__(ModelRouterEngine)._apply_load_override(
                ModelSettings(model_path="/models/test.gguf", backend="llama_cpp"),
                resolved_backend="llama_cpp",
                load_override={"target_inflight": 2},
            )

    def test_scheduler_distributes_work_across_loaded_replicas(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "replica-model": ModelSettings(
                        model_path="/models/replica",
                        replicas=2,
                        replica_max=2,
                    ),
                },
            ),
        )
        gate = threading.Event()
        entered_replicas: list[str] = []
        entered_lock = threading.Lock()

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                with entered_lock:
                    entered_replicas.append(request.model)
                gate.wait(timeout=1.0)
                return EngineResult(text=f"ct2:{request.model}")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)

        results: list[EngineResult] = []

        def run_complete() -> None:
            results.append(engine.complete(ResponseRequest(model="replica-model", input="hello")))

        first_thread = threading.Thread(target=run_complete)
        second_thread = threading.Thread(target=run_complete)
        first_thread.start()
        second_thread.start()

        for _ in range(50):
            payload = engine.admin_models_payload()["models"][0]
            if payload["runtime_inflight"] == 2:
                break
            time.sleep(0.01)
        else:
            self.fail("replica group never reached runtime_inflight=2")

        payload = engine.admin_models_payload()["models"][0]
        self.assertEqual(payload["loaded_replicas"], 2)
        self.assertEqual(payload["queue_depth"], 0)
        self.assertEqual(payload["runtime_inflight"], 2)

        gate.set()
        first_thread.join(timeout=1.0)
        second_thread.join(timeout=1.0)

        self.assertEqual(sorted(entered_replicas), ["replica-model#1", "replica-model#2"])
        self.assertEqual(sorted(result.text for result in results), ["ct2:replica-model#1", "ct2:replica-model#2"])

    def test_load_model_applies_gguf_load_overrides(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="llama_cpp",
                models={
                    "gguf-model": ModelSettings(
                        model_path="/models/test.gguf",
                        backend="llama_cpp",
                        enabled=False,
                        gguf_n_ctx=4096,
                        gguf_flash_attn="off",
                        gguf_type_k="f16",
                        gguf_type_v="f16",
                    ),
                },
            ),
        )

        captured: dict[str, object] = {}

        class FakeBackend:
            def __init__(self):
                self._models = {}
                self._load_errors = {}

        engine = ModelRouterEngine(settings)

        def fake_build_backend(backend: str, scoped_settings: AppSettings):
            model_settings = next(iter(scoped_settings.engine.models.values()))
            captured["backend"] = backend
            captured["replica_ids"] = sorted(scoped_settings.engine.models.keys())
            captured["gguf_n_ctx"] = model_settings.gguf_n_ctx
            captured["gguf_flash_attn"] = model_settings.gguf_flash_attn
            captured["gguf_type_k"] = model_settings.gguf_type_k
            captured["gguf_type_v"] = model_settings.gguf_type_v
            backend_instance = FakeBackend()
            backend_instance._models = {name: object() for name in scoped_settings.engine.models}
            return backend_instance

        with mock.patch.object(engine, "_build_backend_engine", side_effect=fake_build_backend):
            entry = engine.load_model(
                "gguf-model",
                AdminLoadRequest(
                    gguf_n_ctx=32768,
                    gguf_flash_attn="AUTO",
                    gguf_type_k="Q8_0",
                    gguf_type_v="q4_0",
                ),
            )

        self.assertEqual(captured["backend"], "llama_cpp")
        self.assertEqual(captured["replica_ids"], ["gguf-model#1"])
        self.assertEqual(captured["gguf_n_ctx"], 32768)
        self.assertEqual(captured["gguf_flash_attn"], "auto")
        self.assertEqual(captured["gguf_type_k"], "q8_0")
        self.assertEqual(captured["gguf_type_v"], "q4_0")
        self.assertEqual(
            entry["load_override"],
            {"gguf_n_ctx": 32768, "gguf_flash_attn": "auto", "gguf_type_k": "Q8_0", "gguf_type_v": "q4_0"},
        )

    def test_load_model_applies_exllama_cache_overrides(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="exllamav3",
                models={
                    "exl-model": ModelSettings(
                        model_path="/models/exl3",
                        backend="exllamav3",
                        enabled=False,
                        exllama_cache_size=8192,
                        exllama_cache_quant="8,8",
                        exllama_max_rq_tokens=2048,
                    ),
                },
            ),
        )

        captured: dict[str, object] = {}

        class FakeBackend:
            def __init__(self):
                self._models = {}
                self._load_errors = {}

        engine = ModelRouterEngine(settings)

        def fake_build_backend(backend: str, scoped_settings: AppSettings):
            model_settings = next(iter(scoped_settings.engine.models.values()))
            captured["backend"] = backend
            captured["replica_ids"] = sorted(scoped_settings.engine.models.keys())
            captured["exllama_cache_size"] = model_settings.exllama_cache_size
            captured["exllama_cache_quant"] = model_settings.exllama_cache_quant
            captured["exllama_max_rq_tokens"] = model_settings.exllama_max_rq_tokens
            backend_instance = FakeBackend()
            backend_instance._models = {name: object() for name in scoped_settings.engine.models}
            return backend_instance

        with mock.patch.object(engine, "_build_backend_engine", side_effect=fake_build_backend):
            entry = engine.load_model(
                "exl-model",
                AdminLoadRequest(
                    exllama_cache_size=16384,
                    exllama_cache_k_bits=8,
                    exllama_cache_v_bits=4,
                    exllama_max_rq_tokens=8192,
                ),
            )

        self.assertEqual(captured["backend"], "exllamav3")
        self.assertEqual(captured["replica_ids"], ["exl-model#1"])
        self.assertEqual(captured["exllama_cache_size"], 16384)
        self.assertEqual(captured["exllama_cache_quant"], "8,4")
        self.assertEqual(captured["exllama_max_rq_tokens"], 8192)
        self.assertEqual(
            entry["load_override"],
            {
                "exllama_cache_size": 16384,
                "exllama_cache_quant": "8,4",
                "exllama_max_rq_tokens": 8192,
            },
        )

    def test_load_model_applies_llama_server_load_overrides(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="llama_server",
                models={
                    "llama-model": ModelSettings(
                        model_path="/models/model.gguf",
                        backend="llama_server",
                        enabled=False,
                        llama_server_n_ctx=4096,
                        llama_server_image_max_tokens=256,
                        llama_server_spec_type=None,
                        llama_server_spec_draft_n_max=None,
                        llama_server_spec_draft_p_min=None,
                    ),
                },
            ),
        )

        captured: dict[str, object] = {}

        class FakeBackend:
            def __init__(self):
                self._models = {}
                self._load_errors = {}

        engine = ModelRouterEngine(settings)

        def fake_build_backend(backend: str, scoped_settings: AppSettings):
            model_settings = next(iter(scoped_settings.engine.models.values()))
            captured["backend"] = backend
            captured["replica_ids"] = sorted(scoped_settings.engine.models.keys())
            captured["llama_server_n_ctx"] = model_settings.llama_server_n_ctx
            captured["llama_server_image_max_tokens"] = model_settings.llama_server_image_max_tokens
            captured["llama_server_spec_type"] = model_settings.llama_server_spec_type
            captured["llama_server_spec_draft_n_max"] = model_settings.llama_server_spec_draft_n_max
            captured["llama_server_spec_draft_p_min"] = model_settings.llama_server_spec_draft_p_min
            backend_instance = FakeBackend()
            backend_instance._models = {name: object() for name in scoped_settings.engine.models}
            return backend_instance

        with mock.patch.object(engine, "_build_backend_engine", side_effect=fake_build_backend):
            entry = engine.load_model(
                "llama-model",
                AdminLoadRequest(
                    llama_server_n_ctx=8192,
                    llama_server_image_max_tokens=512,
                    llama_server_spec_type="draft-mtp",
                    llama_server_spec_draft_n_max=4,
                    llama_server_spec_draft_p_min=0.25,
                ),
            )

        self.assertEqual(captured["backend"], "llama_server")
        self.assertEqual(captured["replica_ids"], ["llama-model#1"])
        self.assertEqual(captured["llama_server_n_ctx"], 8192)
        self.assertEqual(captured["llama_server_image_max_tokens"], 512)
        self.assertEqual(captured["llama_server_spec_type"], "draft-mtp")
        self.assertEqual(captured["llama_server_spec_draft_n_max"], 4)
        self.assertEqual(captured["llama_server_spec_draft_p_min"], 0.25)
        self.assertEqual(
            entry["load_override"],
            {
                "llama_server_n_ctx": 8192,
                "llama_server_image_max_tokens": 512,
                "llama_server_spec_type": "draft-mtp",
                "llama_server_spec_draft_n_max": 4,
                "llama_server_spec_draft_p_min": 0.25,
            },
        )

    def test_load_model_applies_vllm_serve_load_overrides(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="vllm_serve",
                models={
                    "vllm-model": ModelSettings(
                        model_path=None,
                        backend="vllm_serve",
                        vllm_model="/models/gemma4",
                        enabled=False,
                        vllm_max_model_len=4096,
                        vllm_kv_cache_dtype="auto",
                        vllm_kv_cache_memory_bytes=None,
                        vllm_mm_processor_kwargs=(("min_pixels", 100), ("max_pixels", 1000)),
                        vllm_speculative_method=None,
                        vllm_speculative_model=None,
                        vllm_speculative_moe_backend=None,
                        vllm_speculative_attention_backend=None,
                        vllm_num_speculative_tokens=1,
                    ),
                },
            ),
        )

        captured: dict[str, object] = {}

        class FakeBackend:
            def __init__(self):
                self._models = {}
                self._load_errors = {}

        engine = ModelRouterEngine(settings)

        def fake_build_backend(backend: str, scoped_settings: AppSettings):
            model_settings = next(iter(scoped_settings.engine.models.values()))
            captured["backend"] = backend
            captured["replica_ids"] = sorted(scoped_settings.engine.models.keys())
            captured["vllm_max_model_len"] = model_settings.vllm_max_model_len
            captured["vllm_kv_cache_dtype"] = model_settings.vllm_kv_cache_dtype
            captured["vllm_kv_cache_memory_bytes"] = model_settings.vllm_kv_cache_memory_bytes
            captured["vllm_mm_processor_kwargs"] = model_settings.vllm_mm_processor_kwargs
            captured["vllm_speculative_method"] = model_settings.vllm_speculative_method
            captured["vllm_speculative_model"] = model_settings.vllm_speculative_model
            captured["vllm_speculative_moe_backend"] = model_settings.vllm_speculative_moe_backend
            captured["vllm_speculative_attention_backend"] = model_settings.vllm_speculative_attention_backend
            captured["vllm_num_speculative_tokens"] = model_settings.vllm_num_speculative_tokens
            backend_instance = FakeBackend()
            backend_instance._models = {name: object() for name in scoped_settings.engine.models}
            return backend_instance

        with mock.patch.object(engine, "_build_backend_engine", side_effect=fake_build_backend):
            entry = engine.load_model(
                "vllm-model",
                AdminLoadRequest(
                    vllm_max_model_len=8192,
                    vllm_kv_cache_dtype="fp8",
                    vllm_kv_cache_memory_bytes=2147483648,
                    vllm_max_pixels=4014080,
                    vllm_speculative_method="mtp",
                    vllm_speculative_model="google/gemma-4-26B-A4B-it-assistant",
                    vllm_speculative_moe_backend="triton",
                    vllm_speculative_attention_backend="triton_attn",
                    vllm_num_speculative_tokens=2,
                ),
            )

        self.assertEqual(captured["backend"], "vllm_serve")
        self.assertEqual(captured["replica_ids"], ["vllm-model#1"])
        self.assertEqual(captured["vllm_max_model_len"], 8192)
        self.assertEqual(captured["vllm_kv_cache_dtype"], "fp8")
        self.assertEqual(captured["vllm_kv_cache_memory_bytes"], 2147483648)
        self.assertEqual(
            captured["vllm_mm_processor_kwargs"],
            (("min_pixels", 100), ("max_pixels", 4014080)),
        )
        self.assertEqual(captured["vllm_speculative_method"], "mtp")
        self.assertEqual(captured["vllm_speculative_model"], "google/gemma-4-26B-A4B-it-assistant")
        self.assertEqual(captured["vllm_speculative_moe_backend"], "triton")
        self.assertEqual(captured["vllm_speculative_attention_backend"], "triton_attn")
        self.assertEqual(captured["vllm_num_speculative_tokens"], 2)
        self.assertEqual(
            entry["load_override"],
            {
                "vllm_max_model_len": 8192,
                "vllm_kv_cache_dtype": "fp8",
                "vllm_kv_cache_memory_bytes": 2147483648,
                "vllm_max_pixels": 4014080,
                "vllm_speculative_method": "mtp",
                "vllm_speculative_model": "google/gemma-4-26B-A4B-it-assistant",
                "vllm_speculative_moe_backend": "triton",
                "vllm_speculative_attention_backend": "triton_attn",
                "vllm_num_speculative_tokens": 2,
            },
        )

    def test_load_model_forces_enabled_on_scoped_settings(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "enabled-model": ModelSettings(model_path="/models/enabled"),
                    "disabled-model": ModelSettings(model_path="/models/disabled", enabled=False),
                },
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"ct2:{request.model}")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)

        captured: dict[str, object] = {}

        class FakeBackend:
            def __init__(self):
                self._models = {}
                self._load_errors = {}

        def fake_build_backend(backend: str, scoped_settings: AppSettings):
            del backend
            model_settings = next(iter(scoped_settings.engine.models.values()))
            captured["replica_ids"] = sorted(scoped_settings.engine.models.keys())
            captured["enabled"] = model_settings.enabled
            backend_instance = FakeBackend()
            backend_instance._models = {name: object() for name in scoped_settings.engine.models}
            return backend_instance

        with mock.patch.object(engine, "_build_backend_engine", side_effect=fake_build_backend):
            engine.load_model("disabled-model")

        self.assertEqual(captured["replica_ids"], ["disabled-model#1"])
        self.assertTrue(captured["enabled"])

    def test_load_model_is_idempotent_for_loaded_model(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "enabled-model": ModelSettings(model_path="/models/enabled"),
                },
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"ct2:{request.model}")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)
            with mock.patch.object(engine, "_build_backend_engine") as build_backend_engine:
                entry = engine.load_model("enabled-model")

        self.assertEqual(entry["runtime_state"], "loaded")
        build_backend_engine.assert_not_called()

    def test_load_model_rejects_override_while_model_is_already_loaded(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="llama_cpp",
                models={
                    "gguf-model": ModelSettings(model_path="/models/test.gguf", backend="llama_cpp"),
                },
            ),
        )

        class FakeLlamaCppEngine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"gguf:{request.model}")

        with mock.patch.object(engine_module, "LlamaCppEngine", FakeLlamaCppEngine):
            engine = ModelRouterEngine(settings)

        with self.assertRaises(ValueError) as exc_info:
            engine.load_model("gguf-model", AdminLoadRequest(gguf_n_ctx=32768))

        self.assertEqual(
            str(exc_info.exception),
            "replica count and load overrides can only be applied while the model is unloaded or failed; unload first",
        )

    def test_load_model_rejects_backend_mismatched_override(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="llama_cpp",
                models={
                    "gguf-model": ModelSettings(model_path="/models/test.gguf", backend="llama_cpp", enabled=False),
                },
            ),
        )

        engine = ModelRouterEngine(settings)

        with self.assertRaises(ValueError) as exc_info:
            engine.load_model("gguf-model", AdminLoadRequest(exllama_cache_size=16384))

        self.assertEqual(
            str(exc_info.exception),
            "unsupported load override for llama_cpp backend: exllama_cache_size",
        )

    def test_load_model_rejects_invalid_gguf_cache_type_override(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="llama_cpp",
                models={
                    "gguf-model": ModelSettings(model_path="/models/test.gguf", backend="llama_cpp", enabled=False),
                },
            ),
        )

        engine = ModelRouterEngine(settings)

        with self.assertRaises(ValueError) as exc_info:
            engine.load_model("gguf-model", AdminLoadRequest(gguf_type_k="q8-0"))

        self.assertEqual(
            str(exc_info.exception),
            "GGUF cache type must contain only letters, digits, and underscores",
        )

    def test_load_model_rejects_invalid_gguf_flash_attn_override(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="llama_cpp",
                models={
                    "gguf-model": ModelSettings(model_path="/models/test.gguf", backend="llama_cpp", enabled=False),
                },
            ),
        )

        engine = ModelRouterEngine(settings)

        with self.assertRaises(ValueError) as exc_info:
            engine.load_model("gguf-model", AdminLoadRequest(gguf_flash_attn="sometimes"))

        self.assertEqual(
            str(exc_info.exception),
            "gguf_flash_attn must be one of: on, off, auto",
        )

    def test_load_model_rejects_unknown_gguf_cache_type_override(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="llama_cpp",
                models={
                    "gguf-model": ModelSettings(model_path="/models/test.gguf", backend="llama_cpp", enabled=False),
                },
            ),
        )

        fake_llama_cpp = types.ModuleType("llama_cpp")
        fake_llama_cpp.GGML_TYPE_Q8_0 = 17
        fake_llama_cpp.GGML_TYPE_Q4_0 = 18

        engine = ModelRouterEngine(settings)

        with mock.patch.dict(sys.modules, {"llama_cpp": fake_llama_cpp}):
            with self.assertRaises(ValueError) as exc_info:
                engine.load_model("gguf-model", AdminLoadRequest(gguf_type_k="foo"))

        self.assertEqual(str(exc_info.exception), "unsupported GGUF cache type: 'foo'")

    def test_load_model_rejects_partial_exllama_cache_bits_override(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="exllamav3",
                models={
                    "exl-model": ModelSettings(model_path="/models/exl3", backend="exllamav3", enabled=False),
                },
            ),
        )

        engine = ModelRouterEngine(settings)

        with self.assertRaises(ValueError) as exc_info:
            engine.load_model("exl-model", AdminLoadRequest(exllama_cache_k_bits=8))

        self.assertEqual(
            str(exc_info.exception),
            "exllama_cache_k_bits and exllama_cache_v_bits must be provided together",
        )

    def test_load_model_rejects_mixed_exllama_quant_and_cache_bits_override(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="exllamav3",
                models={
                    "exl-model": ModelSettings(model_path="/models/exl3", backend="exllamav3", enabled=False),
                },
            ),
        )

        engine = ModelRouterEngine(settings)

        with self.assertRaises(ValueError) as exc_info:
            engine.load_model(
                "exl-model",
                AdminLoadRequest(exllama_cache_quant="8,8", exllama_cache_k_bits=8, exllama_cache_v_bits=4),
            )

        self.assertEqual(
            str(exc_info.exception),
            "exllama_cache_quant cannot be combined with exllama_cache_k_bits/exllama_cache_v_bits",
        )

    def test_load_model_rejects_model_that_is_unloading(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "enabled-model": ModelSettings(model_path="/models/enabled"),
                    "other-model": ModelSettings(model_path="/models/other", enabled=False),
                },
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"ct2:{request.model}")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)

        engine._model_states["other-model"].lifecycle = "unloading"

        with self.assertRaises(engine_module.ModelStateError) as exc_info:
            engine.load_model("other-model")

        self.assertEqual(exc_info.exception.code, "model_unloading")

    def test_load_model_marks_failure_and_retains_error(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "enabled-model": ModelSettings(model_path="/models/enabled"),
                    "broken-model": ModelSettings(model_path="/models/broken", enabled=False),
                },
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                if any(model_name.startswith("broken-model#") for model_name in scoped_settings.engine.models):
                    self._models = {}
                    self._load_errors = {name: "boom" for name in scoped_settings.engine.models}
                else:
                    self._models = {name: object() for name in scoped_settings.engine.models}
                    self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"ct2:{request.model}")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)
            with self.assertRaises(RuntimeError) as exc_info:
                engine.load_model("broken-model")

        self.assertEqual(str(exc_info.exception), "broken-model#1: boom")
        payload = engine.admin_models_payload()
        broken_model = payload["models"][1]
        self.assertEqual(broken_model["name"], "broken-model")
        self.assertEqual(broken_model["runtime_state"], "failed")
        self.assertEqual(broken_model["last_error"], "broken-model#1: boom")

    def test_unload_model_removes_loaded_model_and_cleans_up(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "loaded-model": ModelSettings(model_path="/models/loaded"),
                    "other-model": ModelSettings(model_path="/models/other"),
                },
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"ct2:{request.model}")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)
            with mock.patch.object(engine, "_cleanup_runtime") as cleanup_runtime:
                entry = engine.unload_model("other-model")

        self.assertEqual(entry["name"], "other-model")
        self.assertEqual(entry["runtime_state"], "unloaded")
        self.assertFalse(entry["is_loaded"])
        self.assertNotIn("other-model#1", engine._models)
        cleanup_runtime.assert_called_once()

    def test_cleanup_gguf_runtime_does_not_import_exllamav3(self) -> None:
        class FakeLlama:
            def __init__(self) -> None:
                self.closed = False

            def close(self) -> None:
                self.closed = True

        class FakeGgufRuntime:
            def __init__(self, llm: FakeLlama) -> None:
                self.llm = llm

        fake_llm = FakeLlama()
        runtime = FakeGgufRuntime(fake_llm)
        engine = ModelRouterEngine.__new__(ModelRouterEngine)
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.startswith("exllamav3"):
                raise AssertionError(
                    f"unexpected ExLlamaV3 import during GGUF cleanup: {name}"
                )
            return original_import(name, *args, **kwargs)

        with (
            mock.patch("builtins.__import__", side_effect=guarded_import),
            mock.patch.object(router_module, "_empty_cuda_allocator_cache"),
            mock.patch.object(router_module.gc, "collect"),
        ):
            engine._cleanup_runtime(runtime)

        self.assertTrue(fake_llm.closed)
        self.assertIsNone(runtime.llm)

    def test_unload_model_waits_for_inflight_and_blocks_new_requests(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "loaded-model": ModelSettings(model_path="/models/loaded"),
                    "other-model": ModelSettings(model_path="/models/other"),
                },
            ),
        )
        gate = threading.Event()
        entered = threading.Event()

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                if request.model == "other-model#1":
                    entered.set()
                    gate.wait(timeout=1.0)
                return EngineResult(text=f"ct2:{request.model}")

        with mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine):
            engine = ModelRouterEngine(settings)

        result_holder: dict[str, EngineResult] = {}
        unload_holder: dict[str, dict[str, object]] = {}

        def run_complete() -> None:
            result_holder["result"] = engine.complete(ResponseRequest(model="other-model", input="hello"))

        def run_unload() -> None:
            unload_holder["entry"] = engine.unload_model("other-model")

        request_thread = threading.Thread(target=run_complete)
        request_thread.start()
        entered.wait(timeout=1.0)

        unload_thread = threading.Thread(target=run_unload)
        unload_thread.start()

        for _ in range(50):
            payload = engine.admin_models_payload()
            other_model = payload["models"][1]
            if other_model["runtime_state"] == "unloading":
                break
            time.sleep(0.01)
        else:
            self.fail("model never entered unloading state")

        with self.assertRaises(engine_module.ModelStateError) as exc_info:
            engine.complete(ResponseRequest(model="other-model", input="hello again"))
        self.assertEqual(exc_info.exception.code, "model_unloading")

        gate.set()
        request_thread.join(timeout=1.0)
        unload_thread.join(timeout=1.0)

        self.assertEqual(result_holder["result"].text, "ct2:other-model#1")
        self.assertEqual(unload_holder["entry"]["runtime_state"], "unloaded")
        self.assertNotIn("other-model#1", engine._models)

    def test_reload_preserves_state_identity_while_unload_waits_for_inflight_request(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="stub",
                models={
                    "loaded-model": ModelSettings(
                        model_path="/models/loaded",
                        backend="stub",
                        enabled=True,
                    )
                },
            ),
        )
        engine = ModelRouterEngine(settings)
        release = threading.Event()
        entered = threading.Event()
        request_done = threading.Event()
        unload_done = threading.Event()
        thread_errors: list[BaseException] = []
        backend_engine = engine._model_engines["loaded-model#1"]
        original_complete = backend_engine.complete

        def blocking_complete(request: ResponseRequest) -> EngineResult:
            entered.set()
            release.wait(timeout=5.0)
            return original_complete(request)

        backend_engine.complete = blocking_complete

        def run_request() -> None:
            try:
                engine.complete(ResponseRequest(model="loaded-model", input="hello"))
            except BaseException as exc:
                thread_errors.append(exc)
            finally:
                request_done.set()

        def run_unload() -> None:
            try:
                engine.unload_model("loaded-model")
            except BaseException as exc:
                thread_errors.append(exc)
            finally:
                unload_done.set()

        request_thread = threading.Thread(target=run_request, daemon=True)
        unload_thread = threading.Thread(target=run_unload, daemon=True)
        try:
            request_thread.start()
            self.assertTrue(entered.wait(timeout=1.0))
            old_state = engine._model_states["loaded-model"]
            self.assertEqual(old_state.inflight_requests, 1)

            unload_thread.start()
            for _ in range(50):
                if old_state.lifecycle == "unloading":
                    break
                time.sleep(0.01)
            else:
                self.fail("model never entered unloading state")

            reloaded_settings = AppSettings(
                service=settings.service,
                engine=EngineSettings(
                    backend="stub",
                    models={
                        "loaded-model": settings.engine.models["loaded-model"],
                        "new-model": ModelSettings(
                            model_path="/models/new",
                            backend="stub",
                            enabled=False,
                        ),
                    },
                ),
            )
            payload = engine.reload_settings(reloaded_settings)

            self.assertEqual(payload["added_models"], ["new-model"])
            self.assertIs(engine._model_states["loaded-model"], old_state)
        finally:
            release.set()
            request_thread.join(timeout=2.0)
            unload_thread.join(timeout=2.0)

        self.assertTrue(request_done.is_set())
        self.assertTrue(unload_done.is_set())
        self.assertEqual(thread_errors, [])
        self.assertEqual(engine._model_states["loaded-model"].inflight_requests, 0)
        engine.close()

    def test_reload_settings_preserves_failed_state_for_enabled_only_change(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="stub",
                models={
                    "failed-model": ModelSettings(
                        model_path="/models/failed",
                        backend="stub",
                        enabled=False,
                    )
                },
            ),
        )
        engine = ModelRouterEngine(settings)
        state = engine._model_states["failed-model"]
        state.lifecycle = "failed"
        state.last_error = "cuda oom during previous load"
        state.observed_vram_mib = 4096
        reloaded_settings = AppSettings(
            service=settings.service,
            engine=EngineSettings(
                backend="stub",
                models={
                    "failed-model": ModelSettings(
                        model_path="/models/failed",
                        backend="stub",
                        enabled=True,
                    )
                },
            ),
        )

        payload = engine.reload_settings(reloaded_settings)

        reloaded_state = engine._model_states["failed-model"]
        self.assertEqual(payload["updated_models"], ["failed-model"])
        self.assertEqual(reloaded_state.lifecycle, "failed")
        self.assertEqual(reloaded_state.last_error, "cuda oom during previous load")
        self.assertEqual(reloaded_state.observed_vram_mib, 4096)
        self.assertTrue(reloaded_state.configured_enabled)
        engine.close()

    def test_reload_settings_replaces_scheduler_when_idle_fairness_changes(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="stub",
                models={},
                fairness=FairnessSettings(default_weight=1.0),
            ),
        )
        engine = ModelRouterEngine(settings)
        old_scheduler = engine._scheduler
        reloaded_settings = AppSettings(
            service=settings.service,
            engine=EngineSettings(
                backend="stub",
                models={},
                fairness=FairnessSettings(default_weight=2.0),
            ),
        )

        with mock.patch.object(old_scheduler, "close", wraps=old_scheduler.close) as close:
            engine.reload_settings(reloaded_settings)

        self.assertIsNot(engine._scheduler, old_scheduler)
        self.assertEqual(engine._scheduler._fairness_settings.default_weight, 2.0)
        close.assert_called_once_with()
        engine.close()

    def test_reload_settings_rejects_removing_loaded_model(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="stub",
                models={
                    "loaded-model": ModelSettings(
                        model_path="/models/loaded",
                        backend="stub",
                        enabled=True,
                    )
                },
            ),
        )
        engine = ModelRouterEngine(settings)
        reloaded_settings = AppSettings(
            service=settings.service,
            engine=EngineSettings(backend="stub", models={}),
        )

        with self.assertRaises(engine_module.SettingsReloadConflictError) as exc_info:
            engine.reload_settings(reloaded_settings)

        self.assertEqual(exc_info.exception.conflicts, ["engine.models.loaded-model"])
        self.assertEqual(engine.list_models_payload(), {"models": ["loaded-model"]})
        engine.close()

    def test_admin_gpu_memory_payload_reports_gpu_and_model_estimates(self) -> None:
        settings = AppSettings(
            service=ServiceSettings(),
            engine=EngineSettings(
                backend="ct2",
                models={
                    "enabled-model": ModelSettings(model_path="/models/enabled"),
                    "disabled-model": ModelSettings(model_path="/models/disabled", enabled=False),
                },
            ),
        )

        class FakeCt2Engine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}
                self._load_errors = {}

            def complete(self, request: ResponseRequest) -> EngineResult:
                return EngineResult(text=f"ct2:{request.model}")

        with (
            mock.patch.object(engine_module, "Ct2Engine", FakeCt2Engine),
            mock.patch.object(
                router_module,
                "_query_gpu_memory",
                return_value=(
                    [
                        {
                            "index": 0,
                            "name": "GPU0",
                            "used_mib": 12000,
                            "total_mib": 24000,
                            "used_over_total": "12000MiB / 24000MiB",
                        }
                    ],
                    None,
                ),
            ),
            mock.patch.object(
                router_module,
                "_estimate_model_artifact_size_mib",
                side_effect=[4096, 2048],
            ),
            mock.patch.object(router_module, "_query_primary_gpu_used_mib", return_value=None),
        ):
            engine = ModelRouterEngine(settings)
            payload = engine.admin_gpu_memory_payload()

        self.assertEqual(payload["gpus"][0]["used_over_total"], "12000MiB / 24000MiB")
        self.assertIsNone(payload["error"])
        self.assertEqual(payload["models"][0]["name"], "enabled-model")
        self.assertEqual(payload["models"][0]["vram_estimate_mib"], 4096)
        self.assertEqual(payload["models"][0]["vram_estimate_source"], "model_artifact_size")
        self.assertEqual(payload["models"][1]["name"], "disabled-model")
        self.assertEqual(payload["models"][1]["vram_estimate_mib"], 2048)
        self.assertEqual(payload["models"][1]["vram_estimate_source"], "model_artifact_size")


if __name__ == "__main__":
    unittest.main()
