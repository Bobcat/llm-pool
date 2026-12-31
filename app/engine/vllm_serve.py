from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from http.client import HTTPException
from http.client import HTTPResponse
import json
import os
import re
import signal
import socket
import subprocess
import time
from typing import Callable, ContextManager
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.request import Request
from urllib.request import urlopen

from app.config import AppSettings
from app.config import ModelSettings
from app.schemas import AudioContent
from app.schemas import DecodingParams
from app.schemas import EngineResult
from app.schemas import ImageContent
from app.schemas import Message
from app.schemas import ResponseMetrics
from app.schemas import ResponseRequest
from app.schemas import TextContent

from .chat_stream import open_chat_stream, stream_chat_completion
from .common import BackendExecutionError
from .common import LOGGER
from .common import ResolvedDecoding
from .common import _THINKING_CONTROL_PROMPT_FORMATS
from .common import _chat_completion_finish_reason
from .common import _chat_completion_metadata
from .common import _chat_completion_reasoning_tokens
from .common import _chat_sampling
from .common import _exception_message
from .common import _request_explicitly_enables_thinking
from .common import _resolve_request_enable_thinking
from .scheduler import CancellationToken
from .scheduler import EngineStreamEvent


_MAX_UPSTREAM_ERROR_BYTES = 64 * 1024


@dataclass
class VllmServeModelRuntime:
    config: ModelSettings
    process: subprocess.Popen
    base_url: str
    health_url: str
    remote_model: str
    timeout_s: float
    api_key: str | None
    stop_timeout_s: float
    context_window: int | None = None
    _closed: bool = field(default=False, init=False)

    def close(self) -> None:
        if self._closed:
            return
        # A failed server can exit while its GPU workers are still running.
        # The server PID is also the ID of its dedicated process group.
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
            if not self._wait_for_group_exit(self.stop_timeout_s):
                os.killpg(self.process.pid, signal.SIGKILL)
                if not self._wait_for_group_exit(5.0):
                    LOGGER.warning("vLLM serve process group %s remains after SIGKILL", self.process.pid)
        except ProcessLookupError:
            pass
        finally:
            self.process.poll()
        self._closed = True

    def _wait_for_group_exit(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while True:
            self.process.poll()
            try:
                os.killpg(self.process.pid, 0)
            except ProcessLookupError:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.1, remaining))


class VllmServeEngine:
    def __init__(self, settings: AppSettings) -> None:
        self.decoding_defaults = settings.engine.decoding
        self._models: dict[str, VllmServeModelRuntime] = {}
        self._load_errors: dict[str, str] = {}
        for model_name, model_settings in settings.engine.models.items():
            if not model_settings.enabled:
                continue
            try:
                self._models[model_name] = self._build_runtime(model_name, model_settings)
            except Exception as exc:
                self._load_errors[model_name] = _exception_message(exc)
                LOGGER.exception(
                    "Failed to start vllm serve for model '%s' from '%s'; skipping model.",
                    model_name,
                    model_settings.vllm_model or model_settings.model_path,
                )
        if not self._models:
            if self._load_errors:
                details = "; ".join(
                    f"{model_name}: {message}"
                    for model_name, message in sorted(self._load_errors.items())
                )
                raise ValueError(details)
            raise ValueError("no enabled vllm_serve models could be loaded")

    def complete(self, request: ResponseRequest) -> EngineResult:
        runtime = self._models.get(request.model)
        if runtime is None:
            raise ValueError(f"unknown model: {request.model!r}")

        decoding = self._resolve_decoding(request.decoding)
        self._log_unsupported_decoding(request)
        payload = self._chat_completions_payload(
            runtime=runtime,
            request=request,
            decoding=decoding,
        )

        started = time.perf_counter()
        response_payload = self._post_json(runtime, payload)
        wall_s = max(0.0, time.perf_counter() - started)

        text = self._extract_text(
            response_payload,
            allow_reasoning_only=_request_explicitly_enables_thinking(request),
        )
        choice = response_payload["choices"][0]
        message = choice["message"]
        reasoning = message.get("reasoning")
        reasoning_text = reasoning if isinstance(reasoning, str) and reasoning else None
        finish_reason = _chat_completion_finish_reason(response_payload)
        prompt_tokens, output_tokens, cached_tokens = self._extract_usage(response_payload)
        tokens_per_second = None
        if output_tokens is not None and wall_s > 0.0:
            tokens_per_second = output_tokens / wall_s
        return EngineResult(
            text=text,
            reasoning_text=reasoning_text,
            metadata={"upstream_response": _chat_completion_metadata(response_payload)},
            metrics=ResponseMetrics(
                backend_inference_wall_ms=wall_s * 1000.0,
                engine_prompt_tokens=prompt_tokens,
                engine_output_tokens=output_tokens,
                engine_reasoning_tokens=_chat_completion_reasoning_tokens(response_payload),
                engine_cached_prompt_tokens=cached_tokens,
                engine_context_window=runtime.context_window,
                engine_finish_reason=finish_reason,
                engine_tokens_per_second=tokens_per_second,
            ),
        )

    def stream(
        self,
        request: ResponseRequest,
        emit: Callable[[EngineStreamEvent], bool],
        cancellation: CancellationToken,
    ) -> EngineResult:
        runtime = self._models.get(request.model)
        if runtime is None:
            raise ValueError(f"unknown model: {request.model!r}")

        decoding = self._resolve_decoding(request.decoding)
        self._log_unsupported_decoding(request)
        payload = self._chat_completions_payload(
            runtime=runtime,
            request=request,
            decoding=decoding,
        )
        payload["stream"] = True
        payload["stream_options"] = {
            "include_usage": True,
            "continuous_usage_stats": True,
        }
        capture_prompt = (
            request.stream and request.return_prompt_text and runtime.config.vllm_serve_return_prompt_text
            and runtime.config.vllm_serve_host == "127.0.0.1"
        )
        if capture_prompt:
            payload["return_prompt_text"] = True

        # Muse buffers an entire invocation. A cut before its closing tag emits no tool delta.
        buffered_tool = None
        args = runtime.config.vllm_serve_extra_args
        if request.tools and request.tool_choice != "none" and ("--tool-call-parser", "muse") in zip(args, args[1:]):
            payload["return_token_ids"] = True
            buffered_tool = lambda ids: self._muse_recipient(runtime, ids)

        return stream_chat_completion(
            request, emit, cancellation,
            stream=self._open_stream(runtime, payload, cancellation),
            backend="vllm_serve",
            capture_prompt=capture_prompt,
            buffered_tool=buffered_tool,
            context_window=runtime.context_window,
            extract_usage=self._extract_usage,
        )

    def _muse_recipient(self, runtime: VllmServeModelRuntime, ids: list[int]) -> str | None:
        # Only decode a length-limited generation, on the same local vLLM server.
        request = Request(
            runtime.base_url.removesuffix("/v1") + "/detokenize",
            data=json.dumps({"model": runtime.remote_model, "tokens": ids, "skip_special_tokens": False}).encode(),
            headers=self._headers(runtime),
        )
        try:
            with urlopen(request, timeout=2) as response:
                decoded = json.loads(response.read())["prompt"]
        except (OSError, HTTPException, ValueError, KeyError, TypeError):
            LOGGER.warning("Could not identify the last Muse recipient")
            return None
        if isinstance(decoded, str):
            header, _, body = decoded.rpartition("<|message|>")
            # Muse allows the recipient to follow ordinary text without a separator.
            match = re.search(r"to=([A-Za-z0-9_.-]+)\s*$", header)
            if match and match[1] not in {"self", "user", "commentary", "developer"}:
                if body.lstrip().startswith(("<atem:function_calls>", "<atem:invoke ")):
                    return match[1]
        return None

    def _build_runtime(
        self,
        model_name: str,
        settings: ModelSettings,
    ) -> VllmServeModelRuntime:
        model_ref = self._model_ref(settings)
        if settings.vllm_serve_timeout_s <= 0.0:
            raise ValueError("vllm_serve_timeout_s must be greater than 0")
        if settings.vllm_serve_start_timeout_s <= 0.0:
            raise ValueError("vllm_serve_start_timeout_s must be greater than 0")
        if settings.vllm_serve_stop_timeout_s < 0.0:
            raise ValueError("vllm_serve_stop_timeout_s must be greater than or equal to 0")

        host = self._required_field(settings.vllm_serve_host, "vllm_serve_host")
        port = settings.vllm_serve_port or self._pick_free_port(host)
        remote_model = settings.vllm_serve_model_alias or model_name
        base_url = f"http://{host}:{port}/v1"
        runtime = VllmServeModelRuntime(
            config=settings,
            process=self._start_process(
                self._command(
                    settings=settings,
                    model_ref=model_ref,
                    host=host,
                    port=port,
                    remote_model=remote_model,
                ),
                settings=settings,
            ),
            base_url=base_url,
            health_url=f"{base_url}/models",
            remote_model=remote_model,
            timeout_s=settings.vllm_serve_timeout_s,
            api_key=settings.vllm_serve_api_key,
            stop_timeout_s=settings.vllm_serve_stop_timeout_s,
        )
        try:
            self._wait_until_ready(runtime, settings.vllm_serve_start_timeout_s)
        except Exception:
            try:
                runtime.close()
            except OSError:
                LOGGER.exception("Failed to clean up vLLM serve for model '%s' after startup failure", model_name)
            raise
        return runtime

    def _command(
        self,
        *,
        settings: ModelSettings,
        model_ref: str,
        host: str,
        port: int,
        remote_model: str,
    ) -> list[str]:
        if any(
            argument in {"--max-num-seqs", "--max_num_seqs"}
            or argument.startswith("--max-num-seqs=")
            or argument.startswith("--max_num_seqs=")
            for argument in settings.vllm_serve_extra_args
        ):
            raise ValueError("vLLM --max-num-seqs is controlled by target_inflight")
        command = [
            settings.vllm_serve_binary,
            "serve",
            model_ref,
            "--host",
            host,
            "--port",
            str(port),
            "--served-model-name",
            remote_model,
            "--dtype",
            settings.vllm_dtype,
            "--tensor-parallel-size",
            str(settings.vllm_tensor_parallel_size),
            "--enable-prompt-tokens-details",
        ]
        if settings.vllm_gpu_memory_utilization is not None:
            command.extend(["--gpu-memory-utilization", str(settings.vllm_gpu_memory_utilization)])
        if settings.vllm_kv_cache_memory_bytes is not None:
            command.extend(["--kv-cache-memory-bytes", str(settings.vllm_kv_cache_memory_bytes)])
        if settings.vllm_kv_cache_dtype and settings.vllm_kv_cache_dtype != "auto":
            command.extend(["--kv-cache-dtype", settings.vllm_kv_cache_dtype])
        if settings.vllm_max_model_len is not None:
            command.extend(["--max-model-len", str(settings.vllm_max_model_len)])
        if settings.vllm_trust_remote_code:
            command.append("--trust-remote-code")
        if settings.vllm_enforce_eager:
            command.append("--enforce-eager")
        if settings.vllm_limit_mm_per_prompt:
            command.extend([
                "--limit-mm-per-prompt",
                json.dumps(dict(settings.vllm_limit_mm_per_prompt), ensure_ascii=True),
            ])
        if settings.vllm_mm_processor_kwargs:
            command.extend([
                "--mm-processor-kwargs",
                json.dumps(dict(settings.vllm_mm_processor_kwargs), ensure_ascii=True),
            ])
        if settings.vllm_speculative_method:
            speculative_config: dict[str, object] = {
                "method": settings.vllm_speculative_method,
                "num_speculative_tokens": settings.vllm_num_speculative_tokens,
            }
            if settings.vllm_speculative_model is not None:
                speculative_config["model"] = settings.vllm_speculative_model
            if settings.vllm_speculative_moe_backend is not None:
                speculative_config["moe_backend"] = settings.vllm_speculative_moe_backend
            if settings.vllm_speculative_attention_backend is not None:
                speculative_config["attention_backend"] = settings.vllm_speculative_attention_backend
            command.extend([
                "--speculative-config",
                json.dumps(speculative_config, ensure_ascii=True),
            ])
        if settings.vllm_serve_api_key is not None:
            command.extend(["--api-key", settings.vllm_serve_api_key])
        command.extend(settings.vllm_serve_extra_args)
        command.extend(["--max-num-seqs", str(settings.target_inflight)])
        return command

    def _start_process(self, command: list[str], *, settings: ModelSettings) -> subprocess.Popen:
        try:
            return subprocess.Popen(
                command,
                env=self._subprocess_env(settings),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                start_new_session=True,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(f"vllm serve binary not found: {command[0]}") from exc

    @staticmethod
    def _subprocess_env(settings: ModelSettings) -> dict[str, str] | None:
        binary_dir = os.path.dirname(settings.vllm_serve_binary)
        if (
            not binary_dir
            and not settings.vllm_serve_library_path
            and not settings.vllm_serve_env
        ):
            return None
        env = os.environ.copy()
        if binary_dir:
            existing_path = env.get("PATH", "")
            env["PATH"] = os.pathsep.join(
                item for item in (binary_dir, existing_path) if item
            )
        if settings.vllm_serve_library_path:
            existing_library_path = env.get("LD_LIBRARY_PATH", "")
            path_items = [*settings.vllm_serve_library_path]
            if existing_library_path:
                path_items.append(existing_library_path)
            env["LD_LIBRARY_PATH"] = os.pathsep.join(path_items)
        for key, value in settings.vllm_serve_env:
            env[key] = value
        return env

    def _wait_until_ready(
        self,
        runtime: VllmServeModelRuntime,
        start_timeout_s: float,
    ) -> None:
        deadline = time.monotonic() + start_timeout_s
        last_error = "models endpoint did not respond"
        while time.monotonic() < deadline:
            return_code = runtime.process.poll()
            if return_code is not None:
                raise RuntimeError(f"vllm serve exited during startup with code {return_code}")
            try:
                self._get_health(runtime)
                return
            except Exception as exc:
                last_error = _exception_message(exc)
            time.sleep(0.25)
        raise RuntimeError(f"vllm serve did not become ready within {start_timeout_s:g}s: {last_error}")

    def _get_health(self, runtime: VllmServeModelRuntime) -> None:
        request = Request(
            runtime.health_url,
            headers=self._headers(runtime),
            method="GET",
        )
        with urlopen(request, timeout=1.0) as response:
            payload = json.load(response)
        entries = payload.get("data") if isinstance(payload, dict) else None
        for entry in entries if isinstance(entries, list) else ():
            if isinstance(entry, dict) and entry.get("id") == runtime.remote_model:
                limit = entry.get("max_model_len")
                if type(limit) is int and limit > 0:
                    runtime.context_window = limit
                break

    def _chat_completions_payload(
        self,
        *,
        runtime: VllmServeModelRuntime,
        request: ResponseRequest,
        decoding: ResolvedDecoding,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": runtime.remote_model,
            "messages": self._chat_messages(request),
            "max_tokens": decoding.max_tokens,
        }
        enable_thinking = _resolve_request_enable_thinking(request, runtime.config.enable_thinking)
        payload.update(_chat_sampling(
            request, runtime.config, enable_thinking,
            {"temperature": decoding.temperature, "top_k": decoding.top_k, "top_p": decoding.top_p},
        ))
        if request.decoding.presence_penalty is not None:
            payload["presence_penalty"] = request.decoding.presence_penalty
        if request.decoding.min_p is not None:
            payload["min_p"] = request.decoding.min_p
        if decoding.stop:
            payload["stop"] = decoding.stop
        if request.decoding.skip_special_tokens is not None:
            payload["skip_special_tokens"] = request.decoding.skip_special_tokens
        if request.tools:
            payload["tools"] = [tool.model_dump() for tool in request.tools]
            payload["tool_choice"] = request.tool_choice
            payload["parallel_tool_calls"] = request.parallel_tool_calls
        prompt_format = runtime.config.prompt_format
        if prompt_format in _THINKING_CONTROL_PROMPT_FORMATS["vllm_serve"] and enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        if request.thinking_token_budget is not None:
            payload["thinking_token_budget"] = request.thinking_token_budget
        if request.reasoning_effort is not None:
            if prompt_format == "muse_glimmer_template":
                payload["chat_template_kwargs"] = {"reasoning_strength": request.reasoning_effort}
            else:
                payload["reasoning_effort"] = request.reasoning_effort
        if request.mm_processor_kwargs:
            payload["mm_processor_kwargs"] = dict(request.mm_processor_kwargs)
        if request.response_format is not None:
            payload["response_format"] = request.response_format.model_dump(
                mode="python",
                by_alias=True,
                exclude_none=True,
            )
        return payload

    def _chat_messages(self, request: ResponseRequest) -> list[dict[str, object]]:
        messages: list[dict[str, object]] = (
            [{"role": "system", "content": request.instructions}] if request.instructions else []
        )
        if request.messages is not None:
            for message in request.messages:
                messages.append(self._message_payload(message))
            return messages
        messages.append(
            {
                "role": "user",
                "content": self._content_payload(request.input),
            }
        )
        return messages

    def _message_payload(self, message: Message) -> dict[str, object]:
        payload: dict[str, object] = {
            "role": message.role,
            "content": self._content_payload(message.content),
        }
        if message.tool_calls:
            payload["tool_calls"] = [call.model_dump() for call in message.tool_calls]
        if message.reasoning_content is not None:
            payload["reasoning"] = message.reasoning_content
        if message.tool_call_id is not None:
            payload["tool_call_id"] = message.tool_call_id
        return payload

    def _content_payload(
        self,
        content: str | list[TextContent | ImageContent | AudioContent] | None,
    ) -> str | list[dict[str, object]]:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        return [self._content_item_payload(item) for item in content]

    @staticmethod
    def _content_item_payload(
        item: TextContent | ImageContent | AudioContent,
    ) -> dict[str, object]:
        if hasattr(item, "model_dump"):
            return item.model_dump(mode="python")
        return item.dict()

    def _post_json(
        self,
        runtime: VllmServeModelRuntime,
        payload: dict[str, object],
    ) -> dict[str, object]:
        data = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        request = Request(
            f"{runtime.base_url}/chat/completions",
            data=data,
            headers=self._headers(runtime),
            method="POST",
        )
        try:
            with urlopen(request, timeout=runtime.timeout_s) as response:
                raw_payload = response.read()
        except HTTPError as exc:
            raise self._map_http_error(exc) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise BackendExecutionError(
                code="vllm_serve_timeout",
                status_code=504,
                message="vllm serve chat completion timed out",
            ) from exc
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise BackendExecutionError(
                    code="vllm_serve_timeout",
                    status_code=504,
                    message="vllm serve chat completion timed out",
                ) from exc
            raise BackendExecutionError(
                code="vllm_serve_connection_error",
                status_code=502,
                message="vllm serve chat completion connection failed",
            ) from exc

        try:
            parsed = json.loads(raw_payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BackendExecutionError(
                code="vllm_serve_response_parse_failure",
                status_code=502,
                message="vllm serve chat completion returned invalid JSON",
            ) from exc
        if not isinstance(parsed, dict):
            raise BackendExecutionError(
                code="vllm_serve_response_parse_failure",
                status_code=502,
                message="vllm serve chat completion returned a non-object JSON response",
            )
        return parsed

    def _open_stream(
        self,
        runtime: VllmServeModelRuntime,
        payload: dict[str, object],
        cancellation: CancellationToken,
    ) -> ContextManager[HTTPResponse]:
        return open_chat_stream(
            runtime.base_url, payload, cancellation,
            timeout_s=runtime.timeout_s,
            headers=self._headers(runtime, accept="text/event-stream"),
            map_http_error=self._map_http_error,
        )

    def _headers(
        self,
        runtime: VllmServeModelRuntime,
        *,
        accept: str = "application/json",
    ) -> dict[str, str]:
        headers = {
            "Accept": accept,
            "Content-Type": "application/json",
        }
        if runtime.api_key is not None:
            headers["Authorization"] = f"Bearer {runtime.api_key}"
        return headers

    def _map_http_error(self, exc: HTTPError) -> BackendExecutionError:
        status = int(exc.code)
        upstream_message = None
        if status == 400:
            try:
                upstream_message = self._upstream_error_message(exc.read(_MAX_UPSTREAM_ERROR_BYTES + 1))
            except (OSError, HTTPException):
                pass
        return self._map_http_status(status, upstream_message=upstream_message)

    @staticmethod
    def _map_http_status(
        status: int,
        *,
        upstream_message: str | None = None,
    ) -> BackendExecutionError:
        if status == 400 and upstream_message and upstream_message.startswith("This model's maximum context length is "):
            return BackendExecutionError(
                code="context_limit_exceeded",
                status_code=400,
                message=upstream_message,
            )
        if status in {401, 403}:
            return BackendExecutionError(
                code="vllm_serve_authentication_failure",
                status_code=502,
                message=upstream_message
                or f"vllm serve chat completion authentication failed with HTTP {status}",
            )
        if 400 <= status < 500:
            return BackendExecutionError(
                code="vllm_serve_invalid_request",
                status_code=502,
                message=upstream_message
                or f"vllm serve chat completion rejected the request with HTTP {status}",
            )
        if status >= 500:
            return BackendExecutionError(
                code="vllm_serve_error",
                status_code=502,
                message=upstream_message
                or f"vllm serve chat completion failed with HTTP {status}",
            )
        return BackendExecutionError(
            code="vllm_serve_http_error",
            status_code=502,
            message=upstream_message
            or f"vllm serve chat completion failed with HTTP {status}",
        )

    @staticmethod
    def _upstream_error_message(raw_payload: bytes) -> str | None:
        if len(raw_payload) > _MAX_UPSTREAM_ERROR_BYTES:
            return None
        try:
            payload = json.loads(raw_payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        error = payload.get("error")
        if not isinstance(error, dict):
            return None
        message = error.get("message")
        return message if isinstance(message, str) and message else None

    def _extract_text(
        self,
        payload: dict[str, object],
        *,
        allow_reasoning_only: bool = False,
    ) -> str:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise BackendExecutionError(
                code="vllm_serve_response_parse_failure",
                status_code=502,
                message="vllm serve chat completion response did not contain choices",
            )
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise BackendExecutionError(
                code="vllm_serve_response_parse_failure",
                status_code=502,
                message="vllm serve chat completion choice was not an object",
            )
        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise BackendExecutionError(
                code="vllm_serve_response_parse_failure",
                status_code=502,
                message="vllm serve chat completion choice did not contain a message",
            )
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if (
            allow_reasoning_only
            and content is None
            and isinstance(message.get("reasoning"), str)
            and first_choice.get("finish_reason") == "length"
        ):
            return ""
        raise BackendExecutionError(
            code="vllm_serve_response_parse_failure",
            status_code=502,
            message="vllm serve chat completion message content was not text",
        )

    def _extract_usage(self, payload: dict[str, object]) -> tuple[int | None, int | None, int | None]:
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return None, None, None
        prompt_tokens = self._coerce_int(usage.get("prompt_tokens"))
        output_tokens = self._coerce_int(usage.get("completion_tokens"))
        total_tokens = self._coerce_int(usage.get("total_tokens"))
        if output_tokens is None and prompt_tokens is not None and total_tokens is not None:
            output_tokens = max(0, total_tokens - prompt_tokens)
        details = usage.get("prompt_tokens_details")
        cached_tokens = self._coerce_int(details.get("cached_tokens")) if isinstance(details, dict) else None
        return prompt_tokens, output_tokens, cached_tokens

    def _log_unsupported_decoding(self, request: ResponseRequest) -> None:
        ignored: dict[str, object] = {}
        if request.decoding.repetition_penalty is not None and not request.decoding.use_recommended:
            ignored["repetition_penalty"] = request.decoding.repetition_penalty
        if not ignored:
            return
        LOGGER.info(
            "%s",
            json.dumps(
                {
                    "event": "llm_pool.vllm_serve_unsupported_decoding",
                    "ignored": ignored,
                    "model": request.model,
                },
                ensure_ascii=True,
                sort_keys=True,
            ),
        )

    def _resolve_decoding(self, request_decoding: DecodingParams) -> ResolvedDecoding:
        defaults = self.decoding_defaults
        return ResolvedDecoding(
            top_k=request_decoding.top_k if request_decoding.top_k is not None else defaults.top_k,
            top_p=request_decoding.top_p if request_decoding.top_p is not None else defaults.top_p,
            temperature=request_decoding.temperature if request_decoding.temperature is not None else defaults.temperature,
            repetition_penalty=request_decoding.repetition_penalty
            if request_decoding.repetition_penalty is not None
            else defaults.repetition_penalty,
            max_tokens=request_decoding.max_tokens if request_decoding.max_tokens is not None else defaults.max_tokens,
            stop=list(request_decoding.stop) if request_decoding.stop else list(defaults.stop),
        )

    @staticmethod
    def _model_ref(settings: ModelSettings) -> str:
        model_ref = (settings.vllm_model or settings.model_path or "").strip()
        if model_ref == "":
            raise ValueError("vllm_serve backend requires model_path or vllm_model to be set")
        return model_ref

    @staticmethod
    def _required_field(value: str | None, field_name: str) -> str:
        if value is None:
            raise ValueError(f"{field_name} is required for vllm_serve models")
        parsed = value.strip()
        if parsed == "":
            raise ValueError(f"{field_name} is required for vllm_serve models")
        return parsed

    @staticmethod
    def _pick_free_port(host: str) -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, 0))
            return int(sock.getsockname()[1])

    @staticmethod
    def _coerce_int(value: object) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        return None
