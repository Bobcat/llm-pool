from __future__ import annotations

from dataclasses import dataclass
import json
import os
import socket
import time
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.request import Request
from urllib.request import urlopen

from app.config import AppSettings
from app.config import ModelSettings
from app.schemas import DecodingParams
from app.schemas import EngineResult
from app.schemas import ResponseMetrics
from app.schemas import ResponseRequest
from app.schemas import TextContent

from .common import BackendExecutionError
from .common import LOGGER
from .common import ResolvedDecoding
from .common import _check_remote_context_limit
from .common import _exception_message
from .common import _resolve_request_remote_thinking


_ANTHROPIC_VERSION = "2026-10-21"
_REMOTE_API_KIND = "messages"
_REMOTE_HEALTH_CHECK = "config_only"
_SONNET_5_5_MODEL = "claude-sonnet-5-5"
_MESSAGE_METADATA_FIELDS = {
    "id",
    "model",
    "role",
    "stop_reason",
    "stop_details",
    "stop_sequence",
    "type",
    "usage",
}
_SAFE_RESPONSE_HEADERS = {
    "request-id",
    "anthropic-ratelimit-requests-limit",
    "anthropic-ratelimit-requests-remaining",
    "anthropic-ratelimit-requests-reset",
    "anthropic-ratelimit-tokens-limit",
    "anthropic-ratelimit-tokens-remaining",
    "anthropic-ratelimit-tokens-reset",
}


@dataclass(frozen=True)
class AnthropicRemoteModelRuntime:
    config: ModelSettings
    base_url: str
    api_key_env: str
    remote_model: str
    timeout_s: float


class AnthropicRemoteEngine:
    def __init__(self, settings: AppSettings) -> None:
        self.decoding_defaults = settings.engine.decoding
        self._models: dict[str, AnthropicRemoteModelRuntime] = {}
        self._load_errors: dict[str, str] = {}
        for model_name, model_settings in settings.engine.models.items():
            if not model_settings.enabled:
                continue
            try:
                self._models[model_name] = self._build_runtime(model_settings)
            except Exception as exc:
                self._load_errors[model_name] = _exception_message(exc)
                LOGGER.exception(
                    "Failed to activate Anthropic model '%s' for upstream model '%s'; "
                    "skipping model.",
                    model_name,
                    model_settings.remote_model,
                )
        if not self._models:
            if self._load_errors:
                details = "; ".join(
                    f"{model_name}: {message}"
                    for model_name, message in sorted(self._load_errors.items())
                )
                raise ValueError(details)
            raise ValueError("no enabled Anthropic models could be loaded")

    def complete(self, request: ResponseRequest) -> EngineResult:
        runtime = self._models.get(request.model)
        if runtime is None:
            raise ValueError(f"unknown model: {request.model!r}")

        decoding = self._resolve_decoding(request.decoding)
        self._log_unsupported_decoding(request)
        payload = self._messages_payload(
            runtime=runtime,
            request=request,
            decoding=decoding,
        )
        _check_remote_context_limit(
            payload,
            limit_tokens=runtime.config.context_limit_tokens,
            max_output_tokens=decoding.max_tokens,
        )

        started = time.perf_counter()
        response_payload, response_headers = self._post_json(runtime, payload)
        wall_s = max(0.0, time.perf_counter() - started)

        text, reasoning_text = self._extract_content(response_payload)
        prompt_tokens, output_tokens, cached_prompt_tokens = self._extract_usage(
            response_payload
        )
        tokens_per_second = None
        if output_tokens is not None and wall_s > 0.0:
            tokens_per_second = output_tokens / wall_s
        return EngineResult(
            text=text,
            reasoning_text=reasoning_text,
            metadata={
                "upstream_response": self._message_metadata(
                    response_payload,
                    response_headers,
                )
            },
            metrics=ResponseMetrics(
                engine_prompt_tokens=prompt_tokens,
                engine_cached_prompt_tokens=cached_prompt_tokens,
                engine_output_tokens=output_tokens,
                engine_context_window=runtime.config.context_limit_tokens,
                engine_finish_reason=self._finish_reason(response_payload),
                engine_tokens_per_second=tokens_per_second,
            ),
        )

    def _build_runtime(self, settings: ModelSettings) -> AnthropicRemoteModelRuntime:
        api_kind = self._required_remote_field(
            settings.remote_api_kind,
            "remote_api_kind",
        ).lower()
        if api_kind != _REMOTE_API_KIND:
            raise ValueError(f"remote_api_kind must be {_REMOTE_API_KIND!r}")

        health_check = settings.remote_health_check.strip().lower()
        if health_check != _REMOTE_HEALTH_CHECK:
            raise ValueError(f"remote_health_check must be {_REMOTE_HEALTH_CHECK!r} for V1")
        if settings.remote_max_retries != 0:
            raise ValueError("remote_max_retries must be 0 for V1")
        if settings.remote_timeout_s <= 0.0:
            raise ValueError("remote_timeout_s must be greater than 0")
        if settings.remote_thinking != "disabled":
            raise ValueError("remote_thinking must be 'disabled' for anthropic_remote V1")
        if settings.reasoning_efforts:
            raise ValueError("reasoning_efforts are not supported for anthropic_remote V1")
        if settings.modalities != ("text",):
            raise ValueError("modalities must be ['text'] for anthropic_remote V1")
        if settings.remote_prompt_cache_key_enabled:
            raise ValueError("remote prompt caching is not supported for anthropic_remote V1")
        if settings.remote_file_mode is not None or settings.remote_file_purpose is not None:
            raise ValueError("remote file input is not supported for anthropic_remote V1")

        base_url = self._required_remote_field(
            settings.remote_base_url,
            "remote_base_url",
        ).rstrip("/")
        api_key_env = self._required_remote_field(
            settings.remote_api_key_env,
            "remote_api_key_env",
        )
        remote_model = self._required_remote_field(settings.remote_model, "remote_model")
        if remote_model != _SONNET_5_5_MODEL:
            raise ValueError(f"anthropic_remote V1 requires remote_model={_SONNET_5_5_MODEL!r}")
        if os.environ.get(api_key_env, "").strip() == "":
            raise RuntimeError(f"missing API key environment variable: {api_key_env}")

        return AnthropicRemoteModelRuntime(
            config=settings,
            base_url=base_url,
            api_key_env=api_key_env,
            remote_model=remote_model,
            timeout_s=settings.remote_timeout_s,
        )

    def _messages_payload(
        self,
        *,
        runtime: AnthropicRemoteModelRuntime,
        request: ResponseRequest,
        decoding: ResolvedDecoding,
    ) -> dict[str, object]:
        messages: list[dict[str, object]] = []
        if request.messages is not None:
            messages.extend(
                {
                    "role": message.role,
                    "content": self._message_content(message.content),
                }
                for message in request.messages
            )
        else:
            messages.append(
                {
                    "role": "user",
                    "content": self._message_content(request.input),
                }
            )

        payload: dict[str, object] = {
            "model": runtime.remote_model,
            "messages": messages,
            "max_tokens": decoding.max_tokens,
        }
        if request.instructions:
            payload["system"] = request.instructions
        if decoding.stop:
            payload["stop_sequences"] = decoding.stop

        remote_thinking = _resolve_request_remote_thinking(
            request,
            runtime.config.remote_thinking,
        )
        if remote_thinking == "enabled":
            raise BackendExecutionError(
                code="thinking_unsupported",
                status_code=400,
                message="anthropic_remote V1 does not support thinking='enabled'",
            )
        payload["thinking"] = {"type": "between_tools"}
        return payload

    @staticmethod
    def _message_content(content) -> str | list[dict[str, str]]:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        blocks: list[dict[str, str]] = []
        for item in content:
            if not isinstance(item, TextContent):
                raise BackendExecutionError(
                    code="modality_unsupported",
                    status_code=400,
                    message=f"anthropic_remote V1 does not support {item.type} content",
                )
            blocks.append({"type": "text", "text": item.text})
        return blocks

    def _post_json(
        self,
        runtime: AnthropicRemoteModelRuntime,
        payload: dict[str, object],
    ) -> tuple[dict[str, object], dict[str, str]]:
        data = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        request = Request(
            f"{runtime.base_url}/messages",
            data=data,
            headers={
                "Accept": "application/json",
                "Anthropic-Version": _ANTHROPIC_VERSION,
                "Authorization": f"Bearer {self._api_key(runtime)}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=runtime.timeout_s) as response:
                raw_payload = response.read()
                response_headers = self._safe_response_headers(
                    getattr(response, "headers", None)
                )
        except HTTPError as exc:
            raise self._map_http_error(exc) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise BackendExecutionError(
                code="upstream_timeout",
                status_code=504,
                message="upstream Anthropic message timed out",
            ) from exc
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise BackendExecutionError(
                    code="upstream_timeout",
                    status_code=504,
                    message="upstream Anthropic message timed out",
                ) from exc
            raise BackendExecutionError(
                code="upstream_connection_error",
                status_code=502,
                message="upstream Anthropic message connection failed",
            ) from exc

        try:
            parsed = json.loads(raw_payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BackendExecutionError(
                code="upstream_response_parse_failure",
                status_code=502,
                message="upstream Anthropic message returned invalid JSON",
            ) from exc
        if not isinstance(parsed, dict):
            raise BackendExecutionError(
                code="upstream_response_parse_failure",
                status_code=502,
                message="upstream Anthropic message returned a non-object JSON response",
            )
        return parsed, response_headers

    def _map_http_error(self, exc: HTTPError) -> BackendExecutionError:
        status = int(exc.code)
        upstream_detail = self._http_error_detail(exc)
        detail_suffix = f": {upstream_detail}" if upstream_detail else ""
        retry_after = self._header_value(getattr(exc, "headers", None), "retry-after")
        retry_suffix = f"; retry after {retry_after}s" if retry_after else ""
        if status in {401, 403}:
            return BackendExecutionError(
                code="upstream_authentication_failure",
                status_code=502,
                message=(
                    f"upstream Anthropic authentication failed with HTTP {status}"
                    f"{detail_suffix}"
                ),
            )
        if status == 402:
            return BackendExecutionError(
                code="upstream_billing_failure",
                status_code=502,
                message=f"upstream Anthropic billing rejected the request{detail_suffix}",
            )
        if status == 429:
            return BackendExecutionError(
                code="upstream_rate_limit",
                status_code=429,
                message=(
                    f"upstream Anthropic request was rate limited{detail_suffix}"
                    f"{retry_suffix}"
                ),
            )
        if status == 504:
            return BackendExecutionError(
                code="upstream_timeout",
                status_code=504,
                message=f"upstream Anthropic message timed out{detail_suffix}",
            )
        if 400 <= status < 500:
            return BackendExecutionError(
                code="upstream_invalid_request",
                status_code=502,
                message=(
                    f"upstream Anthropic rejected the request with HTTP {status}"
                    f"{detail_suffix}"
                ),
            )
        return BackendExecutionError(
            code="upstream_server_error" if status >= 500 else "upstream_http_error",
            status_code=502,
            message=f"upstream Anthropic request failed with HTTP {status}{detail_suffix}",
        )

    @staticmethod
    def _http_error_detail(exc: HTTPError) -> str | None:
        try:
            raw_body = exc.read()
        except Exception:
            return None
        try:
            body = raw_body.decode("utf-8").strip()
        except UnicodeDecodeError:
            return None
        if not body:
            return None
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            return body[:500]
        if isinstance(parsed, dict):
            error = parsed.get("error")
            if isinstance(error, dict):
                message = error.get("message")
                if isinstance(message, str) and message.strip():
                    return message.strip()[:500]
        return json.dumps(parsed, ensure_ascii=True)[:500]

    @staticmethod
    def _header_value(headers: object, name: str) -> str | None:
        getter = getattr(headers, "get", None)
        if not callable(getter):
            return None
        value = getter(name)
        if value is None:
            return None
        parsed = str(value).strip()
        return parsed or None

    @staticmethod
    def _safe_response_headers(headers: object) -> dict[str, str]:
        items = getattr(headers, "items", None)
        if not callable(items):
            return {}
        safe: dict[str, str] = {}
        for raw_name, raw_value in items():
            name = str(raw_name).strip().lower()
            if name in _SAFE_RESPONSE_HEADERS:
                safe[name] = str(raw_value).strip()
        return safe

    @staticmethod
    def _message_metadata(
        payload: dict[str, object],
        response_headers: dict[str, str],
    ) -> dict[str, object]:
        metadata = {
            key: value
            for key, value in payload.items()
            if key in _MESSAGE_METADATA_FIELDS
        }
        if response_headers:
            metadata["response_headers"] = response_headers
        return metadata

    @staticmethod
    def _extract_content(payload: dict[str, object]) -> tuple[str, str | None]:
        content = payload.get("content")
        if not isinstance(content, list):
            raise BackendExecutionError(
                code="upstream_response_parse_failure",
                status_code=502,
                message="upstream Anthropic response did not contain content blocks",
            )
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                raise BackendExecutionError(
                    code="upstream_response_parse_failure",
                    status_code=502,
                    message="upstream Anthropic content block was not an object",
                )
            block_type = block.get("type")
            if block_type == "text":
                text = block.get("text")
                if not isinstance(text, str):
                    raise BackendExecutionError(
                        code="upstream_response_parse_failure",
                        status_code=502,
                        message="upstream Anthropic text block did not contain text",
                    )
                text_parts.append(text)
            elif block_type == "thinking":
                thinking = block.get("thinking")
                if isinstance(thinking, str) and thinking:
                    reasoning_parts.append(thinking)
        text = "".join(text_parts).strip()
        reasoning_text = "\n".join(reasoning_parts).strip() or None
        return text, reasoning_text

    @staticmethod
    def _extract_usage(
        payload: dict[str, object],
    ) -> tuple[int | None, int | None, int | None]:
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return None, None, None
        input_tokens = AnthropicRemoteEngine._coerce_int(usage.get("input_tokens"))
        cache_creation_tokens = AnthropicRemoteEngine._coerce_int(
            usage.get("cache_creation_input_tokens")
        )
        cache_read_tokens = AnthropicRemoteEngine._coerce_int(
            usage.get("cache_read_input_tokens")
        )
        prompt_parts = [
            value
            for value in (input_tokens, cache_creation_tokens, cache_read_tokens)
            if value is not None
        ]
        prompt_tokens = sum(prompt_parts) if prompt_parts else None
        output_tokens = AnthropicRemoteEngine._coerce_int(usage.get("output_tokens"))
        return prompt_tokens, output_tokens, cache_read_tokens

    @staticmethod
    def _finish_reason(payload: dict[str, object]) -> str | None:
        stop_reason = payload.get("stop_reason")
        if not isinstance(stop_reason, str):
            return None
        if stop_reason in {"end_turn", "stop_sequence"}:
            return "stop"
        if stop_reason in {"max_tokens", "model_context_window_exceeded"}:
            return "length"
        return stop_reason

    @staticmethod
    def _api_key(runtime: AnthropicRemoteModelRuntime) -> str:
        api_key = os.environ.get(runtime.api_key_env, "").strip()
        if api_key == "":
            raise BackendExecutionError(
                code="missing_api_key_env",
                status_code=500,
                message=f"missing API key environment variable: {runtime.api_key_env}",
            )
        return api_key

    def _log_unsupported_decoding(self, request: ResponseRequest) -> None:
        ignored: dict[str, object] = {}
        if request.decoding.top_k is not None:
            ignored["top_k"] = request.decoding.top_k
        if request.decoding.top_p is not None:
            ignored["top_p"] = request.decoding.top_p
        if request.decoding.temperature is not None:
            ignored["temperature"] = request.decoding.temperature
        if request.decoding.beam_size is not None:
            ignored["beam_size"] = request.decoding.beam_size
        if request.decoding.repetition_penalty is not None:
            ignored["repetition_penalty"] = request.decoding.repetition_penalty
        if not ignored:
            return
        LOGGER.info(
            "%s",
            json.dumps(
                {
                    "event": "llm_pool.anthropic_unsupported_decoding",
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
            beam_size=(
                request_decoding.beam_size
                if request_decoding.beam_size is not None
                else defaults.beam_size
            ),
            top_k=(
                request_decoding.top_k
                if request_decoding.top_k is not None
                else defaults.top_k
            ),
            top_p=(
                request_decoding.top_p
                if request_decoding.top_p is not None
                else defaults.top_p
            ),
            temperature=(
                request_decoding.temperature
                if request_decoding.temperature is not None
                else defaults.temperature
            ),
            repetition_penalty=(
                request_decoding.repetition_penalty
                if request_decoding.repetition_penalty is not None
                else defaults.repetition_penalty
            ),
            max_tokens=(
                request_decoding.max_tokens
                if request_decoding.max_tokens is not None
                else defaults.max_tokens
            ),
            stop=(
                list(request_decoding.stop)
                if request_decoding.stop
                else list(defaults.stop)
            ),
        )

    @staticmethod
    def _required_remote_field(value: str | None, field_name: str) -> str:
        if value is None:
            raise ValueError(f"{field_name} is required for anthropic_remote models")
        parsed = value.strip()
        if parsed == "":
            raise ValueError(f"{field_name} is required for anthropic_remote models")
        return parsed

    @staticmethod
    def _coerce_int(value: object) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        return None
