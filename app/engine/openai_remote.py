from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from http.client import HTTPResponse
import json
import os
import socket
import time
from typing import Callable, ContextManager
import uuid
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.parse import quote, urlsplit
from urllib.request import getproxies, proxy_bypass
from urllib.request import Request
from urllib.request import urlopen

from app.config import AppSettings
from app.config import ModelSettings
from app.schemas import DecodingParams
from app.schemas import EngineResult
from app.schemas import FileContent
from app.schemas import ResponseMetrics
from app.schemas import ResponseRequest

from .chat_stream import open_chat_stream, stream_chat_completion
from .common import BackendExecutionError
from .common import LOGGER
from .common import ResolvedDecoding
from .common import _chat_completion_finish_reason
from .common import _chat_completion_metadata
from .common import _chat_completion_reasoning_tokens
from .common import _check_remote_context_limit
from .common import _exception_message
from .common import _resolve_request_remote_thinking
from .scheduler import CancellationToken, EngineStreamEvent


_REMOTE_API_KIND = "chat_completions"
_REMOTE_HEALTH_CHECK = "config_only"
_REMOTE_THINKING_VALUES = {"enabled", "disabled"}
_REMOTE_FILE_MODES = {"chat_completions_inline", "files_extract"}


@dataclass(frozen=True)
class OpenAIRemoteModelRuntime:
    config: ModelSettings
    base_url: str
    api_key_env: str
    remote_model: str
    timeout_s: float


class OpenAIRemoteEngine:
    def __init__(self, settings: AppSettings) -> None:
        self.decoding_defaults = settings.engine.decoding
        self._models: dict[str, OpenAIRemoteModelRuntime] = {}
        self._load_errors: dict[str, str] = {}
        for model_name, model_settings in settings.engine.models.items():
            if not model_settings.enabled:
                continue
            try:
                self._models[model_name] = self._build_runtime(model_settings)
            except Exception as exc:
                self._load_errors[model_name] = _exception_message(exc)
                LOGGER.exception(
                    "Failed to activate remote model '%s' for upstream model '%s'; skipping model.",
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
            raise ValueError("no enabled remote models could be loaded")

    def _checked_payload(
        self,
        runtime: OpenAIRemoteModelRuntime,
        request: ResponseRequest,
        extracted: list[str] | None = None,
    ) -> dict[str, object]:
        decoding = self._resolve_decoding(request.decoding)
        payload = self._chat_completions_payload(
            runtime=runtime, request=request, decoding=decoding, extracted_file_contents=extracted,
        )
        _check_remote_context_limit(
            payload,
            limit_tokens=runtime.config.context_limit_tokens,
            max_output_tokens=decoding.max_tokens,
        )
        return payload

    def check_stream_context(self, runtime: OpenAIRemoteModelRuntime, request: ResponseRequest) -> None:
        # Keep local context rejections as HTTP 400. File extraction runs only
        # on an admitted worker, which checks the resulting text again.
        if runtime.config.context_limit_tokens is not None:
            self._checked_payload(runtime, request)

    def _prepare_chat(
        self, request: ResponseRequest, cancellation: CancellationToken | None = None,
    ) -> tuple[OpenAIRemoteModelRuntime, dict[str, object]]:
        runtime = self._models.get(request.model)
        if runtime is None:
            raise ValueError(f"unknown model: {request.model!r}")
        self._log_unsupported_decoding(request)
        extracted = self._extract_file_contents(runtime, request, cancellation)
        return runtime, self._checked_payload(runtime, request, extracted)

    def stream(
        self,
        request: ResponseRequest,
        emit: Callable[[EngineStreamEvent], bool],
        cancellation: CancellationToken,
    ) -> EngineResult:
        runtime, payload = self._prepare_chat(request, cancellation)
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
        return stream_chat_completion(
            request, emit, cancellation,
            stream=self._open_stream(runtime, payload, cancellation),
            backend="openai_remote",
            context_window=runtime.config.context_limit_tokens,
            extract_usage=self._extract_usage,
        )

    def _open_stream(
        self, runtime: OpenAIRemoteModelRuntime, payload: dict[str, object], cancellation: CancellationToken,
    ) -> ContextManager[HTTPResponse]:
        url = urlsplit(runtime.base_url)
        # http.client connects directly. Never bypass an outbound proxy that
        # urllib would use for this provider on the JSON path.
        if getproxies().get(url.scheme) and not proxy_bypass(url.netloc):
            raise BackendExecutionError(
                code="upstream_proxy_unsupported", status_code=502,
                message="Streaming through the configured provider proxy is unsupported",
            )
        return open_chat_stream(
            runtime.base_url, payload, cancellation,
            timeout_s=runtime.timeout_s,
            headers={
                "Accept": "text/event-stream",
                "Authorization": f"Bearer {self._api_key(runtime)}",
                "Content-Type": "application/json",
            },
            map_http_error=lambda error: self._map_http_status(error.code),
        )

    def complete(self, request: ResponseRequest) -> EngineResult:
        runtime, payload = self._prepare_chat(request)
        started = time.perf_counter()
        response_payload = self._post_json(runtime, payload)
        wall_s = max(0.0, time.perf_counter() - started)

        message = self._extract_message(response_payload)
        content = message.get("content")
        if not isinstance(content, str):
            raise BackendExecutionError(
                code="upstream_response_parse_failure", status_code=502,
                message="upstream chat completion message content was not text",
            )
        reasoning_content = message.get("reasoning_content")
        reasoning_text = reasoning_content if isinstance(reasoning_content, str) else None
        prompt_tokens, output_tokens, cached_prompt_tokens = self._extract_usage(
            response_payload
        )
        tokens_per_second = None
        if output_tokens is not None and wall_s > 0.0:
            tokens_per_second = output_tokens / wall_s
        return EngineResult(
            text=content.strip(),
            reasoning_text=reasoning_text,
            metadata={"upstream_response": _chat_completion_metadata(response_payload)},
            metrics=ResponseMetrics(
                engine_prompt_tokens=prompt_tokens,
                engine_cached_prompt_tokens=cached_prompt_tokens,
                engine_output_tokens=output_tokens,
                engine_reasoning_tokens=_chat_completion_reasoning_tokens(response_payload),
                engine_context_window=runtime.config.context_limit_tokens,
                engine_finish_reason=_chat_completion_finish_reason(response_payload),
                engine_tokens_per_second=tokens_per_second,
            ),
        )

    def _build_runtime(self, settings: ModelSettings) -> OpenAIRemoteModelRuntime:
        api_kind = self._required_remote_field(settings.remote_api_kind, "remote_api_kind").lower()
        if api_kind != _REMOTE_API_KIND:
            raise ValueError(f"remote_api_kind must be {_REMOTE_API_KIND!r}")

        health_check = settings.remote_health_check.strip().lower()
        if health_check != _REMOTE_HEALTH_CHECK:
            raise ValueError(f"remote_health_check must be {_REMOTE_HEALTH_CHECK!r} for V1")
        if settings.remote_max_retries != 0:
            raise ValueError("remote_max_retries must be 0 for V1")
        if settings.remote_timeout_s <= 0.0:
            raise ValueError("remote_timeout_s must be greater than 0")
        if settings.remote_thinking is not None and settings.remote_thinking not in _REMOTE_THINKING_VALUES:
            raise ValueError("remote_thinking must be 'enabled', 'disabled', or omitted")
        if (
            settings.remote_file_mode is not None
            and settings.remote_file_mode not in _REMOTE_FILE_MODES
        ):
            raise ValueError(
                "remote_file_mode must be 'chat_completions_inline', "
                "'files_extract', or omitted"
            )
        if (
            settings.remote_file_mode == "files_extract"
            and settings.remote_file_purpose is None
        ):
            raise ValueError(
                "remote_file_purpose is required when remote_file_mode is 'files_extract'"
            )

        base_url = self._required_remote_field(settings.remote_base_url, "remote_base_url").rstrip("/")
        api_key_env = self._required_remote_field(settings.remote_api_key_env, "remote_api_key_env")
        remote_model = self._required_remote_field(settings.remote_model, "remote_model")
        if os.environ.get(api_key_env, "").strip() == "":
            raise RuntimeError(f"missing API key environment variable: {api_key_env}")

        return OpenAIRemoteModelRuntime(
            config=settings,
            base_url=base_url,
            api_key_env=api_key_env,
            remote_model=remote_model,
            timeout_s=settings.remote_timeout_s,
        )

    def _chat_completions_payload(
        self,
        *,
        runtime: OpenAIRemoteModelRuntime,
        request: ResponseRequest,
        decoding: ResolvedDecoding,
        extracted_file_contents: list[str] | None = None,
    ) -> dict[str, object]:
        include_files = runtime.config.remote_file_mode != "files_extract"
        remote_thinking = _resolve_request_remote_thinking(request, runtime.config.remote_thinking)
        messages: list[dict[str, object]] = (
            [{"role": "system", "content": request.instructions}] if request.instructions else []
        )
        for file_content in extracted_file_contents or []:
            messages.append({"role": "system", "content": file_content})
        if request.messages is not None:
            for message in request.messages:
                item: dict[str, object] = {
                    "role": message.role,
                    "content": self._message_content(
                        message.content,
                        include_files=include_files,
                    ),
                }
                if message.tool_calls:
                    item["tool_calls"] = [call.model_dump() for call in message.tool_calls]
                if message.tool_call_id is not None:
                    item["tool_call_id"] = message.tool_call_id
                if runtime.config.remote_tool_calling and message.role == "assistant":
                    needs_reasoning = remote_thinking == "enabled" and (request.tools or message.tool_calls)
                    if message.reasoning_content is not None or needs_reasoning:
                        item["reasoning_content"] = message.reasoning_content or ""
                messages.append(item)
        else:
            messages.append(
                {
                    "role": "user",
                    "content": self._message_content(
                        request.input,
                        include_files=include_files,
                    ),
                }
            )
        payload: dict[str, object] = {
            "model": runtime.remote_model,
            "messages": messages,
            "max_tokens": decoding.max_tokens,
        }
        if self._include_temperature(
            remote_model=runtime.remote_model,
            remote_thinking=remote_thinking,
            temperature=decoding.temperature,
        ):
            payload["temperature"] = decoding.temperature
        if self._include_top_p(remote_model=runtime.remote_model, top_p=decoding.top_p):
            payload["top_p"] = decoding.top_p
        if decoding.stop:
            payload["stop"] = decoding.stop
        if request.tools:
            payload["tools"] = [tool.model_dump() for tool in request.tools]
        if remote_thinking is not None:
            payload["thinking"] = {"type": remote_thinking}
        if request.reasoning_effort is not None:
            payload["reasoning_effort"] = request.reasoning_effort
        if (
            runtime.config.remote_prompt_cache_key_enabled
            and request.prompt_cache_key is not None
        ):
            payload["prompt_cache_key"] = request.prompt_cache_key
        return payload

    @staticmethod
    def _include_temperature(
        *,
        remote_model: str,
        remote_thinking: str | None,
        temperature: float,
    ) -> bool:
        if not remote_model.strip().lower().startswith("kimi-"):
            return True
        if remote_thinking == "disabled":
            return temperature == 0.6
        return temperature == 1.0

    @staticmethod
    def _include_top_p(*, remote_model: str, top_p: float) -> bool:
        if not remote_model.strip().lower().startswith("kimi-"):
            return True
        return top_p == 0.95

    @staticmethod
    def _message_content(
        content,
        *,
        include_files: bool,
    ) -> str | list[dict[str, object]]:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        return [
            item.model_dump(mode="python")
            for item in content
            if include_files or not isinstance(item, FileContent)
        ]

    def _extract_file_contents(
        self,
        runtime: OpenAIRemoteModelRuntime,
        request: ResponseRequest,
        cancellation: CancellationToken | None = None,
    ) -> list[str]:
        file_items = self._request_file_items(request)
        if not file_items:
            return []
        if runtime.config.remote_file_mode != "files_extract":
            return []

        extracted: list[str] = []
        for item in file_items:
            if cancellation is not None and cancellation.cancelled:
                break
            filename = item.file.filename
            media_type, file_bytes = self._decode_file_data(
                filename=filename,
                file_data=item.file.file_data,
            )
            file_id = self._upload_file(
                runtime,
                filename=filename,
                media_type=media_type,
                file_bytes=file_bytes,
            )
            try:
                if cancellation is None or not cancellation.cancelled:
                    extracted.append(self._get_file_content(runtime, file_id))
            finally:
                self._delete_file_best_effort(runtime, file_id)
        return extracted

    @staticmethod
    def _request_file_items(request: ResponseRequest) -> list[FileContent]:
        file_items: list[FileContent] = []
        if isinstance(request.input, list):
            file_items.extend(
                item for item in request.input if isinstance(item, FileContent)
            )
        for message in request.messages or []:
            if isinstance(message.content, list):
                file_items.extend(
                    item
                    for item in message.content
                    if isinstance(item, FileContent)
                )
        return file_items

    @staticmethod
    def _decode_file_data(*, filename: str, file_data: str) -> tuple[str, bytes]:
        header, separator, encoded = file_data.partition(",")
        if (
            separator == ""
            or not header.startswith("data:")
            or ";base64" not in header.lower()
        ):
            raise BackendExecutionError(
                code="invalid_file_input",
                status_code=400,
                message=f"file {filename!r} must use a base64 data URL",
            )
        media_type = header[5:].split(";", 1)[0].strip() or "application/octet-stream"
        try:
            decoded = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise BackendExecutionError(
                code="invalid_file_input",
                status_code=400,
                message=f"file {filename!r} contains invalid base64 data",
            ) from exc
        return media_type, decoded

    def _upload_file(
        self,
        runtime: OpenAIRemoteModelRuntime,
        *,
        filename: str,
        media_type: str,
        file_bytes: bytes,
    ) -> str:
        purpose = runtime.config.remote_file_purpose
        if purpose is None:
            raise BackendExecutionError(
                code="remote_file_configuration_error",
                status_code=500,
                message="remote file extraction purpose is not configured",
            )
        boundary = f"----llm-pool-{uuid.uuid4().hex}"
        safe_filename = filename.replace("\r", "").replace("\n", "").replace('"', "_")
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="purpose"\r\n\r\n'
            f"{purpose}\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{safe_filename}"\r\n'
            f"Content-Type: {media_type}\r\n\r\n"
        ).encode("utf-8")
        body += file_bytes
        body += f"\r\n--{boundary}--\r\n".encode("ascii")
        request = Request(
            f"{runtime.base_url}/files",
            data=body,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {self._api_key(runtime)}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        raw_payload = self._request_bytes(
            runtime,
            request,
            operation="file upload",
        )
        try:
            payload = json.loads(raw_payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BackendExecutionError(
                code="upstream_response_parse_failure",
                status_code=502,
                message="upstream file upload returned invalid JSON",
            ) from exc
        file_id = payload.get("id") if isinstance(payload, dict) else None
        if not isinstance(file_id, str) or file_id.strip() == "":
            raise BackendExecutionError(
                code="upstream_response_parse_failure",
                status_code=502,
                message="upstream file upload response did not contain a file id",
            )
        return file_id.strip()

    def _get_file_content(
        self,
        runtime: OpenAIRemoteModelRuntime,
        file_id: str,
    ) -> str:
        request = Request(
            f"{runtime.base_url}/files/{quote(file_id, safe='')}/content",
            headers={
                "Accept": "text/plain",
                "Authorization": f"Bearer {self._api_key(runtime)}",
            },
            method="GET",
        )
        raw_payload = self._request_bytes(
            runtime,
            request,
            operation="file content extraction",
        )
        try:
            return raw_payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise BackendExecutionError(
                code="upstream_response_parse_failure",
                status_code=502,
                message="upstream file content was not valid UTF-8 text",
            ) from exc

    def _delete_file_best_effort(
        self,
        runtime: OpenAIRemoteModelRuntime,
        file_id: str,
    ) -> None:
        request = Request(
            f"{runtime.base_url}/files/{quote(file_id, safe='')}",
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {self._api_key(runtime)}",
            },
            method="DELETE",
        )
        try:
            self._request_bytes(
                runtime,
                request,
                operation="file cleanup",
            )
        except BackendExecutionError as exc:
            LOGGER.warning(
                "Failed to delete upstream file %s after extraction: %s",
                file_id,
                exc.message,
            )

    def _request_bytes(
        self,
        runtime: OpenAIRemoteModelRuntime,
        request: Request,
        *,
        operation: str,
    ) -> bytes:
        try:
            with urlopen(request, timeout=runtime.timeout_s) as response:
                return response.read()
        except HTTPError as exc:
            raise self._map_operation_http_error(exc, operation=operation) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise BackendExecutionError(
                code="upstream_timeout",
                status_code=504,
                message=f"upstream {operation} timed out",
            ) from exc
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise BackendExecutionError(
                    code="upstream_timeout",
                    status_code=504,
                    message=f"upstream {operation} timed out",
                ) from exc
            raise BackendExecutionError(
                code="upstream_connection_error",
                status_code=502,
                message=f"upstream {operation} connection failed",
            ) from exc

    def _map_operation_http_error(
        self,
        exc: HTTPError,
        *,
        operation: str,
    ) -> BackendExecutionError:
        status = int(exc.code)
        upstream_detail = self._http_error_detail(exc)
        detail_suffix = f": {upstream_detail}" if upstream_detail else ""
        if status in {401, 403}:
            return BackendExecutionError(
                code="upstream_authentication_failure",
                status_code=502,
                message=f"upstream {operation} authentication failed with HTTP {status}{detail_suffix}",
            )
        if status == 429:
            return BackendExecutionError(
                code="upstream_rate_limit",
                status_code=429,
                message=f"upstream {operation} was rate limited{detail_suffix}",
            )
        if 400 <= status < 500:
            return BackendExecutionError(
                code="upstream_invalid_request",
                status_code=502,
                message=f"upstream {operation} rejected the request with HTTP {status}{detail_suffix}",
            )
        return BackendExecutionError(
            code="upstream_server_error" if status >= 500 else "upstream_http_error",
            status_code=502,
            message=f"upstream {operation} failed with HTTP {status}{detail_suffix}",
        )

    @staticmethod
    def _api_key(runtime: OpenAIRemoteModelRuntime) -> str:
        api_key = os.environ.get(runtime.api_key_env, "").strip()
        if api_key == "":
            raise BackendExecutionError(
                code="missing_api_key_env",
                status_code=500,
                message=f"missing API key environment variable: {runtime.api_key_env}",
            )
        return api_key

    def _post_json(
        self,
        runtime: OpenAIRemoteModelRuntime,
        payload: dict[str, object],
    ) -> dict[str, object]:
        data = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        request = Request(
            f"{runtime.base_url}/chat/completions",
            data=data,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {self._api_key(runtime)}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=runtime.timeout_s) as response:
                raw_payload = response.read()
        except HTTPError as exc:
            raise self._map_http_error(exc) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise BackendExecutionError(
                code="upstream_timeout",
                status_code=504,
                message="upstream chat completion timed out",
            ) from exc
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise BackendExecutionError(
                    code="upstream_timeout",
                    status_code=504,
                    message="upstream chat completion timed out",
                ) from exc
            raise BackendExecutionError(
                code="upstream_connection_error",
                status_code=502,
                message="upstream chat completion connection failed",
            ) from exc

        try:
            parsed = json.loads(raw_payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BackendExecutionError(
                code="upstream_response_parse_failure",
                status_code=502,
                message="upstream chat completion returned invalid JSON",
            ) from exc
        if not isinstance(parsed, dict):
            raise BackendExecutionError(
                code="upstream_response_parse_failure",
                status_code=502,
                message="upstream chat completion returned a non-object JSON response",
            )
        return parsed

    def _map_http_error(self, exc: HTTPError) -> BackendExecutionError:
        return self._map_http_status(int(exc.code), self._http_error_detail(exc))

    @staticmethod
    def _map_http_status(status: int, upstream_detail: str | None = None) -> BackendExecutionError:
        detail_suffix = f": {upstream_detail}" if upstream_detail else ""
        if status in {401, 403}:
            return BackendExecutionError(
                code="upstream_authentication_failure",
                status_code=502,
                message=f"upstream chat completion authentication failed with HTTP {status}{detail_suffix}",
            )
        if status == 429:
            return BackendExecutionError(
                code="upstream_rate_limit",
                status_code=429,
                message=f"upstream chat completion was rate limited{detail_suffix}",
            )
        if 400 <= status < 500:
            return BackendExecutionError(
                code="upstream_invalid_request",
                status_code=502,
                message=f"upstream chat completion rejected the request with HTTP {status}{detail_suffix}",
            )
        if status >= 500:
            return BackendExecutionError(
                code="upstream_server_error",
                status_code=502,
                message=f"upstream chat completion failed with HTTP {status}{detail_suffix}",
            )
        return BackendExecutionError(
            code="upstream_http_error",
            status_code=502,
            message=f"upstream chat completion failed with HTTP {status}{detail_suffix}",
        )

    @staticmethod
    def _http_error_detail(exc: HTTPError) -> str | None:
        try:
            raw_body = exc.read()
        except Exception:
            return None
        try:
            body = raw_body.decode("utf-8")
        except UnicodeDecodeError:
            return None
        body = body.strip()
        if not body:
            return None
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            return body[:500]
        detail = OpenAIRemoteEngine._http_error_json_detail(parsed)
        if detail is None:
            detail = json.dumps(parsed, ensure_ascii=True)
        detail = detail.strip()
        return detail[:500] if detail else None

    @staticmethod
    def _http_error_json_detail(value: object) -> str | None:
        if isinstance(value, str):
            return value
        if not isinstance(value, dict):
            return None
        error = value.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str):
                return message
        for key in ("message", "detail", "error"):
            message = value.get(key)
            if isinstance(message, str):
                return message
        return None

    def _extract_message(self, payload: dict[str, object]) -> dict[str, object]:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise BackendExecutionError(
                code="upstream_response_parse_failure",
                status_code=502,
                message="upstream chat completion response did not contain choices",
            )
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise BackendExecutionError(
                code="upstream_response_parse_failure",
                status_code=502,
                message="upstream chat completion choice was not an object",
            )
        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise BackendExecutionError(
                code="upstream_response_parse_failure",
                status_code=502,
                message="upstream chat completion choice did not contain a message",
            )
        return message

    def _extract_usage(
        self,
        payload: dict[str, object],
    ) -> tuple[int | None, int | None, int | None]:
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return None, None, None
        prompt_tokens = self._coerce_int(usage.get("prompt_tokens"))
        output_tokens = self._coerce_int(usage.get("completion_tokens"))
        cached_prompt_tokens = self._coerce_int(usage.get("cached_tokens"))
        if cached_prompt_tokens is None:
            cached_prompt_tokens = self._coerce_int(usage.get("prompt_cache_hit_tokens"))
        details = usage.get("prompt_tokens_details")
        if cached_prompt_tokens is None and isinstance(details, dict):
            cached_prompt_tokens = self._coerce_int(details.get("cached_tokens"))
        total_tokens = self._coerce_int(usage.get("total_tokens"))
        if output_tokens is None and prompt_tokens is not None and total_tokens is not None:
            output_tokens = max(0, total_tokens - prompt_tokens)
        return prompt_tokens, output_tokens, cached_prompt_tokens

    def _log_unsupported_decoding(self, request: ResponseRequest) -> None:
        ignored: dict[str, object] = {}
        if request.decoding.beam_size is not None:
            ignored["beam_size"] = request.decoding.beam_size
        if request.decoding.top_k is not None:
            ignored["top_k"] = request.decoding.top_k
        if request.decoding.repetition_penalty is not None:
            ignored["repetition_penalty"] = request.decoding.repetition_penalty
        if not ignored:
            return
        LOGGER.info(
            "%s",
            json.dumps(
                {
                    "event": "llm_pool.remote_unsupported_decoding",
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
            beam_size=request_decoding.beam_size if request_decoding.beam_size is not None else defaults.beam_size,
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
    def _required_remote_field(value: str | None, field_name: str) -> str:
        if value is None:
            raise ValueError(f"{field_name} is required for openai_remote models")
        parsed = value.strip()
        if parsed == "":
            raise ValueError(f"{field_name} is required for openai_remote models")
        return parsed

    @staticmethod
    def _coerce_int(value: object) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        return None
