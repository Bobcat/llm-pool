"""Live Chat Completions transport and SSE assembly for vLLM and remote providers."""

from __future__ import annotations

from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException, HTTPResponse, HTTPSConnection
import json
import socket
import time
from typing import Callable, ContextManager, Iterator, Literal
from urllib.error import HTTPError
from urllib.parse import urlsplit

from app.schemas import EngineResult, ResponseMetrics, ResponseRequest, ToolCall

from .common import BackendExecutionError, LOGGER
from .common import _chat_completion_metadata, _chat_completion_reasoning_tokens
from .common import _request_explicitly_enables_thinking
from .scheduler import CancellationToken, EngineStreamEvent


def _abort_stream_socket(upstream_socket: socket.socket | None) -> None:
    if upstream_socket is None:
        LOGGER.warning("Cannot abort stream: connection has no active socket.")
        return
    try:
        upstream_socket.shutdown(socket.SHUT_RDWR)
    except OSError:
        LOGGER.warning("Failed to shut down the stream socket.", exc_info=True)


@contextmanager
def open_chat_stream(
    base_url: str,
    payload: dict[str, object],
    cancellation: CancellationToken,
    *,
    timeout_s: float,
    headers: dict[str, str],
    map_http_error: Callable[[HTTPError], BackendExecutionError],
) -> Iterator[HTTPResponse]:
    url = urlsplit(base_url)
    if (
        url.scheme not in {"https", "http"} or not url.hostname
        or url.username is not None or url.query or url.fragment
    ):
        raise BackendExecutionError(
            code="invalid_backend_url", status_code=500, message="Invalid Chat Completions base URL",
        )
    transport = HTTPSConnection if url.scheme == "https" else HTTPConnection
    connection = transport(url.hostname, url.port, timeout=timeout_s)
    body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
    try:
        connection.connect()
        # Do not let http.client reconnect after cancellation during send.
        connection.auto_open = 0
        upstream_socket = connection.sock

        def abort() -> None:
            _abort_stream_socket(upstream_socket)

        cancellation.set_callback(abort)
        try:
            if cancellation.cancelled:
                raise OSError("stream cancelled")
            path = f"{url.path.rstrip('/')}/chat/completions"
            connection.request("POST", path, body=body, headers=headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    with HTTPError(path, response.status, response.reason, response.headers, response) as error:
                        raise map_http_error(error)
                yield response
        finally:
            cancellation.clear_callback(abort)
    finally:
        connection.close()


def _iter_sse_data(response: HTTPResponse) -> Iterator[str]:
    data_lines: list[str] = []
    for raw_line in response:
        line = raw_line.decode("utf-8").rstrip("\r\n")
        if line == "":
            if data_lines:
                yield "\n".join(data_lines)
                data_lines.clear()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        yield "\n".join(data_lines)


def _append_tool_fragments(calls: dict[int, dict], fragments: object) -> None:
    if not isinstance(fragments, list):
        raise ValueError("tool fragments must be a list")
    for fragment in fragments:
        if not isinstance(fragment, dict):
            raise ValueError("invalid tool fragment")
        index = fragment.get("index")
        if type(index) is not int or index < 0:
            raise ValueError("invalid tool index")
        call = calls.setdefault(index, {"function": {}})
        for key in ("id", "type"):
            value = fragment.get(key)
            if value is not None:
                if not isinstance(value, str) or (key in call and call[key] != value):
                    raise ValueError("conflicting tool identifiers")
                call[key] = value
        function = fragment.get("function")
        if function is not None:
            if not isinstance(function, dict):
                raise ValueError("invalid tool function")
            for key in ("name", "arguments"):
                piece = function.get(key)
                if piece is not None:
                    if not isinstance(piece, str):
                        raise ValueError("invalid tool fragment")
                    call["function"][key] = call["function"].get(key, "") + piece


def _prompt_text(value: object) -> str | None:
    limit = 2 * 1024 * 1024
    if isinstance(value, str) and 0 < len(value) <= limit:
        try:
            if len(value.encode("utf-8")) <= limit:
                return value
        except UnicodeEncodeError:
            pass
    return None


def stream_chat_completion(
    request: ResponseRequest,
    emit: Callable[[EngineStreamEvent], bool],
    cancellation: CancellationToken,
    *,
    stream: ContextManager[HTTPResponse],
    backend: Literal["vllm_serve", "openai_remote"],
    context_window: int | None,
    extract_usage: Callable[[dict], tuple[int | None, int | None, int | None]],
    capture_prompt: bool = False,
    buffered_tool: Callable[[list[int]], str | None] | None = None,
) -> EngineResult:
    remote = backend == "openai_remote"
    prefix = "upstream" if remote else "vllm_serve"
    reasoning_field = "reasoning_content" if remote else "reasoning"
    started = time.perf_counter()
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_fragments: dict[int, dict] = {}
    token_ids: list[int] = []
    metadata: dict[str, object] = {}
    prompt_text = None
    prompt_tokens = output_tokens = cached_tokens = reasoning_tokens = None
    finish_reason = None
    saw_done = False
    pending_whitespace = ""

    def parse_error(detail: str) -> BackendExecutionError:
        return BackendExecutionError(
            code=f"{prefix}_response_parse_failure", status_code=502,
            message=f"Streaming chat completion {detail}",
        )

    try:
        if cancellation.cancelled:
            raise OSError("stream cancelled")
        with stream as response:
            for index, data in enumerate(_iter_sse_data(response)):
                if cancellation.cancelled:
                    break
                if data == "[DONE]":
                    saw_done = True
                    break
                chunk = json.loads(data)
                if not isinstance(chunk, dict):
                    raise parse_error("returned a non-object chunk")
                if chunk.get("error") is not None:
                    error = chunk["error"]
                    message = error.get("message") if isinstance(error, dict) and not remote else None
                    raise BackendExecutionError(
                        code="upstream_server_error" if remote else "vllm_serve_error",
                        status_code=502,
                        message=message if isinstance(message, str) and message else "Streaming chat completion failed",
                    )

                if index == 0 and capture_prompt and not remote:
                    prompt_text = _prompt_text(chunk.get("prompt_text"))
                    if prompt_text and request.has_tool_image and "data:image/png;base64," in prompt_text:
                        prompt_text = None
                fields = _chat_completion_metadata(chunk)
                if not fields.get("choices"):
                    fields.pop("choices", None)
                if fields.get("usage") is None:
                    fields.pop("usage", None)
                metadata.update(fields)
                if isinstance(chunk.get("usage"), dict):
                    prompt, output, cached = extract_usage(chunk)
                    if prompt is not None:
                        prompt_tokens = prompt
                    if output is not None:
                        output_tokens = output
                    if cached is not None:
                        cached_tokens = cached
                    reasoning_count = _chat_completion_reasoning_tokens(chunk)
                    if reasoning_count is not None:
                        reasoning_tokens = reasoning_count

                choices = chunk.get("choices")
                if choices == [] and isinstance(chunk.get("usage"), dict):
                    continue
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    raise parse_error("returned invalid choices")
                choice = choices[0]
                if finish_reason is not None:
                    raise parse_error("returned another choice after the finish reason")
                if buffered_tool and isinstance(choice.get("token_ids"), list):
                    token_ids.extend(choice["token_ids"])
                reason = choice.get("finish_reason")
                if reason is not None:
                    if not isinstance(reason, str) or not reason:
                        raise parse_error("returned an invalid finish reason")
                    finish_reason = reason
                delta = choice.get("delta")
                if delta is None and finish_reason:
                    continue
                if not isinstance(delta, dict):
                    raise parse_error("returned an invalid delta")
                if request.tools and delta.get("tool_calls") is not None:
                    _append_tool_fragments(tool_fragments, delta["tool_calls"])
                reasoning = delta.get(reasoning_field)
                if reasoning is not None and not isinstance(reasoning, str):
                    raise parse_error("returned invalid reasoning")
                if reasoning:
                    reasoning_parts.append(reasoning)
                    if not emit(EngineStreamEvent("reasoning_text.delta", reasoning)):
                        cancellation.cancel()
                        break
                content = delta.get("content")
                if content is not None and not isinstance(content, str):
                    raise parse_error("returned invalid text")
                if content:
                    # Hold trailing whitespace until more text arrives so deltas
                    # concatenate to the same stripped text as a JSON response.
                    output = pending_whitespace + content if text_parts else content.lstrip()
                    visible = output.rstrip()
                    pending_whitespace = output[len(visible):]
                    if visible:
                        text_parts.append(visible)
                        if not emit(EngineStreamEvent("output_text.delta", visible)):
                            cancellation.cancel()
                            break
    except Exception as exc:
        if not cancellation.cancelled:
            if isinstance(exc, TimeoutError):
                raise BackendExecutionError(
                    code=f"{prefix}_timeout", status_code=504, message="Streaming chat completion timed out",
                ) from exc
            if isinstance(exc, (HTTPException, OSError)):
                raise BackendExecutionError(
                    code=f"{prefix}_connection_error", status_code=502,
                    message="Streaming chat completion connection failed",
                ) from exc
            if isinstance(exc, (ValueError, RecursionError)):
                raise parse_error("returned invalid data") from exc
            raise

    tool_calls = ()
    discarded_tool = None
    if cancellation.cancelled:
        finish_reason = "cancelled"
    elif not saw_done or finish_reason is None:
        raise parse_error("ended before its final event")
    elif finish_reason == "tool_calls":
        try:
            tool_calls = tuple(ToolCall.model_validate(tool_fragments[i]) for i in sorted(tool_fragments))
            if not tool_calls or len({call.id for call in tool_calls}) != len(tool_calls):
                raise ValueError("tool calls require unique ids")
        except ValueError as exc:
            raise parse_error("returned incomplete tool calls") from exc
    elif finish_reason == "length" and request.tools and request.tool_choice != "none":
        # Discard the whole batch, including any calls that looked complete.
        # A buffered final call may follow earlier calls that did stream.
        name = buffered_tool(token_ids) if buffered_tool and token_ids else None
        if name is None and tool_fragments:
            name = tool_fragments[max(tool_fragments)]["function"].get("name")
        if name in {tool.function.name for tool in request.tools}:
            discarded_tool = name
        elif name or tool_fragments:
            discarded_tool = "unknown"
    elif tool_fragments and finish_reason != "length":
        raise parse_error("returned tool calls without a tool_calls finish reason")
    if not cancellation.cancelled and not (text_parts or tool_calls or discarded_tool) and reasoning_parts and not (
        (finish_reason == "length" and (remote or _request_explicitly_enables_thinking(request)))
        or (finish_reason == "stop" and request.tools and request.tool_choice == "none")
    ):
        raise parse_error("returned reasoning without an answer")

    wall_s = max(0.0, time.perf_counter() - started)
    result_metadata: dict[str, object] = {"upstream_response": metadata}
    if prompt_text is not None and not cancellation.cancelled:
        result_metadata["prompt_text"] = prompt_text
    return EngineResult(
        text="".join(text_parts),
        reasoning_text="".join(reasoning_parts) or None,
        metadata=result_metadata,
        tool_calls=tool_calls,
        discarded_tool=discarded_tool,
        metrics=ResponseMetrics(
            backend_inference_wall_ms=wall_s * 1000.0,
            engine_prompt_tokens=prompt_tokens,
            engine_output_tokens=output_tokens,
            engine_reasoning_tokens=reasoning_tokens,
            engine_cached_prompt_tokens=cached_tokens,
            engine_context_window=context_window,
            engine_finish_reason=finish_reason,
            engine_tokens_per_second=output_tokens / wall_s if output_tokens is not None and wall_s else None,
        ),
    )
