from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

from fastapi import FastAPI
from fastapi import HTTPException
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.responses import StreamingResponse

from app.config import load_settings
from app.engine import build_engine
from app.engine import BackendExecutionError
from app.engine import ModelStateError
from app.engine import RequestAdmissionError
from app.engine import SettingsReloadConflictError
from app.engine import SettingsReloadValidationError
from app.engine import UnknownModelError
from app.schemas import AdminModelEntry
from app.schemas import AdminGpuMemoryEnvelope
from app.schemas import AdminLoadRequest
from app.schemas import AdminModelsEnvelope
from app.schemas import AdminSettingsReloadEnvelope
from app.schemas import OutputText
from app.schemas import ResponseEnvelope
from app.schemas import ResponseMetrics
from app.schemas import ResponseRequest
from app.schemas import ToolCall


LOGGER = logging.getLogger("uvicorn.error.llm_pool.metrics")


def _chunk_text(text: str, *, size: int = 24) -> list[str]:
    if text == "":
        return [""]
    return [text[index : index + size] for index in range(0, len(text), size)]


def _sse_event(event: str, payload: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=True)}\n\n"


def _metrics_payload(metrics: ResponseMetrics) -> dict[str, object]:
    if hasattr(metrics, "model_dump"):
        return metrics.model_dump()
    return metrics.dict()


def _stream_response(
    response_id: str,
    request: ResponseRequest,
    output_text: str,
    reasoning_text: str | None,
    metrics: ResponseMetrics,
    metadata: dict[str, object] | None = None,
    tool_calls: tuple[ToolCall, ...] = (),
) -> Iterator[str]:
    yield _sse_event(
        "response.created",
        {"id": response_id, "model": request.model, "object": "response"},
    )
    if reasoning_text:
        for chunk in _chunk_text(reasoning_text):
            yield _sse_event(
                "response.reasoning_text.delta",
                {"id": response_id, "delta": chunk},
            )
    for chunk in _chunk_text(output_text):
        yield _sse_event(
            "response.output_text.delta",
            {"id": response_id, "delta": chunk},
        )
    yield _sse_event(
        "response.metrics",
        {"id": response_id, "metrics": _metrics_payload(metrics)},
    )
    yield _sse_event(
        "response.completed",
        {
            "id": response_id,
            "output_text": output_text,
            "reasoning_text": reasoning_text,
            "finish_reason": metrics.engine_finish_reason,
            "metadata": metadata or {},
            **({"tool_calls": [call.model_dump() for call in tool_calls]} if tool_calls else {}),
        },
    )


async def _native_stream_response(
    response_id: str,
    request: ResponseRequest,
    stream,
    raw_request: Request | None = None,
):
    completed = False
    max_wait = request.stream_batch_ms / 1000
    seen: set[str] = set()
    pending_type = ""
    pending = ""
    flush_at = 0.0
    loop = asyncio.get_running_loop()
    poll_disconnect = False
    if raw_request is not None:
        spec_version = raw_request.scope.get("asgi", {}).get("spec_version", "2.0")
        poll_disconnect = tuple(map(int, spec_version.split("."))) >= (2, 4)
    try:
        yield _sse_event(
            "response.created",
            {"id": response_id, "model": request.model, "object": "response"},
        )
        while True:
            if (
                poll_disconnect
                and raw_request is not None
                and await raw_request.is_disconnected()
            ):
                return
            event = stream.poll()
            if pending and (
                loop.time() >= flush_at
                or (event is not None and (event.type != pending_type or len(pending) + len(event.delta) > 256))
                or (event is None and stream.done)
            ):
                yield _sse_event(f"response.{pending_type}", {"id": response_id, "delta": pending})
                pending = ""
                if event is None:
                    continue
            if event is not None:
                if not max_wait or event.type not in seen or len(event.delta) >= 256:
                    seen.add(event.type)
                    yield _sse_event(f"response.{event.type}", {"id": response_id, "delta": event.delta})
                else:
                    if not pending:
                        pending_type = event.type
                        flush_at = loop.time() + max_wait
                    pending += event.delta
                continue
            if stream.done:
                result = stream.result()
                yield _sse_event(
                    "response.metrics",
                    {"id": response_id, "metrics": _metrics_payload(result.metrics)},
                )
                payload = {
                    "id": response_id,
                    "output_text": result.text,
                    "reasoning_text": result.reasoning_text,
                    "finish_reason": result.metrics.engine_finish_reason,
                    "metadata": result.metadata,
                }
                if result.discarded_tool:
                    payload["discarded_tool"] = result.discarded_tool
                if result.tool_calls:
                    payload["tool_calls"] = [call.model_dump() for call in result.tool_calls]
                yield _sse_event("response.completed", payload)
                completed = True
                return
            await asyncio.sleep(min(0.01, max(0, flush_at - loop.time())) if pending else 0.01)
    except Exception as exc:
        code = getattr(exc, "code", "stream_failed")
        message = getattr(exc, "message", None) or str(exc) or "stream failed"
        if isinstance(exc, ModelStateError):
            message = f"model {exc.model_name!r} is unavailable: {exc.code}"
        elif request.has_tool_image:
            # Report known causes without forwarding upstream text that may quote the PNG.
            if "cannot identify image file" in message:
                message = "vLLM could not decode the tool image"
            else:
                message = {
                    "context_limit_exceeded": "The request exceeds the model's context limit",
                    "vllm_serve_timeout": "Streaming chat completion timed out",
                    "vllm_serve_connection_error": "Streaming chat completion connection failed",
                }.get(code, "Tool image request failed")
        yield _sse_event(
            "response.failed",
            {"id": response_id, "error": {"code": code, "message": message}},
        )
    finally:
        if not completed:
            stream.cancel()


class _CancellableStreamingResponse(StreamingResponse):
    def __init__(self, *args, cancel, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._cancel = cancel

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._cancel()


def _log_inference(response_id: str, request: ResponseRequest, metrics: ResponseMetrics) -> None:
    payload = {
        "event": "llm_pool.inference",
        "request_id": response_id,
        "model": request.model,
        "fairness_key": request.fairness_key or "anonymous",
        "stream": request.stream,
        "metrics": _metrics_payload(metrics),
    }
    LOGGER.info("%s", json.dumps(payload, ensure_ascii=True, sort_keys=True))


def create_app(settings_path: str | Path | None = None) -> FastAPI:
    settings = load_settings(settings_path)
    engine = build_engine(settings)
    app = FastAPI(title="LLM Pool API")

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError):
        # FastAPI normally echoes invalid input, including whole messages and inline images.
        errors = [{key: error[key] for key in ("type", "loc", "msg")} for error in exc.errors()]
        # A bad discriminator or dictionary key can appear in the message or location itself.
        for error in errors:
            if "base64," in str(error):
                error.update(loc=["body"], msg="Invalid request body")
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.on_event("shutdown")
    def shutdown_engine() -> None:
        close = getattr(engine, "close", None)
        if callable(close):
            close()

    @app.get("/v1/models")
    def list_models() -> dict[str, object]:
        list_models_payload = getattr(engine, "list_models_payload", None)
        if callable(list_models_payload):
            return list_models_payload()
        loaded_models = sorted(getattr(engine, "_models", {}).keys())
        return {"models": loaded_models}

    @app.get(
        "/v1/admin/models",
        response_model=AdminModelsEnvelope,
        tags=["admin"],
        summary="List configured models and runtime state",
        description="Returns all models from the merged settings and their current runtime state.",
    )
    def list_admin_models() -> dict[str, object]:
        return engine.admin_models_payload()

    @app.post(
        "/v1/admin/settings/reload",
        response_model=AdminSettingsReloadEnvelope,
        tags=["admin"],
        summary="Reload settings files",
        description=(
            "Reloads the merged settings.json and local.json model catalog without automatically "
            "loading or unloading models. Changes that would invalidate a loaded runtime are rejected. "
            "Service changes are accepted but require a process restart."
        ),
    )
    def reload_runtime_settings() -> dict[str, object]:
        try:
            reloaded_settings = load_settings(settings_path)
        except (OSError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_settings", "message": str(exc)},
            ) from exc
        try:
            return engine.reload_settings(reloaded_settings)
        except SettingsReloadConflictError as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": "settings_reload_conflict", "conflicts": exc.conflicts},
            ) from exc
        except SettingsReloadValidationError as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_settings", "message": str(exc)},
            ) from exc

    @app.get(
        "/v1/admin/gpu-memory",
        response_model=AdminGpuMemoryEnvelope,
        tags=["admin"],
        summary="Get GPU memory usage and model VRAM estimates",
        description=(
            "Returns current GPU memory usage from nvidia-smi and approximate per-model VRAM usage "
            "for both loaded and unloaded models."
        ),
    )
    def get_gpu_memory() -> dict[str, object]:
        return engine.admin_gpu_memory_payload()

    @app.post(
        "/v1/admin/models/{model_name}/load",
        response_model=AdminModelEntry,
        tags=["admin"],
        summary="Load one configured model",
        description=(
            "Loads one model that already exists in the merged settings. "
            "This operation is live-only and does not modify settings files. "
            "An optional request body may supply temporary backend-specific load overrides."
        ),
    )
    def load_model(model_name: str, load_request: AdminLoadRequest | None = None) -> dict[str, object]:
        try:
            return engine.load_model(model_name, load_request)
        except UnknownModelError as exc:
            raise HTTPException(
                status_code=404,
                detail={"code": "unknown_model", "model": model_name},
            ) from exc
        except ModelStateError as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": exc.code, "model": model_name},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "invalid_load_request",
                    "model": model_name,
                    "message": str(exc),
                },
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=500,
                detail={
                    "code": "model_load_failed",
                    "model": model_name,
                    "message": str(exc),
                },
            ) from exc

    @app.post(
        "/v1/admin/models/{model_name}/unload",
        response_model=AdminModelEntry,
        tags=["admin"],
        summary="Unload one loaded model",
        description=(
            "Gracefully unloads one model at runtime. New requests are rejected once unloading "
            "starts, and in-flight requests are allowed to finish before resources are released."
        ),
    )
    def unload_model(model_name: str) -> dict[str, object]:
        try:
            return engine.unload_model(model_name)
        except UnknownModelError as exc:
            raise HTTPException(
                status_code=404,
                detail={"code": "unknown_model", "model": model_name},
            ) from exc
        except ModelStateError as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": exc.code, "model": model_name},
            ) from exc

    @app.post("/v1/responses")
    def create_response(request: ResponseRequest, raw_request: Request):
        started_at = time.perf_counter()
        response_id = f"resp_{uuid.uuid4().hex}"
        stream = None
        try:
            if request.stream:
                open_stream = getattr(engine, "stream", None)
                if callable(open_stream):
                    stream = open_stream(request)
            if stream is None:
                result = engine.complete(request)
        except UnknownModelError as exc:
            raise HTTPException(
                status_code=404,
                detail={"code": "unknown_model", "model": request.model},
            ) from exc
        except ModelStateError as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": exc.code, "model": request.model},
            ) from exc
        except RequestAdmissionError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={
                    "code": exc.code,
                    "model": request.model,
                    "message": exc.message,
                },
            ) from exc
        except BackendExecutionError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={
                    "code": exc.code,
                    "model": request.model,
                    "message": exc.message,
                },
            ) from exc
        if stream is not None:
            def log_stream_result() -> None:
                try:
                    result = stream.result()
                except Exception:
                    return
                _log_inference(response_id, request, result.metrics)

            stream.add_done_callback(log_stream_result)
            return _CancellableStreamingResponse(
                _native_stream_response(response_id, request, stream, raw_request),
                media_type="text/event-stream",
                cancel=stream.cancel,
            )
        total_ms = max(0.0, (time.perf_counter() - started_at) * 1000.0)
        metrics_payload = (
            result.metrics.model_dump()
            if hasattr(result.metrics, "model_dump")
            else result.metrics.dict()
        )
        metrics_payload["pool_total_wall_ms"] = total_ms
        metrics = ResponseMetrics(**metrics_payload)
        _log_inference(response_id, request, metrics)
        if request.stream:
            return StreamingResponse(
                _stream_response(response_id, request, result.text, result.reasoning_text, metrics,
                                 result.metadata, result.tool_calls),
                media_type="text/event-stream",
            )

        return ResponseEnvelope(
            id=response_id,
            model=request.model,
            output=[OutputText(text=result.text)],
            output_text=result.text,
            reasoning_text=result.reasoning_text,
            metrics=metrics,
            metadata=result.metadata,
        )

    return app


app = create_app()
