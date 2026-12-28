from __future__ import annotations

from collections import deque
from concurrent.futures import CancelledError
from concurrent.futures import Future
from dataclasses import dataclass
from queue import Empty
from queue import Queue
import threading
import time
from typing import Callable
from typing import Literal

from app.config import FairnessSettings
from app.schemas import EngineResult
from app.schemas import ResponseMetrics
from app.schemas import ResponseRequest

from .common import LOGGER
from .common import ModelStateError
from .common import RequestAdmissionError


@dataclass(frozen=True)
class FairnessKeySnapshot:
    fairness_key: str | None
    pending: int
    active: int
    weight: float
    score: float
    rejected_per_key_limit: int
    rejected_executor_limit: int


@dataclass(frozen=True)
class ExecutorSnapshot:
    queue_depth: int
    runtime_inflight: int
    configured_target_inflight: int
    effective_target_inflight: int
    accepting_new_requests: bool
    fairness_keys: tuple[FairnessKeySnapshot, ...] = ()
    fairness_rejected_per_key_limit: int = 0
    fairness_rejected_executor_limit: int = 0


@dataclass(frozen=True)
class EngineStreamEvent:
    type: Literal["output_text.delta", "reasoning_text.delta"]
    delta: str


class CancellationToken:
    def __init__(self) -> None:
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._callback: Callable[[], None] | None = None

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self) -> None:
        with self._lock:
            if self._cancelled.is_set():
                return
            self._cancelled.set()
            callback = self._callback
            self._callback = None
        if callback is not None:
            try:
                callback()
            except Exception:
                LOGGER.warning("Cancellation callback failed.", exc_info=True)

    def set_callback(self, callback: Callable[[], None]) -> None:
        with self._lock:
            cancelled = self._cancelled.is_set()
            if not cancelled:
                self._callback = callback
        if cancelled:
            try:
                callback()
            except Exception:
                LOGGER.warning("Cancellation callback failed.", exc_info=True)

    def clear_callback(self, callback: Callable[[], None]) -> None:
        with self._lock:
            if self._callback is callback:
                self._callback = None


@dataclass
class SchedulerJob:
    request: ResponseRequest
    result_future: Future[EngineResult]
    enqueued_at: float
    job_id: int = 0
    fairness_key: str | None = None
    cancellation: CancellationToken | None = None
    stream_events: Queue[EngineStreamEvent] | None = None

    def emit(self, event: EngineStreamEvent) -> bool:
        if self.stream_events is None or self.cancellation is None:
            return False
        if self.cancellation.cancelled:
            return False
        self.stream_events.put_nowait(event)
        return not self.cancellation.cancelled


class ScheduledStream:
    def __init__(
        self,
        *,
        job: SchedulerJob,
        cancel_fn: Callable[[SchedulerJob], None],
    ) -> None:
        if job.stream_events is None:
            raise ValueError("stream job requires an event queue")
        self._job = job
        self._events = job.stream_events
        self._cancel_fn = cancel_fn

    def poll(self) -> EngineStreamEvent | None:
        try:
            return self._events.get_nowait()
        except Empty:
            return None

    @property
    def done(self) -> bool:
        return self._job.result_future.done() and self._events.empty()

    def result(self) -> EngineResult:
        return self._job.result_future.result()

    def cancel(self) -> None:
        self._cancel_fn(self._job)

    def add_done_callback(self, callback: Callable[[Future[EngineResult]], None]) -> None:
        self._job.result_future.add_done_callback(callback)


@dataclass
class _FairnessState:
    pending_jobs: deque[SchedulerJob]
    weight: float
    virtual_service_ms: float
    active_started_at: dict[int, float]
    activation_order: int
    last_selected_order: int
    idle_since: float | None = None
    rejected_per_key_limit: int = 0
    rejected_executor_limit: int = 0


class _FairPendingQueue:
    def __init__(self, *, model_name: str, settings: FairnessSettings) -> None:
        self._model_name = model_name
        self._settings = settings
        self._states: dict[str | None, _FairnessState] = {}
        self._pending_count = 0
        self._next_job_id = 1
        self._next_activation_order = 0
        self._next_selection_order = 1
        self._rejected_per_key_limit = 0
        self._rejected_executor_limit = 0

    @property
    def pending_count(self) -> int:
        return self._pending_count

    @property
    def rejected_count(self) -> int:
        return self._rejected_per_key_limit + self._rejected_executor_limit

    @property
    def rejected_per_key_limit(self) -> int:
        return self._rejected_per_key_limit

    @property
    def rejected_executor_limit(self) -> int:
        return self._rejected_executor_limit

    def enqueue(
        self,
        *,
        request: ResponseRequest,
        result_future: Future[EngineResult],
        now: float,
    ) -> SchedulerJob:
        self._expire_idle_states(now)
        fairness_key = request.fairness_key
        state = self._states.get(fairness_key)
        if state is not None and len(state.pending_jobs) >= self._settings.max_pending_per_key:
            state.rejected_per_key_limit += 1
            self._rejected_per_key_limit += 1
            raise RequestAdmissionError(
                code="fairness_key_queue_full",
                status_code=429,
                message=(
                    f"pending queue for fairness key {self._display_key(fairness_key)!r} "
                    f"is full for model {self._model_name!r}"
                ),
            )
        if self._pending_count >= self._settings.max_pending_per_executor:
            if state is not None:
                state.rejected_executor_limit += 1
            self._rejected_executor_limit += 1
            raise RequestAdmissionError(
                code="executor_queue_full",
                status_code=429,
                message=f"pending queue is full for model {self._model_name!r}",
            )
        if state is None:
            state = self._new_state(fairness_key, now)
            self._states[fairness_key] = state

        job = SchedulerJob(
            request=request,
            result_future=result_future,
            enqueued_at=now,
            job_id=self._next_job_id,
            fairness_key=fairness_key,
        )
        self._next_job_id += 1
        state.pending_jobs.append(job)
        state.idle_since = None
        self._pending_count += 1
        return job

    def pop_next(self, *, now: float) -> SchedulerJob | None:
        self._expire_idle_states(now)
        candidates = [state for state in self._states.values() if state.pending_jobs]
        if not candidates:
            return None
        selected_state = min(
            candidates,
            key=lambda state: (
                self._score(state, now),
                len(state.active_started_at) >= self._settings.soft_max_inflight_per_key,
                state.last_selected_order,
                state.activation_order,
            ),
        )
        job = selected_state.pending_jobs.popleft()
        selected_state.active_started_at[job.job_id] = now
        selected_state.last_selected_order = self._next_selection_order
        selected_state.idle_since = None
        self._next_selection_order += 1
        self._pending_count -= 1
        return job

    def complete(self, job: SchedulerJob, *, service_ms: float, now: float) -> None:
        state = self._states.get(job.fairness_key)
        if state is None or state.active_started_at.pop(job.job_id, None) is None:
            return
        state.virtual_service_ms += max(0.0, service_ms) / self._weight(job.fairness_key)
        self._mark_idle_if_needed(state, now)

    def abandon(self, job: SchedulerJob, *, now: float) -> None:
        state = self._states.get(job.fairness_key)
        if state is None:
            return
        state.active_started_at.pop(job.job_id, None)
        self._mark_idle_if_needed(state, now)

    def remove(self, job: SchedulerJob, *, now: float) -> bool:
        state = self._states.get(job.fairness_key)
        if state is None:
            return False
        for index, pending_job in enumerate(state.pending_jobs):
            if pending_job is job:
                del state.pending_jobs[index]
                self._pending_count -= 1
                self._mark_idle_if_needed(state, now)
                return True
        return False

    def drain(self, *, now: float) -> list[SchedulerJob]:
        drained: list[SchedulerJob] = []
        for state in self._states.values():
            drained.extend(state.pending_jobs)
            state.pending_jobs.clear()
            self._mark_idle_if_needed(state, now)
        self._pending_count = 0
        return drained

    def score(self, fairness_key: str | None, *, now: float) -> float | None:
        self._expire_idle_states(now)
        state = self._states.get(fairness_key)
        if state is None:
            return None
        return self._score(state, now)

    def snapshots(self, *, now: float) -> tuple[FairnessKeySnapshot, ...]:
        self._expire_idle_states(now)
        return tuple(
            FairnessKeySnapshot(
                fairness_key=fairness_key,
                pending=len(state.pending_jobs),
                active=len(state.active_started_at),
                weight=state.weight,
                score=self._score(state, now),
                rejected_per_key_limit=state.rejected_per_key_limit,
                rejected_executor_limit=state.rejected_executor_limit,
            )
            for fairness_key, state in sorted(
                self._states.items(),
                key=lambda item: (item[0] is not None, item[0] or ""),
            )
            if state.pending_jobs or state.active_started_at
        )

    def _new_state(self, fairness_key: str | None, now: float) -> _FairnessState:
        active_states = [
            state
            for state in self._states.values()
            if state.pending_jobs or state.active_started_at
        ]
        baseline = min((self._score(state, now) for state in active_states), default=0.0)
        state = _FairnessState(
            pending_jobs=deque(),
            weight=self._weight(fairness_key),
            virtual_service_ms=baseline,
            active_started_at={},
            activation_order=self._next_activation_order,
            last_selected_order=0,
        )
        self._next_activation_order += 1
        return state

    def _score(self, state: _FairnessState, now: float) -> float:
        active_elapsed_ms = sum(
            max(0.0, now - started_at) * 1000.0
            for started_at in state.active_started_at.values()
        )
        return state.virtual_service_ms + (active_elapsed_ms / state.weight)

    def _weight(self, fairness_key: str | None) -> float:
        if fairness_key is None:
            return self._settings.default_weight
        return self._settings.weights.get(fairness_key, self._settings.default_weight)

    def _mark_idle_if_needed(self, state: _FairnessState, now: float) -> None:
        if not state.pending_jobs and not state.active_started_at:
            state.idle_since = now

    def _expire_idle_states(self, now: float) -> None:
        expired_keys = [
            fairness_key
            for fairness_key, state in self._states.items()
            if state.idle_since is not None
            and now - state.idle_since >= self._settings.idle_state_ttl_s
        ]
        for fairness_key in expired_keys:
            del self._states[fairness_key]

    @staticmethod
    def _display_key(fairness_key: str | None) -> str:
        return fairness_key if fairness_key is not None else "anonymous"


StreamFn = Callable[
    [ResponseRequest, Callable[[EngineStreamEvent], bool], CancellationToken],
    EngineResult,
]


class LoadedModelExecutor:
    def __init__(
        self,
        *,
        model_name: str,
        complete_fn: Callable[[ResponseRequest], EngineResult],
        stream_fn: StreamFn | None = None,
        runtime_capability: int = 1,
        configured_target_inflight: int,
        fairness_settings: FairnessSettings,
    ) -> None:
        self.model_name = str(model_name)
        self._complete_fn = complete_fn
        self._stream_fn = stream_fn
        self._configured_target_inflight = max(1, int(configured_target_inflight))
        self._effective_target_inflight = min(self._configured_target_inflight, max(1, runtime_capability))
        self._runtime_inflight = 0
        self._pending_queue = _FairPendingQueue(
            model_name=self.model_name,
            settings=fairness_settings,
        )
        self._accepting_new_requests = True
        self._cond = threading.Condition()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"llm-pool-executor-{self.model_name}",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def enqueue(self, request: ResponseRequest) -> Future[EngineResult]:
        result_future: Future[EngineResult] = Future()
        with self._cond:
            if not self._accepting_new_requests:
                raise ModelStateError(self.model_name, "model_unloading")
            self._pending_queue.enqueue(
                request=request,
                result_future=result_future,
                now=time.perf_counter(),
            )
            self._cond.notify_all()
        return result_future

    def enqueue_stream(self, request: ResponseRequest) -> ScheduledStream:
        result_future: Future[EngineResult] = Future()
        with self._cond:
            if not self._accepting_new_requests:
                raise ModelStateError(self.model_name, "model_unloading")
            job = self._pending_queue.enqueue(
                request=request,
                result_future=result_future,
                now=time.perf_counter(),
            )
            job.cancellation = CancellationToken()
            job.stream_events = Queue()
            self._cond.notify_all()
        return ScheduledStream(job=job, cancel_fn=self.cancel)

    def cancel(self, job: SchedulerJob) -> None:
        with self._cond:
            removed = self._pending_queue.remove(job, now=time.perf_counter())
            self._cond.notify_all()
        if job.cancellation is not None:
            job.cancellation.cancel()
        if removed:
            job.result_future.cancel()

    def snapshot(self) -> ExecutorSnapshot:
        with self._cond:
            fairness_keys = self._pending_queue.snapshots(now=time.perf_counter())
            return ExecutorSnapshot(
                queue_depth=self._pending_queue.pending_count,
                runtime_inflight=self._runtime_inflight,
                configured_target_inflight=self._configured_target_inflight,
                effective_target_inflight=self._effective_target_inflight,
                accepting_new_requests=self._accepting_new_requests,
                fairness_keys=fairness_keys,
                fairness_rejected_per_key_limit=self._pending_queue.rejected_per_key_limit,
                fairness_rejected_executor_limit=self._pending_queue.rejected_executor_limit,
            )

    def begin_shutdown(self) -> None:
        with self._cond:
            self._accepting_new_requests = False
            cancelled_jobs = self._pending_queue.drain(now=time.perf_counter())
            self._cond.notify_all()
        for job in cancelled_jobs:
            if job.cancellation is not None:
                job.cancellation.cancel()
            self._set_future_exception(job.result_future, ModelStateError(self.model_name, "model_unloading"))

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout=timeout)

    def _run_loop(self) -> None:
        while True:
            with self._cond:
                while not self._pending_queue.pending_count or self._runtime_inflight >= self._effective_target_inflight:
                    if not self._accepting_new_requests and self._runtime_inflight == 0:
                        return
                    self._cond.wait()
                dequeued_at = time.perf_counter()
                job = self._pending_queue.pop_next(now=dequeued_at)
                if job is None:
                    continue
                self._runtime_inflight += 1
            try:
                threading.Thread(
                    target=self._run_job,
                    kwargs={"job": job, "dequeued_at": dequeued_at},
                    name=f"llm-pool-worker-{self.model_name}",
                    daemon=True,
                ).start()
            except Exception as exc:
                with self._cond:
                    self._runtime_inflight -= 1
                    self._pending_queue.abandon(job, now=time.perf_counter())
                    self._cond.notify_all()
                self._set_future_exception(job.result_future, exc)

    def _run_job(self, *, job: SchedulerJob, dequeued_at: float) -> None:
        result: EngineResult | None = None
        error: Exception | None = None
        abandoned = False
        backend_started_at = time.perf_counter()
        backend_finished_at: float | None = None
        try:
            if job.cancellation is not None and job.cancellation.cancelled:
                abandoned = True
                raise CancelledError()
            if job.stream_events is not None:
                if self._stream_fn is None or job.cancellation is None:
                    raise RuntimeError("model does not support streaming")
                result = self._stream_fn(job.request, job.emit, job.cancellation)
            else:
                result = self._complete_fn(job.request)
            backend_finished_at = time.perf_counter()
            metrics_payload = (
                result.metrics.model_dump()
                if hasattr(result.metrics, "model_dump")
                else result.metrics.dict()
            )
            metrics_payload["engine_queue_wait_ms"] = max(0.0, (dequeued_at - job.enqueued_at) * 1000.0)
            metrics_payload["backend_inference_wall_ms"] = max(
                0.0,
                (backend_finished_at - backend_started_at) * 1000.0,
            )
            result = EngineResult(
                text=result.text,
                metrics=ResponseMetrics(**metrics_payload),
                reasoning_text=result.reasoning_text,
                metadata=result.metadata,
                tool_calls=result.tool_calls,
            )
        except Exception as exc:
            if backend_finished_at is None:
                backend_finished_at = time.perf_counter()
            error = exc
        finally:
            if backend_finished_at is None:
                backend_finished_at = time.perf_counter()
            service_ms = max(0.0, (backend_finished_at - backend_started_at) * 1000.0)
            with self._cond:
                self._runtime_inflight -= 1
                if abandoned:
                    self._pending_queue.abandon(job, now=backend_finished_at)
                else:
                    self._pending_queue.complete(job, service_ms=service_ms, now=backend_finished_at)
                self._cond.notify_all()
        if error is not None:
            self._set_future_exception(job.result_future, error)
        elif result is not None:
            self._set_future_result(job.result_future, result)

    @staticmethod
    def _set_future_result(result_future: Future[EngineResult], result: EngineResult) -> None:
        try:
            result_future.set_result(result)
        except Exception:
            pass

    @staticmethod
    def _set_future_exception(result_future: Future[EngineResult], exc: Exception) -> None:
        try:
            result_future.set_exception(exc)
        except Exception:
            pass


class RuntimeScheduler:
    def __init__(self, fairness_settings: FairnessSettings | None = None) -> None:
        self._fairness_settings = fairness_settings or FairnessSettings()
        self._executors: dict[str, LoadedModelExecutor] = {}
        self._lock = threading.RLock()

    def register(
        self,
        *,
        model_name: str,
        complete_fn: Callable[[ResponseRequest], EngineResult],
        stream_fn: StreamFn | None = None,
        runtime_capability: int = 1,
        configured_target_inflight: int,
    ) -> LoadedModelExecutor:
        executor = LoadedModelExecutor(
            model_name=model_name,
            complete_fn=complete_fn,
            stream_fn=stream_fn,
            runtime_capability=runtime_capability,
            configured_target_inflight=configured_target_inflight,
            fairness_settings=self._fairness_settings,
        )
        with self._lock:
            if model_name in self._executors:
                raise ValueError(f"executor already registered for model: {model_name}")
            executor.start()
            self._executors[model_name] = executor
        return executor

    def get(self, model_name: str) -> LoadedModelExecutor | None:
        with self._lock:
            return self._executors.get(model_name)

    def unregister(self, model_name: str) -> LoadedModelExecutor | None:
        with self._lock:
            return self._executors.pop(model_name, None)

    def close(self) -> None:
        with self._lock:
            executors = list(self._executors.values())
            self._executors.clear()
        for executor in executors:
            executor.begin_shutdown()
        for executor in executors:
            executor.join(timeout=1.0)
