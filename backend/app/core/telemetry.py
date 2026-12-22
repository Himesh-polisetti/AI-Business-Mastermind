"""Request-scoped execution telemetry, stage timings, and live event hooks."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any


EventEmitter = Callable[[str, dict[str, Any]], Awaitable[None]]

_current_telemetry: ContextVar[RequestTelemetry | None] = ContextVar(
    "abm_current_telemetry", default=None
)
_current_emitter: ContextVar[EventEmitter | None] = ContextVar(
    "abm_current_emitter", default=None
)


@dataclass
class StageRecord:
    stage: str
    elapsed_ms: float
    meta: dict[str, Any] = field(default_factory=dict)


class RequestTelemetry:
    """Collects detailed timing and execution metadata for a single API request."""

    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex[:12]
        self.started_at = time.perf_counter()
        self.stages: dict[str, float] = {}
        self.events: list[StageRecord] = []
        self.ollama_calls: list[dict[str, Any]] = []
        self.cache_hits: dict[str, int] = {}
        self.cache_misses: dict[str, int] = {}
        self.last_model: str | None = None
        self.model_switches: int = 0
        self.routing_method: str | None = None
        self.rag_strategy: str | None = None
        self.rag_iterations: int = 0

    def record_stage(self, stage: str, elapsed_ms: float, **meta: Any) -> None:
        rounded = round(max(0.0, elapsed_ms), 2)
        self.stages[stage] = round(self.stages.get(stage, 0.0) + rounded, 2)
        self.events.append(StageRecord(stage=stage, elapsed_ms=rounded, meta=meta))

    def record_ollama_call(
        self,
        *,
        model: str,
        purpose: str,
        elapsed_ms: float,
        load_ms: float = 0.0,
        prompt_eval_ms: float = 0.0,
        eval_ms: float = 0.0,
        prompt_tokens: int = 0,
        eval_tokens: int = 0,
        streamed: bool = False,
        used_fallback: bool = False,
    ) -> None:
        if self.last_model is not None and self.last_model != model:
            self.model_switches += 1
        self.last_model = model
        self.record_stage("ollama_load", load_ms, model=model, purpose=purpose)
        self.record_stage("ollama_generate", elapsed_ms, model=model, purpose=purpose)
        self.ollama_calls.append(
            {
                "model": model,
                "purpose": purpose,
                "elapsed_ms": round(elapsed_ms, 2),
                "load_ms": round(load_ms, 2),
                "prompt_eval_ms": round(prompt_eval_ms, 2),
                "eval_ms": round(eval_ms, 2),
                "prompt_tokens": prompt_tokens,
                "eval_tokens": eval_tokens,
                "streamed": streamed,
                "used_fallback": used_fallback,
            }
        )

    def record_cache(self, namespace: str, hit: bool) -> None:
        bucket = self.cache_hits if hit else self.cache_misses
        bucket[namespace] = bucket.get(namespace, 0) + 1

    def total_ms(self) -> float:
        return round((time.perf_counter() - self.started_at) * 1000.0, 2)

    def summary(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "total_api_ms": self.total_ms(),
            "stages_ms": dict(self.stages),
            "routing_method": self.routing_method,
            "rag_strategy": self.rag_strategy,
            "rag_iterations": self.rag_iterations,
            "ollama_calls": list(self.ollama_calls),
            "model_switches": self.model_switches,
            "cache_hits": dict(self.cache_hits),
            "cache_misses": dict(self.cache_misses),
        }


def get_telemetry() -> RequestTelemetry | None:
    return _current_telemetry.get()


def bind_telemetry(telemetry: RequestTelemetry) -> Token:
    return _current_telemetry.set(telemetry)


def reset_telemetry(token: Token) -> None:
    _current_telemetry.reset(token)


def bind_emitter(emitter: EventEmitter | None) -> Token:
    return _current_emitter.set(emitter)


def reset_emitter(token: Token) -> None:
    _current_emitter.reset(token)


async def emit_event(event_type: str, payload: dict[str, Any]) -> None:
    emitter = _current_emitter.get()
    if emitter is None:
        return
    try:
        result = emitter(event_type, payload)
        if asyncio.iscoroutine(result):
            await result
    except Exception:
        # Never allow telemetry/UI event emission failures to crash workflows.
        pass


@contextmanager
def track_stage(stage: str, **meta: Any):
    started = time.perf_counter()
    try:
        yield
    finally:
        telemetry = _current_telemetry.get()
        if telemetry is not None:
            telemetry.record_stage(stage, (time.perf_counter() - started) * 1000.0, **meta)


@asynccontextmanager
async def atrack_stage(stage: str, **meta: Any):
    started = time.perf_counter()
    try:
        yield
    finally:
        telemetry = _current_telemetry.get()
        if telemetry is not None:
            telemetry.record_stage(stage, (time.perf_counter() - started) * 1000.0, **meta)
