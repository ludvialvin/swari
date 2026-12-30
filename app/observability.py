"""Observability: structured logging with request ids, plus Prometheus metrics.

The logging side is dependency-free: a filter injects a per-request id into every
record and a formatter can emit either human-readable text or one JSON object per
line for a log shipper.

Metrics use ``prometheus-client`` when it is installed. Without it the helpers
degrade to no-ops, so nothing in the app has to care whether metrics exist.
"""

from __future__ import annotations

import contextvars
import json
import logging
import time
import uuid
from typing import Any

logger = logging.getLogger(__name__)

#: Current request id, available anywhere via :func:`current_request_id`.
_request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_RESERVED = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "taskName",
    "message",
    "asctime",
    "request_id",
}


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def current_request_id() -> str:
    return _request_id.get()


def set_request_id(value: str) -> None:
    _request_id.set(value)


class RequestIdFilter(logging.Filter):
    """Attach the active request id to every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = current_request_id()
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line: friendly to Loki, CloudWatch, ELK."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": getattr(record, "request_id", "-"),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        # Anything passed via extra= lands here too.
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO", fmt: str = "text") -> None:
    """Install the handler/formatter once, replacing any previous config."""
    root = logging.getLogger()
    numeric = getattr(logging, str(level).upper(), logging.INFO)
    root.setLevel(numeric)

    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler()
    handler.addFilter(RequestIdFilter())
    if str(fmt).lower() == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(request_id)s | %(name)s | %(message)s")
        )
    root.addHandler(handler)

    # uvicorn installs its own handlers; let them inherit ours instead.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv_logger = logging.getLogger(name)
        uv_logger.handlers = []
        uv_logger.propagate = True


# --------------------------------------------------------------------- metrics
try:  # pragma: no cover - optional dependency
    from prometheus_client import REGISTRY, Counter, Gauge, Histogram, generate_latest

    _HAVE_METRICS = True
except Exception:  # pragma: no cover - prometheus-client not installed
    _HAVE_METRICS = False
    Counter = Gauge = Histogram = None  # type: ignore[assignment]
    REGISTRY = None  # type: ignore[assignment]
    generate_latest = None  # type: ignore[assignment]


class _Noop:
    """Stand-in metric so call sites never need a branch."""

    def labels(self, *args: Any, **kwargs: Any) -> _Noop:
        return self

    def inc(self, *args: Any, **kwargs: Any) -> None:
        return None

    def dec(self, *args: Any, **kwargs: Any) -> None:
        return None

    def observe(self, *args: Any, **kwargs: Any) -> None:
        return None

    def set(self, *args: Any, **kwargs: Any) -> None:
        return None


if _HAVE_METRICS:
    REQUEST_COUNT = Counter(
        "swari_http_requests_total",
        "HTTP requests by method, route and status.",
        ["method", "route", "status"],
    )
    REQUEST_LATENCY = Histogram(
        "swari_http_request_seconds",
        "HTTP request latency in seconds.",
        ["method", "route"],
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
    )
    SYNTHESIS_COUNT = Counter(
        "swari_synthesis_total",
        "Synthesis attempts by engine and outcome.",
        ["engine", "status"],
    )
    SYNTHESIS_SECONDS = Histogram(
        "swari_synthesis_seconds",
        "Synthesis duration in seconds.",
        ["engine"],
        buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0),
    )
    SYNTHESIS_CHARS = Counter(
        "swari_synthesis_characters_total",
        "Characters synthesised, by engine.",
        ["engine"],
    )
    CLONE_TRAININGS = Counter(
        "swari_clone_trainings_total",
        "Clone training runs by outcome.",
        ["status"],
    )
    JOBS_ACTIVE = Gauge("swari_jobs_active", "Background jobs currently running.")
    UPLOAD_BYTES = Counter("swari_upload_bytes_total", "Bytes of audio uploaded for cloning.", ["outcome"])
else:  # pragma: no cover - exercised only without prometheus-client
    REQUEST_COUNT = _Noop()
    REQUEST_LATENCY = _Noop()
    SYNTHESIS_COUNT = _Noop()
    SYNTHESIS_SECONDS = _Noop()
    SYNTHESIS_CHARS = _Noop()
    CLONE_TRAININGS = _Noop()
    JOBS_ACTIVE = _Noop()
    UPLOAD_BYTES = _Noop()


def metrics_available() -> bool:
    return _HAVE_METRICS


def render_metrics() -> bytes:
    if not _HAVE_METRICS:  # pragma: no cover - optional dependency
        return b"# prometheus-client is not installed\n"
    return generate_latest(REGISTRY)


class MetricsMiddleware:
    """Count and time every request, labelled by the matched route template.

    Labelling by route template (``/api/audio/{record_id}``) rather than the raw
    path keeps cardinality bounded - otherwise every generated audio id would
    create a new time series.
    """

    def __init__(self, app: Any) -> None:  # noqa: D401 - ASGI signature
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http" or not _HAVE_METRICS:
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()
        status_holder = {"code": 500}

        async def send_wrapper(message: Any) -> None:
            if message["type"] == "http.response.start":
                status_holder["code"] = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            route = scope.get("route")
            template = getattr(route, "path", None) or scope.get("path", "unmatched")
            method = scope.get("method", "GET")
            REQUEST_COUNT.labels(method=method, route=template, status=str(status_holder["code"])).inc()
            REQUEST_LATENCY.labels(method=method, route=template).observe(time.perf_counter() - started)
