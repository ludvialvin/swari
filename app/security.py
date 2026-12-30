"""Access control: optional API key authentication and request rate limiting.

Both are deliberately dependency-light so the service still runs on a bare
``pip install fastapi``:

* **API key** - when ``TTS_API_KEY`` is set, every ``/api/*`` call must send
  ``X-API-Key``. The key is compared with :func:`hmac.compare_digest` to avoid
  timing leaks. When the setting is empty the API stays open, which is the right
  default for a local tool.
* **Rate limiting** - a token bucket per client, implemented in-process. It is
  not a distributed limiter (that needs Redis), but it is enough to stop one
  client from saturating a single-process deployment.

The static UI, ``/``, health and the docs stay public: they are what a browser
loads before it can possibly know an API key.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import threading
import time
from dataclasses import dataclass

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

#: Paths that never require an API key.
_PUBLIC_PREFIXES = (
    "/docs",
    "/redoc",
    "/openapi.json",
    "/static/",
    "/favicon",
    "/site.webmanifest",
)
_PUBLIC_EXACT = {"/", "/api/health"}


def is_public_path(path: str) -> bool:
    if path in _PUBLIC_EXACT:
        return True
    return any(path == prefix or path.startswith(prefix) for prefix in _PUBLIC_PREFIXES)


def keys_match(provided: str | None, expected: str) -> bool:
    """Constant-time comparison that tolerates a missing header."""
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


class ApiKeyMiddleware:
    """Reject ``/api/*`` requests without a valid ``X-API-Key`` when configured."""

    def __init__(self, app: ASGIApp, api_key: str, header: str = "x-api-key") -> None:
        self.app = app
        self.api_key = api_key
        self.header = header.lower().encode("ascii")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self.api_key:
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if not path.startswith("/api/") or is_public_path(path):
            await self.app(scope, receive, send)
            return

        provided: str | None = None
        for name, value in scope.get("headers", []):
            if name.lower() == self.header:
                provided = value.decode("latin-1").strip()
                break

        # Browsers cannot set custom headers on <audio src>, so allow the key as
        # a query parameter too. It is only checked for /api paths.
        if not provided:
            query = scope.get("query_string", b"").decode("latin-1")
            for pair in query.split("&"):
                if pair.startswith("api_key="):
                    provided = pair.split("=", 1)[1]
                    break

        if not keys_match(provided, self.api_key):
            response = JSONResponse(
                status_code=401,
                content={
                    "detail": "API key tidak valid atau tidak dikirim (header X-API-Key).",
                    "code": "unauthorized",
                    "context": {},
                },
                headers={"WWW-Authenticate": "ApiKey"},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


class RateLimiterMiddleware:
    """Token-bucket rate limiter keyed by API key or client address.

    ``limit`` requests are allowed per ``window`` seconds. ``/api/health`` and
    static assets are exempt so monitoring never eats into a user's budget.
    """

    EXEMPT = {"/api/health"}

    def __init__(
        self,
        app: ASGIApp,
        limit: int,
        window_seconds: float = 60.0,
        burst: int | None = None,
    ) -> None:
        self.app = app
        # 0 (or negative) disables limiting entirely - do not clamp it to 1.
        self.limit = int(limit)
        self.window = max(1.0, float(window_seconds))
        self.burst = max(self.limit, int(burst if burst is not None else self.limit)) if self.limit > 0 else 0
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()
        self._last_gc = time.monotonic()

    def _client_key(self, scope: Scope) -> str:
        headers = scope.get("headers", [])
        for name, value in headers:
            if name.lower() == b"x-api-key":
                # Never store the raw key; hash it.
                return "key:" + hashlib.sha256(value).hexdigest()[:16]
        client = scope.get("client")
        return f"ip:{client[0]}" if client else "ip:unknown"

    def _consume(self, key: str) -> tuple[bool, float, int]:
        """Take one token. Returns (allowed, retry_after_seconds, remaining)."""
        now = time.monotonic()
        refill_rate = self.limit / self.window
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = _Bucket(tokens=float(self.burst), updated_at=now)
                self._buckets[key] = bucket
            else:
                elapsed = now - bucket.updated_at
                bucket.tokens = min(float(self.burst), bucket.tokens + elapsed * refill_rate)
                bucket.updated_at = now

            # Occasionally drop idle buckets so the dict cannot grow forever.
            if now - self._last_gc > self.window * 5:
                cutoff = now - self.window * 5
                for stale_key in [k for k, b in self._buckets.items() if b.updated_at < cutoff]:
                    self._buckets.pop(stale_key, None)
                self._last_gc = now

            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return True, 0.0, int(bucket.tokens)

            deficit = 1.0 - bucket.tokens
            return False, deficit / refill_rate, 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self.limit <= 0:
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if not path.startswith("/api/") or path in self.EXEMPT:
            await self.app(scope, receive, send)
            return

        key = self._client_key(scope)
        allowed, retry_after, remaining = self._consume(key)
        headers = {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(max(0, remaining)),
        }
        if not allowed:
            retry_after_int = max(1, int(retry_after + 0.999))
            headers["Retry-After"] = str(retry_after_int)
            response = JSONResponse(
                status_code=429,
                content={
                    "detail": (
                        f"Terlalu banyak permintaan. Batas {self.limit} per "
                        f"{(self.window / 60):.0f} menit. Coba lagi dalam {retry_after_int} detik."
                    ),
                    "code": "rate_limited",
                    "context": {"retry_after": retry_after_int},
                },
                headers=headers,
            )
            await response(scope, receive, send)
            return

        async def send_with_headers(message):  # type: ignore[no-untyped-def]
            if message["type"] == "http.response.start":
                existing = list(message.get("headers", []))
                existing.extend(
                    (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()
                )
                message["headers"] = existing
            await send(message)

        await self.app(scope, receive, send_with_headers)
