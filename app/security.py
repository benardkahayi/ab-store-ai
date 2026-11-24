import secrets
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from app import config


class RateLimiter:
    """In-memory sliding-window limiter, keyed by client IP.

    Good for a single API process. With several workers or servers, each keeps
    its own count; move this to Redis at that point.
    """

    def __init__(self, max_requests: int, window_seconds: float = 60.0):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= self.window_seconds:
                hits.popleft()
            if len(hits) >= self.max_requests:
                return False
            hits.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = RateLimiter(config.RATE_LIMIT_PER_MINUTE)
trusted_rate_limiter = RateLimiter(config.TRUSTED_RATE_LIMIT_PER_MINUTE)


def client_ip(request: Request) -> str:
    # Behind a proxy (Render, Nginx), run uvicorn with --proxy-headers so this
    # is the customer's IP, not the proxy's.
    return request.client.host if request.client else "unknown"


def has_valid_api_key(request: Request) -> bool:
    expected = config.API_KEY
    if not expected:
        return False
    return secrets.compare_digest(request.headers.get("X-API-Key", ""), expected)


def enforce_rate_limit(request: Request) -> None:
    # Your own server (valid API key) gets one shared, larger limit, because
    # every customer it forwards arrives from the same IP address.
    if has_valid_api_key(request):
        allowed = trusted_rate_limiter.allow("trusted-server")
    else:
        allowed = rate_limiter.allow(client_ip(request))
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a minute and try again.",
        )


def require_api_key(request: Request) -> None:
    if not config.API_KEY:
        return  # API key check is off when API_KEY is not set.
    if not has_valid_api_key(request):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
