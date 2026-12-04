"""Staff login for the /admin dashboard.

One shared password (ADMIN_PASSWORD, at least 12 characters). After login the
browser holds a signed session cookie:

    <expires>.<nonce>.<signature>     signature = HMAC-SHA256(key, "<expires>.<nonce>")

The signing key is derived from ADMIN_PASSWORD with PBKDF2, so changing the
password logs everyone out and a stolen cookie cannot be used to guess the
password quickly. Forms carry a CSRF token (HMAC of the session nonce), and the
cookie is HttpOnly + SameSite=Strict (+ Secure over HTTPS).
"""

import hashlib
import hmac
import logging
import secrets
import time
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import quote, urlsplit

from fastapi import HTTPException, Request, Response

from app import config
from app.security import RateLimiter, client_ip

logger = logging.getLogger("ab_store.admin")

COOKIE_NAME = "ab_admin"
SESSION_SECONDS = 12 * 60 * 60
LOGIN_PATH = "/admin/login"

# Wrong passwords per client IP per minute before login is refused.
login_limiter = RateLimiter(5)


def dashboard_enabled() -> bool:
    return len(config.ADMIN_PASSWORD) >= config.ADMIN_PASSWORD_MIN_LENGTH


def warn_if_misconfigured() -> None:
    """Called at startup: a too-short password silently disabling the dashboard would confuse staff."""
    if config.ADMIN_PASSWORD and not dashboard_enabled():
        logger.error("ADMIN_PASSWORD is shorter than %d characters: the /admin dashboard is disabled",
                     config.ADMIN_PASSWORD_MIN_LENGTH)


@lru_cache(maxsize=4)
def _signing_key(password: str) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), b"ab-store-admin-session-v1", 200_000)


def _key() -> bytes:
    return _signing_key(config.ADMIN_PASSWORD)


def _sign(message: str) -> str:
    return hmac.new(_key(), message.encode(), hashlib.sha256).hexdigest()


def password_matches(candidate: str) -> bool:
    # Compare digests so the comparison time does not depend on the password length.
    expected = hashlib.sha256(config.ADMIN_PASSWORD.encode()).digest()
    given = hashlib.sha256(candidate.strip().encode()).digest()
    return dashboard_enabled() and hmac.compare_digest(expected, given)


@dataclass(frozen=True)
class AdminSession:
    nonce: str
    expires: int

    @property
    def csrf_token(self) -> str:
        return _sign(f"csrf:{self.nonce}")


def new_session_cookie(now: float | None = None) -> str:
    expires = int((time.time() if now is None else now) + SESSION_SECONDS)
    nonce = secrets.token_urlsafe(16)
    payload = f"{expires}.{nonce}"
    return f"{payload}.{_sign(payload)}"


def read_session(cookie: str | None, now: float | None = None) -> AdminSession | None:
    if not cookie or not dashboard_enabled():
        return None
    try:
        expires_text, nonce, signature = cookie.split(".")
        expires = int(expires_text)
    except ValueError:
        return None
    if not hmac.compare_digest(_sign(f"{expires_text}.{nonce}"), signature):
        return None
    if expires < (time.time() if now is None else now):
        return None
    return AdminSession(nonce=nonce, expires=expires)


def is_https(request: Request) -> bool:
    # Railway terminates TLS; uvicorn runs with --proxy-headers so the scheme is the original one.
    return request.url.scheme == "https"


def set_session_cookie(response: Response, request: Request) -> None:
    response.set_cookie(
        COOKIE_NAME, new_session_cookie(), max_age=SESSION_SECONDS, path="/admin",
        httponly=True, samesite="strict", secure=is_https(request),
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(COOKIE_NAME, path="/admin")


def safe_next(target: str | None) -> str:
    """Only allow redirects back into the dashboard (no open redirects)."""
    if target and target.startswith("/admin") and not target.startswith("//") and "\\" not in target:
        return target
    return "/admin"


def require_dashboard() -> None:
    """Dependency: the dashboard does not exist unless ADMIN_PASSWORD is set."""
    if not dashboard_enabled():
        raise HTTPException(status_code=404)


def require_admin(request: Request) -> AdminSession:
    """Dependency for dashboard pages: logged-in staff only, others go to the login page."""
    require_dashboard()
    session = read_session(request.cookies.get(COOKIE_NAME))
    if session is None:
        target = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        raise HTTPException(status_code=303, headers={"Location": f"{LOGIN_PATH}?next={quote(target)}"})
    return session


def check_same_origin(request: Request) -> None:
    """Browsers send Origin on form posts; reject posts that come from another site."""
    origin = request.headers.get("origin")
    if origin and origin != "null":
        parts = urlsplit(origin)
        hosts = {request.headers.get("host", ""), request.headers.get("x-forwarded-host", "")}
        if parts.netloc not in hosts:
            raise HTTPException(status_code=403, detail="Cross-site request refused")


def verify_csrf(request: Request, session: AdminSession, token: str) -> None:
    check_same_origin(request)
    if not hmac.compare_digest(session.csrf_token, token or ""):
        raise HTTPException(status_code=403, detail="Form expired. Go back, reload the page and try again.")


def login_allowed(request: Request) -> bool:
    return login_limiter.allow(client_ip(request))
