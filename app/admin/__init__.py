"""Staff dashboard at /admin: sourcing requests, support cases, email handoffs, feedback."""

from app.admin.auth import warn_if_misconfigured
from app.admin.routes import admin_security_headers, router

__all__ = ["admin_security_headers", "router", "warn_if_misconfigured"]
