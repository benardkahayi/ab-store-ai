"""Staff dashboard at /admin and staff JSON API at /api/admin: sourcing requests,
support cases, email handoffs, feedback."""

from app.admin.api import router as api_router
from app.admin.api import warn_if_admin_api_misconfigured
from app.admin.auth import warn_if_misconfigured
from app.admin.routes import admin_security_headers, router

__all__ = ["admin_security_headers", "api_router", "router", "warn_if_admin_api_misconfigured", "warn_if_misconfigured"]
