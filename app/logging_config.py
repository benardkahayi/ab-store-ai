"""Application logging: one readable line per event on stderr.

Docker (Phase 13) collects stderr, so no log files are written here.
Set LOG_LEVEL in .env (DEBUG, INFO, WARNING, ERROR); default INFO.
Never log customer names, phone numbers, emails or message text.
"""

import logging
import os

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging() -> None:
    level = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    # Configure only our "ab_store.*" loggers, so library and uvicorn logging is unchanged.
    app_logger = logging.getLogger("ab_store")
    app_logger.setLevel(level)
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        app_logger.addHandler(handler)
