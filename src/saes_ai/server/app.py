"""FastAPI standalone server for SAES-AI."""

from __future__ import annotations

import importlib
import logging
import os
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from saes_ai.server.config import get_chatbot_config
from saes_ai.server.routes import router as chat_router

logger = logging.getLogger("saes_ai.server")

_ANSI_RESET = "\033[0m"
_LEVEL_COLORS: dict[int, str] = {
    logging.DEBUG: "\033[38;5;208m",
    logging.WARNING: "\033[33m",
    logging.ERROR: "\033[31m",
    logging.CRITICAL: "\033[1;31m",
}


class _ColorFormatter(logging.Formatter):
    """Console formatter that colorizes log lines by severity level."""

    def __init__(self, fmt: str, datefmt: str | None = None, *, use_color: bool = True) -> None:
        super().__init__(fmt=fmt, datefmt=datefmt)
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        if not self.use_color:
            return formatted
        color = _LEVEL_COLORS.get(record.levelno)
        if not color:
            return formatted
        return f"{color}{formatted}{_ANSI_RESET}"


def _should_use_color() -> bool:
    if os.getenv("NO_COLOR"):
        return False
    if os.getenv("FORCE_COLOR") or os.getenv("CLICOLOR_FORCE"):
        return True
    return sys.stderr.isatty()


def configure_logging(level: str | None = None) -> None:
    """Configure structured console logging for the ``saes_ai`` package."""
    resolved = (level or os.getenv("SAES_AI_LOG_LEVEL") or "INFO").upper().strip()
    numeric_level = getattr(logging, resolved, logging.INFO)

    pkg_logger = logging.getLogger("saes_ai")
    pkg_logger.setLevel(numeric_level)
    if not pkg_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            _ColorFormatter(
                fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%H:%M:%S",
                use_color=_should_use_color(),
            )
        )
        pkg_logger.addHandler(handler)
    for h in pkg_logger.handlers:
        h.setLevel(numeric_level)
    pkg_logger.propagate = False


def _cors_origins() -> list[str]:
    raw = os.getenv("SAES_CORS_ORIGINS")
    if not raw or not raw.strip():
        return ["*"]
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins or ["*"]


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    ai_cfg = get_chatbot_config()
    if ai_cfg.multiuser_mode:
        if not (os.getenv("SAES_SESSION_SECRET") or "").strip():
            raise RuntimeError(
                "SAES_SESSION_SECRET must be set to a non-empty secret when SAES_MULTIUSER_MODE=true."
            )
    yield


def create_app() -> FastAPI:
    """Create and configure standalone SAES-AI FastAPI application."""
    from saes_ai._version import __version__

    configure_logging()

    app = FastAPI(
        title="SAES-AI REST API",
        description="Stochastic Algorithm Evaluation Suite - AI Intelligence & Conversational Assistant Server",
        version=__version__,
        lifespan=_lifespan,
    )

    try:
        sessions_mod = importlib.import_module("saes.server.sessions")
        session_mw = getattr(sessions_mod, "SessionMiddleware", None)
        rate_mw = getattr(sessions_mod, "RateLimitMiddleware", None)
        if session_mw is not None:
            app.add_middleware(session_mw)
        if rate_mw is not None:
            app.add_middleware(rate_mw, rpm_env_var="SAES_AI_RATE_LIMIT_RPM")
    except ImportError:
        logger.debug("saes.server.sessions unavailable; running without multi-user session middleware.")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def log_requests(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if not logger.isEnabledFor(logging.DEBUG):
            return await call_next(request)
        t0 = time.perf_counter()
        logger.debug("HTTP --> %s %s", request.method, request.url.path)
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            "HTTP <-- %s %s status=%d elapsed=%.1fms",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @app.get("/health")
    def health() -> dict[str, Any]:
        ai_cfg = get_chatbot_config()
        return {
            "status": "ok",
            "service": "saes-ai-api",
            "version": __version__,
            "chatbot_enabled": ai_cfg.enabled,
            "chatbot_mode": ai_cfg.mode,
            "multiuser_mode": ai_cfg.multiuser_mode,
        }

    app.include_router(chat_router)
    return app


app = create_app()


def main() -> None:
    """CLI entry point for running the standalone SAES-AI REST API server."""
    import uvicorn

    log_level = (os.getenv("SAES_AI_LOG_LEVEL") or "info").lower().strip()
    uvicorn.run("saes_ai.server.app:app", host="0.0.0.0", port=8070, reload=True, log_level=log_level)


if __name__ == "__main__":
    main()
