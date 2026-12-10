"""FastAPI entrypoint for the Night Watch real-time fraud rule engine."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import dotenv
import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.compiler import GeminiRuleCompiler, RuleCompiler
from app.sequencer import SessionManager
from app.validation import RequestValidationError, parse_and_validate

dotenv.load_dotenv()

structlog.configure(
    processors=[
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
    logger_factory=structlog.PrintLoggerFactory(),
    cache_logger_on_first_use=True,
)


def create_app(compiler: RuleCompiler | None = None) -> FastAPI:
    """Build a FastAPI app backed by a fresh isolated SessionManager."""
    active_compiler: RuleCompiler = (
        compiler if compiler is not None else GeminiRuleCompiler()
    )
    manager = SessionManager(compiler=active_compiler)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await manager.close()

    application = FastAPI(
        title="Night Watch",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.manager = manager

    @application.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(status_code=200, content={"status": "ok"})

    @application.post("/decide")
    async def decide(request: Request) -> JSONResponse:
        body = await request.body()
        try:
            req = parse_and_validate(body, manager.get_session)
        except RequestValidationError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"error": exc.code},
            )
        status, resp = await manager.handle(req)
        return JSONResponse(status_code=status, content=resp)

    return application


app = create_app()
