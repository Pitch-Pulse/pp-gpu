"""App factory shared by every model server."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse

from pp_gpu.common.auth import require_model_key
from pp_gpu.common.engine import Engine, merged_info
from pp_gpu.common.errors import error_body, install_error_handlers
from pp_gpu.common.scheduler import Scheduler
from pp_gpu.common.settings import Settings

log = logging.getLogger("pp_gpu")


def create_app(*, title: str, settings: Settings, engines: list[Engine], routers: list[APIRouter]):
    """Build a server around engines and their API routers.

    Routers declare their own auth and readiness dependencies. The scheduler is shared:
    every engine on this server goes through one queue (one GPU, one inference at a time).
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.scheduler.start()
        loader = asyncio.create_task(_load_engines(app))
        try:
            yield
        finally:
            loader.cancel()
            await app.state.scheduler.stop()

    app = FastAPI(title=title, version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.engines = engines
    app.state.ready = False
    app.state.load_error = None
    app.state.scheduler = Scheduler(settings.batch_queue_limit, settings.retry_after_s)

    install_error_handlers(app)
    _install_access_log(app)

    @app.get("/healthz", tags=["common"])
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz", tags=["common"])
    async def readyz(request: Request) -> Response:
        if request.app.state.ready:
            return JSONResponse({"status": "ok"})
        retry = str(settings.retry_after_s)
        message = "model is loading"
        if request.app.state.load_error:
            message = f"model failed to load: {request.app.state.load_error}"
        return JSONResponse(
            error_body("loading", message, retryable=True),
            status_code=503,
            headers={"Retry-After": retry},
        )

    @app.get("/v1/info", tags=["common"], dependencies=[Depends(require_model_key)])
    async def info() -> dict:
        return merged_info(engines)

    for router in routers:
        app.include_router(router)
    return app


async def _load_engines(app: FastAPI) -> None:
    try:
        for engine in app.state.engines:
            started = time.monotonic()
            await asyncio.to_thread(engine.load)
            await asyncio.to_thread(engine.warmup)
            log.info("engine %s ready in %.1fs", engine.engine, time.monotonic() - started)
        app.state.ready = True
    except Exception as exc:
        app.state.load_error = type(exc).__name__
        log.exception("engine load failed")


def _install_access_log(app: FastAPI) -> None:
    """Log only request id, path, status and timing. Never audio or text."""

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        started = time.monotonic()
        response = await call_next(request)
        log.info(
            "%s %s %s id=%s prio=%s %dms",
            request.method,
            request.url.path,
            response.status_code,
            request.headers.get("X-Request-Id", "-"),
            request.headers.get("X-Priority", "-"),
            round((time.monotonic() - started) * 1000),
        )
        return response
