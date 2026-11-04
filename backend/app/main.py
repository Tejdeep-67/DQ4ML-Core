"""DQ4ML-Core REST API.

Run:  uvicorn app.main:app --reload --port 8000   (from the backend/ folder)
Docs: http://localhost:8000/docs
"""
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from dq4ml.errors import DQError
from dq4ml.service import Service
from dq4ml.store import Store

from .api import datasets, experiments, history, system
from .core.config import Settings
from .core.logging import setup_logging


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    log = setup_logging(settings.log_level)
    app = FastAPI(
        title="DQ4ML-Core API",
        version="1.0.0",
        description="Controlled data quality corruption, remediation and evaluation for tabular machine learning.",
    )
    store = Store(settings.db_url(), settings.data_dir)
    app.state.service = Service(store, engine_name="server", samples_dir=settings.samples_dir)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=False,
                       allow_methods=["GET", "POST", "PUT", "DELETE"], allow_headers=["Content-Type", "X-Workspace-Id"])

    @app.exception_handler(DQError)
    async def dq_error(_: Request, exc: DQError):
        return JSONResponse(status_code=exc.status, content={"error": exc.to_dict()})

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        details = [{"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"error": {"code": "validation_failed",
                                                               "message": "The request is not valid.", "details": details}})

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception):
        log.exception("Unhandled error")
        return JSONResponse(status_code=500, content={"error": {"code": "internal_error",
                                                               "message": "Something went wrong on the server. The error was logged."}})

    for r in (system.router, datasets.router, experiments.router, history.router):
        app.include_router(r)
    return app


app = create_app()
