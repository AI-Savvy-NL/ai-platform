from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import make_asgi_app

from apps.api.routes import chat, search, feedback
from libs.utils.logging import configure_logging
from libs.utils.settings import get_settings

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("api.startup", env=settings.default_llm_provider)
    yield
    logger.info("api.shutdown")


app = FastAPI(title="AI Platform API", version="0.1.0", lifespan=lifespan)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

app.include_router(chat.router, prefix="/v1/chat", tags=["chat"])
app.include_router(search.router, prefix="/v1/search", tags=["search"])
app.include_router(feedback.router, prefix="/v1/feedback", tags=["feedback"])

# Prometheus metrics endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
