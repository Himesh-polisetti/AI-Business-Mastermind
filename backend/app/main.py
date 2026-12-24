"""FastAPI application entrypoint with lifespan management, security headers, and opt-in LangSmith."""

from __future__ import annotations
from pathlib import Path
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes.chat import router as chat_router
from backend.app.api.routes.database_health import router as database_health_router
from backend.app.api.routes.health import router as health_router
from backend.app.core.config import get_settings
from backend.app.core.logging_config import configure_logging
from backend.app.services.llm import close_ollama_client
from backend.app.services.research import close_research_client
from backend.app.reliability.security import AdmissionLimiter


settings = get_settings()
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend_dist"
log = configure_logging()
limiter = AdmissionLimiter(settings.request_rate_limit)


# Optional LangSmith tracing: enabled ONLY when explicitly opted in AND API key is configured.
if settings.langsmith_tracing and settings.langsmith_api_key:
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    log.info("LangSmith tracing enabled for project=%s", settings.langsmith_project)
else:
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    log.info(
        "Starting %s v%s (env=%s, provider=%s, primary=%s, secondary=%s, keep_alive=%s, single_model=%s)",
        settings.app_name,
        settings.app_version,
        settings.app_env,
        settings.llm_provider,
        settings.cloudflare_model if settings.llm_provider == "cloudflare" else settings.groq_model if settings.llm_provider == "groq" else settings.ollama_primary_model,
        settings.ollama_secondary_model if settings.llm_provider == "ollama" else None,
        settings.ollama_keep_alive,
        settings.ollama_single_model_mode or settings.llm_provider != "ollama",
    )
    yield
    await close_ollama_client()
    await close_research_client()
    log.info("Shutdown complete.")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "AI business intelligence platform: local Ollama LLM, persistent MySQL memory, "
        "Hybrid/Graph/Agentic RAG (Pinecone + SQLite FTS5 BM25 + KG), Tavily research, "
        "LangGraph agents, and real-time SSE streaming."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "Authorization"],
)

for router in (health_router, database_health_router, chat_router):
    app.include_router(router, prefix=settings.api_v1_prefix)


@app.get("/", tags=["root"])
async def root():
    index_file = FRONTEND_DIR / "index.html"

    if index_file.is_file():
        return FileResponse(index_file)

    return {
        "message": f"Welcome to {settings.app_name} API",
        "version": settings.app_version,
        "docs": "/docs",
        "health": f"{settings.api_v1_prefix}/health",
        "health_details": f"{settings.api_v1_prefix}/health/details",
        "stream": f"{settings.api_v1_prefix}/chat/stream",
    }


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    length = request.headers.get("content-length")
    if length:
        try:
            if int(length) < 0 or int(length) > settings.max_request_bytes:
                return JSONResponse({"detail":"Request too large"}, status_code=413)
        except ValueError:
            return JSONResponse({"detail":"Invalid content length"}, status_code=400)
    if settings.app_env.lower() == "production" and request.method == "POST":
        # Do not trust X-Forwarded-For directly; deployment must configure trusted proxies.
        key = request.client.host if request.client else "unknown"
        if not limiter.allow(key):
            return JSONResponse({"detail":"Too many requests"}, status_code=429, headers={"Retry-After":"60"})
    # Block cross-site state-changing requests for cookie-based local sessions.
    if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("sec-fetch-site") == "cross-site":
        return JSONResponse({"detail": "Cross-site request blocked"}, status_code=403)
    try:
        response = await call_next(request)
    except Exception:
        logging.getLogger("abm.http").exception("Unhandled server exception on %s %s", request.method, request.url.path)
        return JSONResponse({"detail": "Internal server error"}, status_code=500)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response

# Serve compiled React frontend assets
if (FRONTEND_DIR / "assets").is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=FRONTEND_DIR / "assets"),
        name="frontend-assets",
    )
