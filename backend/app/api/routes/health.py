from fastapi import APIRouter

from backend.app.core.cache import caches
from backend.app.core.config import get_settings
from backend.app.services.llm import OllamaService
from backend.app.services.rag import RAGService

router = APIRouter(tags=["health"])


@router.get("/health", summary="Check API health")
async def health_check() -> dict[str, str]:
    """Return a lightweight health status for the API service."""
    settings = get_settings()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
    }


@router.get("/health/details", summary="Check Ollama, RAG index, and cache health")
async def health_details() -> dict:
    """Return non-secret operational diagnostics for local services."""
    settings = get_settings()
    ollama_info = await OllamaService().health()
    rag_stats = RAGService().local_index_stats()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "ollama": ollama_info,
        "rag": {
            "hybrid_enabled": settings.rag_hybrid_enabled,
            "graph_enabled": settings.rag_graph_enabled,
            "agentic_enabled": settings.rag_agentic_enabled,
            "pinecone_configured": bool(settings.pinecone_api_key),
            "tavily_configured": bool(settings.tavily_api_key),
            "local_indexes": rag_stats,
        },
        "cache": caches.stats(),
        "langsmith_enabled": bool(settings.langsmith_tracing and settings.langsmith_api_key),
    }
