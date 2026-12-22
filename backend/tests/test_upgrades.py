"""Comprehensive tests for upgrades: telemetry, caching, hybrid routing, advanced RAG, and SSE."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from backend.app.agents import nodes, router
from backend.app.agents.task_plan import Plan, repair_plan_dependencies, validate_plan
from backend.app.api.routes import chat
from backend.app.core.cache import TTLCache
from backend.app.core.logging_config import redact_secrets
from backend.app.core.telemetry import RequestTelemetry, bind_telemetry, reset_telemetry, track_stage
from backend.app.services.bm25 import BM25IndexStore, bm25_rank_texts, build_fts_query
from backend.app.services.knowledge_graph import KnowledgeGraphStore, extract_entities, extract_relations
from backend.app.services.rag import (
    RAGService,
    _evaluate_sufficiency,
    _refine_query,
    reciprocal_rank_fusion,
)
from backend.app.services.rag_selector import select_rag_strategy


# ============================================================
# TELEMETRY, CACHING & LOG REDACTION
# ============================================================

def test_telemetry_tracks_stages_models_and_cache():
    tel = RequestTelemetry(trace_id="test123")
    tok = bind_telemetry(tel)
    try:
        with track_stage("router"):
            time.sleep(0.005)
        tel.record_ollama_call(model="m1", purpose="router", elapsed_ms=10.0, load_ms=5.0, eval_tokens=12)
        tel.record_ollama_call(model="m2", purpose="synthesis", elapsed_ms=25.0, eval_tokens=60)
        tel.record_cache("rag", True)
        tel.record_cache("rag", False)
    finally:
        reset_telemetry(tok)
    s = tel.summary()
    assert s["trace_id"] == "test123"
    assert s["stages_ms"]["router"] >= 1.0
    assert s["model_switches"] == 1
    assert s["cache_hits"] == {"rag": 1}
    assert s["cache_misses"] == {"rag": 1}
    assert len(s["ollama_calls"]) == 2


def test_ttl_cache_eviction_and_expiry():
    c = TTLCache(max_entries=2, ttl_seconds=60)
    c.set("a", 1)
    c.set("b", 2)
    assert c.get("a") == 1  # a becomes most recently used
    c.set("c", 3)  # evicts b
    assert c.get("b") is None
    assert c.get("a") == 1
    assert c.get("c") == 3
    c.set("temp", 9, ttl_seconds=0)  # clamped to 1s
    assert c.get("temp") == 9


def test_secret_redaction():
    msg = 'Calling api_key="sk-1234567890abcdef" with Bearer eyJhbGciOiJIUzI1NiJ9.payload'
    clean = redact_secrets(msg)
    assert "sk-1234567890abcdef" not in clean
    assert "eyJhbGciOiJIUzI1NiJ9" not in clean
    assert "[REDACTED]" in clean


# ============================================================
# HYBRID ROUTING & JSON RECOVERY
# ============================================================

def test_router_json_repair_handles_fences_and_aliases():
    raw = 'Sure! Here is the JSON:\n```json\n{"route":"chat","agents":[],"response":"Hello!","search_queries":["x"]}\n```'
    dec = router.parse_and_repair_decision(raw, "hi")
    assert dec.route == "direct"
    assert dec.agents == []
    assert dec.search_queries == []
    assert dec.response == ""

    raw_missing_agents = '{"route":"agent","request":"find fish markets","search_queries":["Vizag fish market"]}'
    with pytest.raises(ValueError):
        router.parse_and_repair_decision(raw_missing_agents, "fallback")


def test_router_error_fallback_is_honest(monkeypatch):
    monkeypatch.setattr(router.OllamaService, "generate", AsyncMock(side_effect=RuntimeError("Ollama down")))
    res = asyncio.run(router.route({"question": "Evaluate niche agricultural cold chain unit economics in Andhra"}))
    assert res["route"] == "fallback"
    assert res["routing_method"] == "error_fallback"
    assert res["errors"] and "not performed" in res["errors"][0].lower()


def test_planner_dependency_repair():
    raw = [
        {"id": "m1", "agent": "market", "task": "demand", "depends_on": ["missing"]},
        {"id": "o1", "agent": "opportunity", "task": "compare", "depends_on": []},
    ]
    repaired = repair_plan_dependencies(raw)
    validated = validate_plan(Plan.model_validate({"tasks": repaired}), ["market", "opportunity"])
    assert validated[0]["depends_on"] == []
    assert validated[1]["depends_on"] == ["m1"]


# ============================================================
# HYBRID, GRAPH & AGENTIC RAG
# ============================================================

def test_bm25_fts5_and_memory_fallback(tmp_path: Path):
    db_file = tmp_path / "test_rag.sqlite"
    store = BM25IndexStore(db_file)
    written = store.upsert_document_chunks(
        doc_hash="h1",
        relative_path="09_indian_business_ecosystem/msme.pdf",
        filename="msme.pdf",
        category="09_indian_business_ecosystem",
        total_pages=2,
        pages_indexed=2,
        chunks=[
            {"source": "msme.pdf#page=1", "page_number": 1, "chunk_index": 0, "text": "CGTMSE provides collateral-free credit guarantee loans for MSME enterprises."},
            {"source": "msme.pdf#page=2", "page_number": 2, "chunk_index": 0, "text": "Cold chain logistics reduce spoilage in composite fish farming and seafood retail."},
        ],
    )
    assert written == 2
    assert "cgtmse" in build_fts_query("CGTMSE credit guarantee for MSME").lower()
    hits = store.search("CGTMSE collateral-free loan", limit=3)
    assert hits and "msme.pdf#page=1" in hits[0]["source"]

    mem_ranked = bm25_rank_texts("cold chain fish", [{"text": "MSME loan"}, {"text": "cold chain fish storage"}])
    assert mem_ranked[0][0] == 1


def test_rrf_fusion_and_deduplication():
    dense = [
        {"text": "MSME loan guarantee", "source": "a#1", "score": 0.85, "retrieval_method": "pinecone_dense"},
        {"text": "Cold chain storage", "source": "b#1", "score": 0.72, "retrieval_method": "pinecone_dense"},
    ]
    bm25 = [
        {"text": "CGTMSE scheme details", "source": "c#1", "score": 0.90, "retrieval_method": "bm25_fts5"},
        {"text": "MSME loan guarantee", "source": "a#1", "score": 0.80, "retrieval_method": "bm25_fts5"},
    ]
    fused = reciprocal_rank_fusion([(dense, 0.6), (bm25, 0.4)], rrf_k=60, limit=3)
    assert fused[0]["source"] == "a#1"  # boosted by appearing in both dense & BM25
    assert "bm25_fts5+pinecone_dense" == fused[0]["retrieval_method"]
    assert len(fused) == 3


def test_knowledge_graph_extraction_and_bfs(tmp_path: Path):
    text = "CGTMSE supports MSME units with collateral-free loans. Cold chain logistics reduce seafood spoilage in aquaculture."
    ents, rels = extract_relations(text, "guide.pdf#page=4")
    ent_names = {e[0] for e in ents}
    assert "cgtmse" in ent_names and "msme" in ent_names and "cold chain" in ent_names
    assert any(r[1] == "SUPPORTS" for r in rels)

    kg = KnowledgeGraphStore(tmp_path / "kg.sqlite")
    kg.add_document_graph(entities=ents, relations=rels)
    results = kg.search("How does CGTMSE support MSME?", max_hops=2, limit=5)
    assert results and results[0]["retrieval_method"] == "graph_rag"
    assert results[0]["source"] == "guide.pdf#page=4"


def test_rag_strategy_selector():
    assert select_rag_strategy("How to price a bakery product?").strategy == "hybrid"
    assert select_rag_strategy("How does CGTMSE support MSME credit guarantee?", requested_mode="graph").use_graph is True
    complex_sel = select_rag_strategy(
        "Compare aquaculture cold chain risks and MSME subsidy schemes for a feasibility study",
        complexity="complex", requested_mode="agentic_hybrid_graph",
    )
    assert complex_sel.use_agentic is True and complex_sel.use_graph is True
    assert complex_sel.strategy == "agentic_hybrid_graph"


def test_agentic_sufficiency_and_refinement():
    weak_hits = [{"text": "General business greeting", "source": "a#1", "score": 0.35}]
    sufficient, missing = _evaluate_sufficiency("MSME cold chain subsidy", weak_hits, 3)
    assert sufficient is False
    assert "msme" in missing
    refined = _refine_query("MSME cold chain subsidy", missing, weak_hits)
    assert "msme" in refined.lower()


def test_real_local_rag_index_smoke():
    """Verify the prebuilt 55-PDF SQLite FTS5 + Knowledge Graph index is live and searchable."""
    svc = RAGService()
    stats = svc.local_index_stats()
    if not stats["bm25"]["indexed"]:
        pytest.skip("Local index not built yet")
    assert stats["bm25"]["documents"] >= 50
    assert stats["bm25"]["chunks"] > 1000
    assert stats["graph"]["relations"] > 50
    bm25_hits = svc._bm25.search("CGTMSE MSME credit guarantee", limit=3)
    assert len(bm25_hits) >= 1
    kg_hits = svc._kg.search("MSME CGTMSE", limit=3)
    assert len(kg_hits) >= 1


# ============================================================
# SSE STREAMING ENDPOINT & MULTI-AGENT FLOW
# ============================================================

def test_sse_stream_endpoint_direct_and_headers(client, monkeypatch):
    async def fake_stream(state, stream_mode="updates"):
        from backend.app.core.telemetry import emit_event
        await emit_event("agent", {"agent": "strategy", "task_id": "t1", "status": "completed", "elapsed_ms": 12.3})
        await emit_event("sources", {"sources": [{"type": "knowledge_base", "title": "msme.pdf#page=1"}]})
        await emit_event("token", {"delta": "Hello "})
        await emit_event("token", {"delta": "founder!"})
        yield {"quick_answer": {"final_answer": "Hello founder!", "route": "direct", "complexity": "simple", "routing_method": "deterministic", "sources": [{"type": "knowledge_base", "title": "msme.pdf#page=1"}]}}

    monkeypatch.setattr(chat.business_graph, "astream", fake_stream)
    resp = client.post("/api/v1/chat/stream", json={"question": "hello"})
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    body = resp.text
    assert "event: token" in body
    assert "event: agent" in body
    assert "event: sources" in body
    assert "event: done" in body
    assert "Hello founder!" in body


def test_health_details_endpoint(client, monkeypatch):
    monkeypatch.setattr(
        "backend.app.api.routes.health.OllamaService.health",
        AsyncMock(return_value={"reachable": True, "models": ["qwen3.5:2b-q4_K_M"], "loaded_models": []}),
    )
    resp = client.get("/api/v1/health/details")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ollama"]["reachable"] is True
    assert "local_indexes" in data["rag"]
    assert "cache" in data
