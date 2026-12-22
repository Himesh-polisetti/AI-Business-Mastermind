"""Mocked end-to-end regression: one LLM decision, three bounded market tasks."""
import asyncio
import json
from unittest.mock import AsyncMock
from backend.app.agents import router, nodes
from backend.app.agents.graph import business_graph

def test_market_only_pipeline(monkeypatch):
    generate = AsyncMock(side_effect=[
        {"content":json.dumps({"route":"agent","request":"Analyze shrimp weather, competition and demand in Vizag",
            "agents":["market"],"search_queries":["Vizag shrimp weather","Vizag shrimp competition","Vizag shrimp demand"]})},
        {"content":"Preliminary weather, competition and demand evidence. [E01]"},
        {"content": '{"passes":true,"feedback":""}'},
    ])
    web = AsyncMock(return_value=[{"content":"Mock evidence", "url":"https://example.org/research"}])
    monkeypatch.setattr(router.OllamaService,"generate",generate)
    monkeypatch.setattr(nodes.ResearchService,"search",web)
    monkeypatch.setattr(nodes.RAGService,"search",AsyncMock(side_effect=AssertionError("Unexpected RAG")))
    r = asyncio.run(business_graph.ainvoke({"question":"analyse", "context":"user: Analyze shrimp weather, competition and demand in Vizag"}))
    assert r["route"] == "agent"
    assert len(r["plan"]) == 3
    assert 3 <= web.await_count <= 6
    assert 2 <= generate.await_count <= 5
    assert r["final_answer"] and r["quality_status"] in ("checks_passed","partial")
