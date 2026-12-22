"""Evaluation benchmark for LLM-only Routing (accuracy + latency) and local RAG indexes."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from backend.app.agents.router import route
from backend.app.core.telemetry import RequestTelemetry, bind_telemetry, reset_telemetry
from backend.app.services.bm25 import BM25IndexStore
from backend.app.services.knowledge_graph import KnowledgeGraphStore
from backend.app.services.rag_selector import select_rag_strategy


ROUTING_CASES = [
    json.loads(line) for line in Path(__file__).with_name("routing_v12.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]


async def evaluate_routing(offline_only: bool = False) -> dict:
    results = []
    cases = ROUTING_CASES
    for case in cases:
        q, expected, agents = case["question"], case["expected"], case["agents"]
        state = {k: v for k, v in case.items() if k not in {"expected", "agents", "offline", "expected_memory_contains"}}
        tel = RequestTelemetry()
        tok = bind_telemetry(tel)
        start = time.perf_counter()
        try:
            r = await route(state)
        finally:
            reset_telemetry(tok)
        actual_agents = r.get("decision", {}).get("agents", [])
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        memory_checks = case.get("expected_memory_contains", {})
        memory_ok = all(str(v).lower() in str(r.get("business_memory", {}).get(k, "")).lower() for k, v in memory_checks.items())
        results.append(
            {
                "question": q,
                "expected": expected,
                "actual": r["route"],
                "method": r.get("routing_method"),
                "agents": actual_agents,
                "expected_agents": agents,
                "intent": r.get("intent"),
                "over_routed": sorted(set(actual_agents) - set(agents)),
                "missing_agents": sorted(set(agents) - set(actual_agents)),
                "memory_pass": memory_ok,
                "pass": r["route"] == expected and set(agents) == set(actual_agents) and memory_ok,
                "seconds": round(elapsed_ms / 1000.0, 3),
                "ms": elapsed_ms,
                "model_switches": tel.model_switches,
                "llm_calls": len(tel.ollama_calls),
            }
        )
    return {
        "passed": sum(x["pass"] for x in results),
        "total": len(results),
        "over_routed_cases": sum(bool(x["over_routed"]) for x in results),
        "total_seconds": round(sum(x["seconds"] for x in results), 3),
        "results": results,
    }


def evaluate_local_rag() -> dict:
    bm25 = BM25IndexStore()
    kg = KnowledgeGraphStore()
    b_stats = bm25.stats()
    g_stats = kg.stats()
    queries = [
        ("How to price a retail product?", "hybrid"),
        ("How does CGTMSE support MSME credit guarantee?", "graph"),
        ("Compare aquaculture cold chain risks and MSME subsidy schemes for a feasibility study", "agentic_hybrid_graph"),
    ]
    selector_checks = []
    for q, expected_cue in queries:
        sel = select_rag_strategy(
            q,
            complexity="complex" if "Compare" in q else "moderate",
            has_graph_index=g_stats.get("indexed", False),
            requested_mode=expected_cue,
        )
        effective_expected = expected_cue if g_stats.get("indexed", False) else expected_cue.replace("_graph", "") if expected_cue.startswith("agentic") else "hybrid"
        ok = effective_expected in sel.strategy
        selector_checks.append({"query": q, "strategy": sel.strategy, "expected_cue": expected_cue, "pass": ok})

    bm25_sample = bm25.search("CGTMSE MSME credit guarantee", limit=3) if b_stats.get("indexed") else []
    kg_sample = kg.search("MSME CGTMSE", limit=3) if g_stats.get("indexed") else []
    return {
        "bm25_stats": b_stats,
        "graph_stats": g_stats,
        "bm25_sample_hits": len(bm25_sample),
        "graph_sample_hits": len(kg_sample),
        "selector_passed": sum(c["pass"] for c in selector_checks),
        "selector_total": len(selector_checks),
        "selector_checks": selector_checks,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--routing-only", action="store_true", help="Skip local RAG index checks")
    parser.add_argument("--offline", action="store_true", help="Run mocked router-contract tests, not live model accuracy")
    args = parser.parse_args()
    if args.offline:
        import unittest
        from evaluations.test_llm_routing import RoutingContract
        result = await asyncio.to_thread(unittest.TextTestRunner(verbosity=2).run, unittest.defaultTestLoader.loadTestsFromTestCase(RoutingContract))
        if not result.wasSuccessful():
            raise SystemExit(1)
        return
    routing = await evaluate_routing()
    output = {"routing": routing}
    if not args.routing_only and not args.offline:
        output["rag"] = evaluate_local_rag()
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
