"""Enforce availability and iteration limits for LLM-selected retrieval modes."""
from dataclasses import dataclass
from typing import Literal
from backend.app.core.config import get_settings

StrategyMode = Literal["vector", "hybrid", "graph", "hybrid+graph", "agentic_hybrid", "agentic_hybrid_graph", "agentic_vector"]

@dataclass(frozen=True)
class RAGSelection:
    strategy: StrategyMode
    use_hybrid: bool
    use_graph: bool
    use_agentic: bool
    reason: str

def select_rag_strategy(query: str, *, complexity: str = "moderate",
                        has_graph_index: bool = True,
                        requested_mode: StrategyMode = "hybrid") -> RAGSelection:
    s = get_settings()
    if requested_mode == "vector":
        return RAGSelection("vector", False, False, False, "Explicit dense retrieval.")
    if requested_mode == "agentic_vector":
        enabled = s.rag_agentic_enabled and s.rag_agentic_max_iterations > 1
        return RAGSelection("agentic_vector" if enabled else "vector", False, False, enabled,
                            "Bounded iterative dense Pinecone retrieval." if enabled else "Iterative retrieval disabled.")
    graph = requested_mode in ("graph", "hybrid+graph", "agentic_hybrid_graph") and s.rag_graph_enabled and has_graph_index
    agentic = requested_mode in ("agentic_hybrid", "agentic_hybrid_graph") and s.rag_agentic_enabled and s.rag_agentic_max_iterations > 1
    mode: StrategyMode = (
        "agentic_hybrid_graph" if graph and agentic else
        "agentic_hybrid" if agentic else
        ("graph" if requested_mode == "graph" else "hybrid+graph") if graph else "hybrid"
    )
    return RAGSelection(mode, mode != "graph", bool(graph), bool(agentic),
                        "LLM-selected " + requested_mode + ("; unavailable features disabled." if mode != requested_mode else "."))
