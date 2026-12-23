"""Advanced RAG service: cached Pinecone dense search + BM25 Hybrid RRF + Graph RAG + selective Agentic RAG."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any

from pinecone import Pinecone
from pypdf import PdfReader

from backend.app.core.cache import caches, make_cache_key
from backend.app.reliability.budget import reserve
from backend.app.reliability.retrieval import rank_candidates, relevant_concepts, tokens, source_family
from backend.app.core.config import get_settings
from backend.app.core.telemetry import get_telemetry
from backend.app.services.bm25 import BM25IndexStore, bm25_rank_texts
from backend.app.services.knowledge_graph import KnowledgeGraphStore, extract_entities
from backend.app.services.llm import OllamaService
from backend.app.services.rag_selector import select_rag_strategy, StrategyMode


log = logging.getLogger("abm.rag")

# Cache Pinecone index handles by (api_key_hash, index_name, dimension) to avoid
# redundant describe_index() control-plane HTTP calls on every query.
_index_cache: dict[tuple[str, str, int], Any] = {}
_index_cache_lock = threading.Lock()


def clear_pinecone_index_cache() -> None:
    with _index_cache_lock:
        _index_cache.clear()


def _normalize_text_key(text: str) -> str:
    return " ".join((text or "").lower().split())


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[list[dict[str, Any]], float]],
    *,
    rrf_k: int = 60,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Fuse multiple ranked result lists using weighted Reciprocal Rank Fusion (RRF)."""
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    scores: dict[tuple[str, str], float] = {}
    methods: dict[tuple[str, str], set[str]] = {}

    for items, weight in ranked_lists:
        if weight <= 0 or not items:
            continue
        lane_seen = set()
        rank = 0
        for item in items:
            source = str(item.get("source", "unknown"))
            text = str(item.get("text", ""))
            if not text.strip():
                continue
            dedup_key = (source, _normalize_text_key(text))
            if dedup_key in lane_seen:
                continue
            lane_seen.add(dedup_key)
            rank += 1
            contrib = weight / (rrf_k + rank)
            scores[dedup_key] = scores.get(dedup_key, 0.0) + contrib
            methods.setdefault(dedup_key, set()).update(str(item.get("retrieval_method", "dense")).split("+"))
            if dedup_key not in merged:
                merged[dedup_key] = dict(item)
            else:
                existing_meta = dict(merged[dedup_key].get("metadata") or {})
                new_meta = dict(item.get("metadata") or {})
                merged[dedup_key]["metadata"] = {**new_meta, **existing_meta}
            if "pinecone_dense" in str(item.get("retrieval_method", "")).split("+"):
                merged[dedup_key]["dense_score"] = item.get("dense_score", item.get("score"))


    fused: list[dict[str, Any]] = []
    for key, rrf_score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
        entry = merged[key]
        used_methods = sorted(methods.get(key, set()))
        entry["rrf_score"] = round(rrf_score, 6)
        entry["retrieval_method"] = "+".join(used_methods) if len(used_methods) > 1 else used_methods[0]
        entry["metadata"] = {
            **(entry.get("metadata") or {}),
            "retrieval_methods": used_methods,
            "rrf_score": entry["rrf_score"],
        }
        fused.append(entry)
        if len(fused) >= limit:
            break
    return fused


def _evaluate_sufficiency(query: str, hits: list[dict[str, Any]], target_k: int) -> tuple[bool, list[str]]:
    """Fast deterministic sufficiency check for selective Agentic RAG.

    Returns (is_sufficient, missing_terms).
    """
    q_terms = tokens(query)
    passages = [h for h in hits if h.get("source_type") != "knowledge_graph"]
    ranked = rank_candidates(query, passages, max(target_k, 2), concepts=relevant_concepts(query))
    usable = [h for h in ranked if not h.get("weak_relevance")]
    corpus = tokens(" ".join(str(h.get("text", "")) for h in usable))
    missing = sorted(q_terms - corpus)
    coverage = len(q_terms & corpus) / max(1, len(q_terms))
    families = {source_family(h) for h in usable}
    # Two relevant independent sources or several relevant passages. Graph hints
    # alone must not prematurely stop a passage search.
    enough = len({_normalize_text_key(str(h.get("text", ""))) for h in usable}) >= min(2, target_k) and (
        coverage >= .65 or (len(families) >= 2 and coverage >= .50)
        or (len(usable) >= 3 and not q_terms))
    return enough, missing[:5]


def _refine_query(original_query: str, missing_terms: list[str], hits: list[dict[str, Any]]) -> str:
    """Build a focused follow-up query targeting missing terms and discovered entities."""
    additions: list[str] = list(missing_terms[:3])
    # Add relevant domain entity mentioned in top hit if missing from query.
    orig_lower = original_query.lower()
    if hits:
        for ent_name, _ in extract_entities(str(hits[0].get("text", ""))[:800]):
            if ent_name not in orig_lower and ent_name not in additions:
                additions.append(ent_name)
                if len(additions) >= 4:
                    break
    if not additions:
        # Broaden business context without repeating exact same query string.
        return f"{original_query} strategy framework best practices"
    return f"{original_query} {' '.join(additions)}".strip()


class RAGService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.collection = self.settings.pinecone_index
        self._bm25 = BM25IndexStore(getattr(self.settings, "rag_local_index_path", None))
        self._kg = KnowledgeGraphStore(getattr(self.settings, "rag_local_index_path", None))

    def _setting(self, name: str, default: Any) -> Any:
        return getattr(self.settings, name, default)

    def _index(self, dimension: int):
        api_key = self.settings.pinecone_api_key
        if not api_key:
            raise ValueError("Set PINECONE_API_KEY in .env.")
        key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
        cache_key = (key_hash, self.collection, dimension)
        with _index_cache_lock:
            cached = _index_cache.get(cache_key)
        if cached is not None:
            return cached
        client = Pinecone(api_key=api_key)
        info = client.describe_index(self.collection)
        if info.dimension != dimension or info.metric != "cosine":
            raise ValueError(f"Pinecone index must use cosine and dimension {dimension}.")
        index = client.Index(host=info.host)
        with _index_cache_lock:
            _index_cache[cache_key] = index
        return index

    @staticmethod
    def read_file(path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        if suffix in {".txt", ".md"}:
            return path.read_text(encoding="utf-8", errors="ignore")
        raise ValueError("Supported document formats are PDF, TXT and Markdown.")

    def split_text(self, text: str) -> list[str]:
        size = self.settings.rag_chunk_size
        overlap = min(self.settings.rag_chunk_overlap, size // 2)
        clean = " ".join(text.split())
        if not clean:
            return []
        chunks: list[str] = []
        start = 0
        while start < len(clean):
            end = min(start + size, len(clean))
            if end < len(clean):
                boundary = clean.rfind(" ", start, end)
                if boundary > start + size // 2:
                    end = boundary
            chunks.append(clean[start:end].strip())
            if end >= len(clean):
                break
            start = max(end - overlap, start + 1)
        return chunks

    async def ingest_text(self, text: str, *, source: str, metadata: dict | None = None) -> dict:
        chunks = self.split_text(text)
        if not chunks:
            raise ValueError("The document contains no extractable text.")
        vectors = await OllamaService().embed(chunks,input_type="passage",)
        if len(vectors) != len(chunks):
            raise ValueError("Embedding count mismatch.")
        index = await asyncio.to_thread(self._index, len(vectors[0]))
        records = []
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            if len(vector) != len(vectors[0]):
                raise ValueError("Inconsistent embedding dimensions.")
            key = hashlib.sha256(f"{source}\0{i}\0{chunk}".encode()).hexdigest()
            records.append(
                {
                    "id": key,
                    "values": vector,
                    "metadata": {
                        "text": chunk,
                        "source": source,
                        "chunk_index": i,
                        "extra_json": json.dumps(metadata or {}, ensure_ascii=False),
                    },
                }
            )
        for start in range(0, len(records), 50):
            await asyncio.to_thread(
                index.upsert,
                vectors=records[start : start + 50],
                namespace=self.settings.pinecone_namespace,
            )
        return {"source": source, "chunks_ingested": len(records), "collection": self.collection}

    async def _dense_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        reserve("pinecone")
        telemetry = get_telemetry()
        min_score = float(self._setting("rag_min_score", 0.28))
        vector = (await OllamaService().embed([query]))[0]
        started = time.perf_counter()
        index = await asyncio.to_thread(self._index, len(vector))
        result = await asyncio.to_thread(
            index.query,
            vector=vector,
            top_k=top_k,
            include_metadata=True,
            namespace=self.settings.pinecone_namespace,
        )
        if telemetry is not None:
            telemetry.record_stage(
                "pinecone_retrieval",
                (time.perf_counter() - started) * 1000.0,
                top_k=top_k,
                matches=len(result.matches),
            )
        log.info("pinecone.query.completed index=%s namespace=%s matches=%d", self.collection, self.settings.pinecone_namespace, len(result.matches))
        hits: list[dict[str, Any]] = []
        for match in result.matches:
            payload = match.metadata or {}
            text = str(payload.get("text") or "").strip()
            if match.score < min_score or not text:
                continue
            try:
                extra = json.loads(payload.get("extra_json", "{}"))
            except (TypeError, ValueError):
                extra = {}
            hits.append(
                {
                    "text": text,
                    "source": payload.get("source", "unknown"),
                    "score": round(float(match.score), 4),
                    "retrieval_method": "pinecone_dense",
                    "source_type": "knowledge_base",
                    "metadata": {**extra, "chunk_index": payload.get("chunk_index")},
                }
            )
        log.info("pinecone.query.accepted count=%d min_score=%s", len(hits), min_score)
        return hits

    async def _bm25_search(self, query: str, top_k: int, dense_candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        telemetry = get_telemetry()
        started = time.perf_counter()
        hits: list[dict[str, Any]] = []
        used_backend = "none"

        if self._bm25.exists():
            hits = await asyncio.to_thread(self._bm25.search, query, top_k)
            used_backend = "fts5"

        # Graceful fallback: if local FTS5 index is empty/not built yet, perform pure-Python
        # BM25 lexical rescoring over dense Pinecone candidates so hybrid fusion always works.
        if not hits and dense_candidates:
            used_backend = "memory_rerank"
            ranked = bm25_rank_texts(query, dense_candidates)
            for idx, score in ranked[:top_k]:
                if score <= 0:
                    continue
                item = dict(dense_candidates[idx])
                item["score"] = round(score, 4)
                item["retrieval_method"] = "bm25_rerank"
                hits.append(item)

        if telemetry is not None:
            telemetry.record_stage(
                "bm25_retrieval",
                (time.perf_counter() - started) * 1000.0,
                backend=used_backend,
                count=len(hits),
            )
        return hits

    async def _graph_search(self, query: str, limit: int) -> list[dict[str, Any]]:
        telemetry = get_telemetry()
        started = time.perf_counter()
        hits = await asyncio.to_thread(self._kg.search, query, limit=limit)
        for item in hits:
            item["source_type"] = "knowledge_graph"
        if telemetry is not None:
            telemetry.record_stage(
                "graph_retrieval",
                (time.perf_counter() - started) * 1000.0,
                count=len(hits),
            )
        return hits

    async def _hybrid_once(self, query: str, limit: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Execute dense Pinecone + sparse BM25 in parallel (bounded) and fuse with RRF."""
        hybrid_enabled = bool(self._setting("rag_hybrid_enabled", False))
        candidate_k = max(limit, min(15, limit * 2)) if hybrid_enabled else limit
        dense_weight = float(self._setting("rag_dense_weight", 0.6))
        bm25_weight = float(self._setting("rag_bm25_weight", 0.4))
        rrf_k = int(self._setting("rag_rrf_k", 60))

        dense_error: str | None = None
        dense_hits: list[dict[str, Any]] = []
        sparse_task = asyncio.create_task(self._bm25_search(query, candidate_k, [])) if hybrid_enabled else None
        try:
            dense_hits = await self._dense_search(query, candidate_k)
        except asyncio.CancelledError:
            if sparse_task is not None:
                sparse_task.cancel()
                await asyncio.gather(sparse_task, return_exceptions=True)
            raise
        except Exception as exc:
            dense_error = type(exc).__name__
            log.warning("Pinecone dense search failed (%s); falling back to BM25 if available", type(exc).__name__)

        if not hybrid_enabled:
            if dense_error and not dense_hits:
                raise RuntimeError(f"Pinecone retrieval failed: {dense_error}")
            return dense_hits[:limit], {"dense_count": len(dense_hits), "bm25_count": 0, "dense_error": dense_error}

        sparse_error = None
        try:
            bm25_hits = await sparse_task
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            sparse_error = type(exc).__name__
            bm25_hits = []
            log.warning("Local sparse search failed (%s); preserving dense candidates", sparse_error)
        if not bm25_hits and dense_hits and not sparse_error:
            try:
                bm25_hits = await self._bm25_search(query, candidate_k, dense_hits)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                sparse_error = type(exc).__name__
                bm25_hits = []
        if not dense_hits and not bm25_hits:
            if dense_error or sparse_error:
                raise RuntimeError(f"Knowledge retrieval failed: {dense_error or sparse_error}")
            return [], {"dense_count": 0, "bm25_count": 0, "dense_error": dense_error}

        # Normalize dense hits to include source_type consistently.
        fused = reciprocal_rank_fusion(
            [(dense_hits, dense_weight), (bm25_hits, bm25_weight)],
            rrf_k=rrf_k,
            limit=len(dense_hits)+len(bm25_hits),
        )
        fused = rank_candidates(query, fused, limit, concepts=relevant_concepts(query),
                                required_methods=("pinecone_dense", "bm25_fts5"))
        return fused, {
            "dense_count": len(dense_hits),
            "bm25_count": len(bm25_hits),
            "fused_count": len(fused),
            "dense_error": dense_error,
            "sparse_error": sparse_error,
        }

    async def search(self, query: str, limit: int | None = None) -> list[dict]:
        """Backward-compatible search entry point using Hybrid RAG when enabled."""
        top_k = limit or self.settings.rag_top_k
        hybrid_enabled = bool(self._setting("rag_hybrid_enabled", False))
        if not hybrid_enabled:
            return await self._dense_search(query, top_k)

        cache_enabled = bool(self._setting("cache_enabled", False))
        telemetry = get_telemetry()
        cache_key = make_cache_key("rag_hybrid_v2", self.collection, self.settings.pinecone_namespace, query.strip().lower(), top_k)
        if cache_enabled:
            cached = caches.rag.get(cache_key)
            if cached is not None:
                if telemetry is not None:
                    telemetry.record_cache("rag", True)
                return [dict(item) for item in cached]
            if telemetry is not None:
                telemetry.record_cache("rag", False)

        results, meta = await self._hybrid_once(query, top_k)
        if cache_enabled and results and not (meta.get("dense_error") or meta.get("sparse_error")):
            caches.rag.set(cache_key, results)
        return results

    async def search_adaptive(
        self,
        query: str,
        *,
        complexity: str = "moderate",
        limit: int | None = None,
        requested_mode: StrategyMode = "hybrid",
    ) -> dict[str, Any]:
        """Execute the router-selected RAG mode, constrained by available indexes."""
        top_k = limit or self.settings.rag_top_k
        telemetry = get_telemetry()
        started = time.perf_counter()

        has_graph = self._kg.exists() and (self._kg.stats().get("relations", 0) > 0)
        selection = select_rag_strategy(query, complexity=complexity, has_graph_index=has_graph, requested_mode=requested_mode)

        if telemetry is not None:
            telemetry.rag_strategy = selection.strategy
        if requested_mode == "graph" and not selection.use_graph:
            return {"items":[], "strategy":"graph", "reason":"Graph index unavailable", "iterations":0, "queries":[], "graph_hits":0, "elapsed_ms":0, "errors":["Graph index unavailable"]}

        cache_enabled = bool(self._setting("cache_enabled", False))
        cache_key = make_cache_key(
            "rag_adaptive_v2",
            selection.strategy,
            self.collection,
            self.settings.pinecone_namespace,
            query.strip().lower(),
            top_k,
        )
        if cache_enabled:
            cached = caches.rag.get(cache_key)
            if cached is not None:
                if telemetry is not None:
                    telemetry.record_cache("rag", True)
                    telemetry.rag_iterations = int(cached.get("iterations", 1))
                return cached
            if telemetry is not None:
                telemetry.record_cache("rag", False)

        if selection.strategy == "vector":
            items = await self._dense_search(query, top_k)
            return {"items":items, "strategy":"vector", "reason":selection.reason, "iterations":1,
                    "queries":[query], "graph_hits":0, "elapsed_ms":round((time.perf_counter()-started)*1000,2), "errors":[]}
        all_items: list[dict[str, Any]] = []
        seen_keys: dict[tuple[str, str, Any], int] = {}
        queries_run: list[str] = []
        errors: list[str] = []

        def _append_unique(items: list[dict[str, Any]]) -> int:
            added = 0
            for item in items:
                key = (str(item.get("source", "")), _normalize_text_key(str(item.get("text", ""))), item.get("source_type"))
                if not key[1]:
                    continue
                if key in seen_keys:
                    idx = seen_keys[key]
                    previous = all_items[idx]
                    # Keep true method provenance across refinements; do not mix graph and passage.
                    if previous.get("source_type") == item.get("source_type"):
                        combined = rank_candidates(query, [previous, item], 1, concepts=relevant_concepts(query))
                        if combined: all_items[idx] = combined[0]
                    continue
                seen_keys[key] = len(all_items)
                all_items.append(item)
                added += 1
            return added

        max_iterations = int(self._setting("rag_agentic_max_iterations", 2)) if selection.use_agentic else 1
        max_iterations = max(1, min(3, max_iterations))
        current_query = query.strip()
        iterations = 0
        graph_count = 0

        # Run Graph RAG once when selected (bounded BFS, fast local SQLite).
        if selection.use_graph:
            graph_limit = int(self._setting("rag_graph_max_results", 6))
            try:
                graph_hits = await self._graph_search(current_query, limit=graph_limit)
                graph_count = _append_unique(graph_hits)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                errors.append(f"Graph lookup degraded: {type(exc).__name__}")

        # Run Hybrid RAG (and selective Agentic refinement loop if justified).
        if selection.use_hybrid or selection.strategy == "agentic_vector":
            while iterations < max_iterations:
                if current_query.lower() in {q.lower() for q in queries_run}:
                    break
                queries_run.append(current_query)
                iterations += 1
                try:
                    if selection.strategy == "agentic_vector":
                        batch = await self._dense_search(current_query, top_k)
                        meta = {}
                    else:
                        batch, meta = await self._hybrid_once(current_query, top_k)
                    if meta.get("dense_error"):
                        errors.append(f"Dense vector search degraded: {meta['dense_error']}")
                    if meta.get("sparse_error"):
                        errors.append(f"Sparse search degraded: {meta['sparse_error']}")
                    _append_unique(batch)
                except Exception as exc:
                    errors.append(type(exc).__name__)
                    break

                if not selection.use_agentic or iterations >= max_iterations:
                    break

                sufficient, missing = _evaluate_sufficiency(query, all_items, top_k)
                if sufficient:
                    log.info("agentic_rag stopped early at iter=%d (sufficient evidence)", iterations)
                    break
                next_query = _refine_query(query, missing, all_items)
                if next_query.lower() == current_query.lower():
                    break
                current_query = next_query

        # Rank passages ahead of overly broad graph items while preserving top graph context.
        graph_items = [i for i in all_items if i.get("source_type") == "knowledge_graph"]
        passage_items = [i for i in all_items if i.get("source_type") != "knowledge_graph"]
        concepts = relevant_concepts(query)
        passage_items = rank_candidates(query, passage_items, top_k, concepts=concepts,
            required_methods=("pinecone_dense", "bm25_fts5") if selection.use_hybrid else ())
        graph_items = rank_candidates(query, graph_items, min(3, top_k), concepts=concepts)
        # Keep graph hints separately ranked; they are not dense passages.
        final_items = passage_items + (graph_items if selection.use_graph else [])
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        if telemetry is not None:
            telemetry.rag_iterations = iterations
            telemetry.record_stage(
                "rag_total",
                elapsed_ms,
                strategy=selection.strategy,
                iterations=iterations,
                results=len(final_items),
                graph_hits=graph_count,
            )
            if selection.use_agentic:
                telemetry.record_stage("agentic_rag", elapsed_ms, iterations=iterations)

        log.info(
            "rag.adaptive strategy=%s iterations=%d graph_hits=%d results=%d elapsed_ms=%.1f",
            selection.strategy,
            iterations,
            graph_count,
            len(final_items),
            elapsed_ms,
        )

        response = {
            "items": final_items,
            "strategy": selection.strategy,
            "reason": selection.reason,
            "iterations": iterations,
            "queries": queries_run,
            "graph_hits": graph_count,
            "elapsed_ms": round(elapsed_ms, 2),
            "errors": errors,
        }
        if cache_enabled and final_items and not errors:
            caches.rag.set(cache_key, response)
        return response

    def local_index_stats(self) -> dict[str, Any]:
        return {
            "bm25": self._bm25.stats(),
            "graph": self._kg.stats(),
        }
