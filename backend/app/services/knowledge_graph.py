"""Lightweight embedded Graph RAG service persisted in SQLite (no separate graph DB)."""

from __future__ import annotations

import logging
import re
import sqlite3
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

from backend.app.core.config import get_settings
from backend.app.services.bm25 import tokenize


log = logging.getLogger("abm.kg")


# Domain lexicon tuned for business strategy, MSME/Indian ecosystem, fisheries, agri & food processing.
ENTITY_CATALOG: dict[str, str] = {
    # Indian schemes & ecosystem
    "msme": "ecosystem",
    "udyam": "scheme",
    "pmegp": "scheme",
    "cgtmse": "scheme",
    "mudra": "scheme",
    "pm mudra": "scheme",
    "startup india": "scheme",
    "stand-up india": "scheme",
    "dpiit": "organization",
    "sidbi": "organization",
    "nabard": "organization",
    "fssai": "regulator",
    "gst": "regulation",
    "kvIc": "organization",
    "kvic": "organization",
    "sfac": "organization",
    "pmfme": "scheme",
    "pmmsy": "scheme",
    "apeda": "organization",
    "mpeda": "organization",
    "bis": "regulator",
    "zed": "scheme",
    "gem": "market",
    # Business concepts & frameworks
    "swot analysis": "concept",
    "swot": "concept",
    "porter's five forces": "concept",
    "business model canvas": "concept",
    "value proposition": "concept",
    "market segmentation": "concept",
    "customer acquisition": "concept",
    "customer retention": "concept",
    "competitive advantage": "concept",
    "demand forecasting": "concept",
    "feasibility study": "concept",
    "risk management": "concept",
    "supply chain": "concept",
    "cold chain": "infrastructure",
    "working capital": "metric",
    "cash flow": "metric",
    "break-even": "metric",
    "break even": "metric",
    "roi": "metric",
    "profit margin": "metric",
    "unit economics": "metric",
    "gross margin": "metric",
    "pricing strategy": "concept",
    "digital marketing": "concept",
    "seo": "concept",
    "social media marketing": "concept",
    "e-commerce": "market",
    "wholesale market": "market",
    "retail market": "market",
    "supplier selection": "concept",
    "procurement": "concept",
    "quality management": "concept",
    "inventory management": "concept",
    "record keeping": "concept",
    "credit guarantee": "scheme",
    "collateral-free loan": "scheme",
    "subsidy": "scheme",
    "export promotion": "concept",
    # Industries & products
    "fisheries": "industry",
    "aquaculture": "industry",
    "composite fish farming": "product",
    "fish farming": "industry",
    "seafood": "product",
    "fish processing": "industry",
    "agriculture": "industry",
    "vermicompost": "product",
    "food processing": "industry",
    "dairy": "industry",
    "poultry": "industry",
    "organic farming": "industry",
    "packaging": "product",
    "storage": "infrastructure",
    "transportation": "infrastructure",
    "logistics": "industry",
    "ice plant": "infrastructure",
    "hatchery": "supplier",
    "fish feed": "supplier",
    "seed supplier": "supplier",
    "farmer producer organization": "organization",
    "fpo": "organization",
    "self help group": "organization",
    "shg": "organization",
    "cooperative": "organization",
    "ilo": "organization",
    "score": "organization",
    "distributors": "supplier",
    "wholesalers": "supplier",
    "retailers": "market",
    "competitors": "competitor",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;\n])\s+")
_RELATION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(supports?|subsidizes?|finances?|funds?|provides? credit|loans?)\b", re.I), "SUPPORTS"),
    (re.compile(r"\b(regulates?|requires?|compliance|licenses?|certifies?|standards?)\b", re.I), "REGULATES"),
    (re.compile(r"\b(supplies?|procures?|sources?|distributes?)\b", re.I), "SUPPLIES"),
    (re.compile(r"\b(competes?|rivals?|versus|vs\.?|alternatives?)\b", re.I), "COMPETES_WITH"),
    (re.compile(r"\b(mitigates?|reduces? risk|protects?|prevents?)\b", re.I), "MITIGATES"),
    (re.compile(r"\b(measures?|calculates?|tracks?|evaluates?|forecasts?)\b", re.I), "MEASURES"),
    (re.compile(r"\b(depends? on|requires?|needs?)\b", re.I), "DEPENDS_ON"),
    (re.compile(r"\b(part of|includes?|under|converges? with)\b", re.I), "PART_OF"),
]

# Precompile sorted phrases (longest first) for accurate matching.
_CATALOG_ITEMS = sorted(
    ((name.lower(), etype) for name, etype in ENTITY_CATALOG.items()),
    key=lambda kv: len(kv[0]),
    reverse=True,
)
_CATALOG_PATTERNS = [
    (name, etype, re.compile(r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])", re.I))
    for name, etype in _CATALOG_ITEMS
]


def extract_entities(text: str) -> list[tuple[str, str]]:
    """Extract normalized (entity_name, entity_type) pairs from text."""
    found: dict[str, str] = {}
    if not text:
        return []
    for name, etype, pattern in _CATALOG_PATTERNS:
        if name in found:
            continue
        if pattern.search(text):
            # Normalize aliases.
            canonical = "break-even" if name == "break even" else ("swot" if name == "swot analysis" else name)
            found[canonical] = etype
    return list(found.items())


def extract_relations(text: str, source: str) -> tuple[list[tuple[str, str]], list[tuple[str, str, str, str, str]]]:
    """Extract entities and typed directed relations from sentence co-occurrences.

    Returns (entities, relations) where each relation is:
    (src_entity, relation_type, dst_entity, source, evidence_snippet)
    """
    entities_map: dict[str, str] = {}
    relations: list[tuple[str, str, str, str, str]] = []
    seen_edges: set[tuple[str, str, str]] = set()

    for sentence in _SENTENCE_SPLIT_RE.split(text or ""):
        snippet = " ".join(sentence.split())[:260]
        if len(snippet) < 20:
            continue
        ents = extract_entities(snippet)
        if not ents:
            continue
        for name, etype in ents:
            entities_map[name] = etype
        if len(ents) < 2:
            continue
        rel_type = "RELATED_TO"
        for pattern, label in _RELATION_PATTERNS:
            if pattern.search(snippet):
                rel_type = label
                break
        # Limit quadratic blowup on long enumerations.
        capped = ents[:6]
        for i in range(len(capped)):
            for j in range(i + 1, len(capped)):
                src_name, dst_name = capped[i][0], capped[j][0]
                if src_name == dst_name:
                    continue
                edge_key = (src_name, rel_type, dst_name)
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)
                relations.append((src_name, rel_type, dst_name, source, snippet))

    return list(entities_map.items()), relations


class KnowledgeGraphStore:
    """Lightweight SQLite-backed entity-relationship graph with bounded BFS retrieval."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            settings = get_settings()
            default_path = Path(__file__).resolve().parents[3] / "storage" / "rag_index.sqlite"
            db_path = getattr(settings, "rag_local_index_path", default_path)
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def initialize(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS kg_entities (
                    entity_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    entity_type TEXT NOT NULL,
                    mention_count INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS kg_relations (
                    relation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    src_name TEXT NOT NULL,
                    rel_type TEXT NOT NULL,
                    dst_name TEXT NOT NULL,
                    source TEXT NOT NULL,
                    evidence TEXT NOT NULL,
                    weight INTEGER NOT NULL DEFAULT 1,
                    UNIQUE(src_name, rel_type, dst_name, source)
                );

                CREATE INDEX IF NOT EXISTS ix_kg_rel_src ON kg_relations(src_name);
                CREATE INDEX IF NOT EXISTS ix_kg_rel_dst ON kg_relations(dst_name);
                CREATE INDEX IF NOT EXISTS ix_kg_rel_type ON kg_relations(rel_type);
                """
            )
            conn.commit()

    def exists(self) -> bool:
        return self.db_path.is_file() and self.db_path.stat().st_size > 0

    def add_document_graph(
        self,
        *,
        entities: list[tuple[str, str]],
        relations: list[tuple[str, str, str, str, str]],
    ) -> tuple[int, int]:
        if not entities and not relations:
            return (0, 0)
        self.initialize()
        with self._connect() as conn:
            ent_counts = Counter(entities)
            for (name, etype), count in ent_counts.items():
                conn.execute(
                    """
                    INSERT INTO kg_entities (name, entity_type, mention_count)
                    VALUES (?, ?, ?)
                    ON CONFLICT(name) DO UPDATE SET
                        mention_count = mention_count + excluded.mention_count
                    """,
                    (name, etype, count),
                )
            for src_name, rel_type, dst_name, source, evidence in relations:
                conn.execute(
                    """
                    INSERT INTO kg_relations (src_name, rel_type, dst_name, source, evidence, weight)
                    VALUES (?, ?, ?, ?, ?, 1)
                    ON CONFLICT(src_name, rel_type, dst_name, source) DO UPDATE SET
                        weight = weight + 1
                    """,
                    (src_name, rel_type, dst_name, source, evidence),
                )
            conn.commit()
        return (len(ent_counts), len(relations))

    def search(
        self,
        query: str,
        *,
        max_hops: int | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve connected entity relationships matching the query via bounded BFS."""
        if not self.exists():
            return []
        s = get_settings()
        hops_limit = max(1, min(3, max_hops or s.rag_graph_max_hops))
        result_limit = max(1, min(20, limit or s.rag_graph_max_results))

        seed_entities = [name for name, _ in extract_entities(query)]
        if not seed_entities:
            # Fuzzy fallback: match tokens directly against stored entity names.
            tokens = [t for t in tokenize(query, drop_stopwords=True) if len(t) >= 3][:6]
            if not tokens:
                return []
            try:
                with self._connect() as conn:
                    placeholders = " OR ".join("name LIKE ?" for _ in tokens)
                    rows = conn.execute(
                        f"SELECT name FROM kg_entities WHERE {placeholders} ORDER BY mention_count DESC LIMIT 6",
                        [f"%{t}%" for t in tokens],
                    ).fetchall()
                    seed_entities = [r["name"] for r in rows]
            except sqlite3.OperationalError:
                return []
        if not seed_entities:
            return []

        visited: set[str] = set(seed_entities)
        queue: deque[tuple[str, int]] = deque((e, 0) for e in seed_entities)
        collected: list[dict[str, Any]] = []
        seen_triples: set[tuple[str, str, str]] = set()
        adjacency: dict[str, list[dict[str, Any]]] = defaultdict(list)

        try:
            with self._connect() as conn:
                while queue and len(collected) < result_limit * 3:
                    current, depth = queue.popleft()
                    if depth >= hops_limit:
                        continue
                    rows = conn.execute(
                        """
                        SELECT src_name, rel_type, dst_name, source, evidence, weight
                        FROM kg_relations
                        WHERE src_name = ? OR dst_name = ?
                        ORDER BY
                            CASE rel_type WHEN 'RELATED_TO' THEN 1 ELSE 0 END ASC,
                            weight DESC
                        LIMIT 12
                        """,
                        (current, current),
                    ).fetchall()
                    for row in rows:
                        src, rel, dst = row["src_name"], row["rel_type"], row["dst_name"]
                        triple = (src, rel, dst)
                        if triple not in seen_triples:
                            seen_triples.add(triple)
                            score = round((1.0 / (depth + 1)) * (1.2 if rel != "RELATED_TO" else 0.85), 4)
                            edge_obj = {
                                "src": src,
                                "relation": rel,
                                "dst": dst,
                                "source": row["source"],
                                "evidence": row["evidence"],
                                "weight": int(row["weight"]),
                                "hop": depth + 1,
                                "score": score,
                            }
                            collected.append(edge_obj)
                            adjacency[src].append(edge_obj)
                        neighbor = dst if src == current else src
                        if neighbor not in visited and depth + 1 < hops_limit:
                            visited.add(neighbor)
                            queue.append((neighbor, depth + 1))
        except sqlite3.OperationalError as exc:
            log.warning("Graph RAG query failed: %s", exc)
            return []

        collected.sort(key=lambda e: (e["score"], e["weight"]), reverse=True)
        top_edges = collected[:result_limit]

        results: list[dict[str, Any]] = []
        for edge in top_edges:
            summary = f"{edge['src']} —[{edge['relation']}]→ {edge['dst']}: {edge['evidence']}"
            results.append(
                {
                    "text": summary,
                    "source": edge["source"],
                    "score": edge["score"],
                    "retrieval_method": "graph_rag",
                    "metadata": {
                        "src": edge["src"],
                        "relation": edge["relation"],
                        "dst": edge["dst"],
                        "hop": edge["hop"],
                        "weight": edge["weight"],
                    },
                }
            )
        return results

    def stats(self) -> dict[str, Any]:
        if not self.exists():
            return {"indexed": False, "entities": 0, "relations": 0}
        try:
            with self._connect() as conn:
                entities = conn.execute("SELECT COUNT(*) FROM kg_entities").fetchone()[0]
                relations = conn.execute("SELECT COUNT(*) FROM kg_relations").fetchone()[0]
                return {"indexed": relations > 0, "entities": int(entities), "relations": int(relations)}
        except sqlite3.Error:
            return {"indexed": False, "entities": 0, "relations": 0}
