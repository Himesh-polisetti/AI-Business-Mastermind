"""Persistent SQLite FTS5 BM25 index + in-memory pure-Python BM25 fallback."""

from __future__ import annotations

import logging
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

from backend.app.core.config import get_settings


log = logging.getLogger("abm.bm25")

_TOKEN_RE = re.compile(r"[A-Za-z0-9₹%][A-Za-z0-9_.\-₹%]*")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
        "or", "our", "should", "that", "the", "this", "to", "what", "when",
        "where", "which", "who", "why", "will", "with", "would", "you", "your",
        "about", "into", "more", "some", "such", "than", "their", "them",
        "then", "there", "these", "they", "was", "were", "have", "has", "had",
    }
)


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    tokens = [tok.lower().strip("._-") for tok in _TOKEN_RE.findall(text or "")]
    if drop_stopwords:
        return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]
    return [t for t in tokens if len(t) > 1]


def build_fts_query(query: str, max_terms: int = 12) -> str:
    """Convert natural language query into a safe SQLite FTS5 OR query."""
    tokens = tokenize(query, drop_stopwords=True)
    if not tokens:
        tokens = tokenize(query, drop_stopwords=False)
    deduped = list(dict.fromkeys(tokens))[:max_terms]
    if not deduped:
        return ""
    escaped = []
    for term in deduped:
        clean = term.replace('"', "")
        if not clean:
            continue
        # Prefix match on longer terms improves recall for morphology/plurals.
        if len(clean) >= 5 and clean.isalnum():
            escaped.append(f'"{clean}"*')
        else:
            escaped.append(f'"{clean}"')
    return " OR ".join(escaped)


def bm25_rank_texts(
    query: str,
    documents: list[dict[str, Any]],
    *,
    text_key: str = "text",
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[int, float]]:
    """Pure-Python BM25 scoring over a candidate document list (fallback when FTS5 index absent)."""
    if not documents:
        return []
    q_terms = tokenize(query, drop_stopwords=True)
    if not q_terms:
        q_terms = tokenize(query, drop_stopwords=False)
    if not q_terms:
        return [(i, 0.0) for i in range(len(documents))]

    doc_tokens = [tokenize(str(d.get(text_key, "")), drop_stopwords=False) for d in documents]
    doc_lens = [len(toks) for toks in doc_tokens]
    avgdl = (sum(doc_lens) / len(doc_lens)) if doc_lens else 1.0
    if avgdl <= 0:
        avgdl = 1.0
    n_docs = len(documents)

    df: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for toks in doc_tokens:
        counts = Counter(toks)
        tfs.append(counts)
        for term in set(q_terms):
            if counts.get(term, 0) > 0:
                df[term] += 1

    scored: list[tuple[int, float]] = []
    for idx, counts in enumerate(tfs):
        dl = doc_lens[idx]
        score = 0.0
        for term in q_terms:
            tf = counts.get(term, 0)
            if tf <= 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        scored.append((idx, score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


class BM25IndexStore:
    """SQLite FTS5 store for persistent, zero-dependency sparse keyword retrieval."""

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
                CREATE TABLE IF NOT EXISTS index_manifest (
                    doc_hash TEXT PRIMARY KEY,
                    relative_path TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    category TEXT NOT NULL,
                    pages_indexed INTEGER NOT NULL,
                    chunks_indexed INTEGER NOT NULL,
                    total_pages INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_hash TEXT NOT NULL,
                    source TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    category TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    UNIQUE(source, chunk_index)
                );

                CREATE INDEX IF NOT EXISTS ix_chunks_doc_hash ON chunks(doc_hash);
                CREATE INDEX IF NOT EXISTS ix_chunks_category ON chunks(category);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    text,
                    source,
                    filename,
                    category,
                    content='chunks',
                    content_rowid='chunk_id',
                    tokenize='porter unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, text, source, filename, category)
                    VALUES (new.chunk_id, new.text, new.source, new.filename, new.category);
                END;

                CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, text, source, filename, category)
                    VALUES('delete', old.chunk_id, old.text, old.source, old.filename, old.category);
                END;
                """
            )
            conn.commit()

    def exists(self) -> bool:
        return self.db_path.is_file() and self.db_path.stat().st_size > 0

    def is_indexed(self, doc_hash: str) -> bool:
        if not self.exists():
            return False
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT status FROM index_manifest WHERE doc_hash = ?",
                    (doc_hash,),
                ).fetchone()
                return bool(row and row["status"] == "completed")
        except sqlite3.Error:
            return False

    def upsert_document_chunks(
        self,
        *,
        doc_hash: str,
        relative_path: str,
        filename: str,
        category: str,
        total_pages: int,
        pages_indexed: int,
        chunks: list[dict[str, Any]],
        status: str = "completed",
    ) -> int:
        self.initialize()
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_hash = ?", (doc_hash,))
            rows = [
                (
                    doc_hash,
                    c["source"],
                    filename,
                    category,
                    int(c["page_number"]),
                    int(c["chunk_index"]),
                    c["text"],
                )
                for c in chunks
            ]
            conn.executemany(
                """
                INSERT OR IGNORE INTO chunks
                    (doc_hash, source, filename, category, page_number, chunk_index, text)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.execute(
                """
                INSERT INTO index_manifest
                    (doc_hash, relative_path, filename, category, pages_indexed, chunks_indexed, total_pages, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_hash) DO UPDATE SET
                    relative_path=excluded.relative_path,
                    filename=excluded.filename,
                    category=excluded.category,
                    pages_indexed=excluded.pages_indexed,
                    chunks_indexed=excluded.chunks_indexed,
                    total_pages=excluded.total_pages,
                    status=excluded.status,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (doc_hash, relative_path, filename, category, pages_indexed, len(rows), total_pages, status),
            )
            conn.commit()
        return len(rows)

    def search(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        if not self.exists():
            return []
        fts_query = build_fts_query(query)
        if not fts_query:
            return []
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT
                        c.source,
                        c.filename,
                        c.category,
                        c.page_number,
                        c.chunk_index,
                        c.text,
                        bm25(chunks_fts, 2.0, 0.5, 0.8, 0.4) AS raw_bm25
                    FROM chunks_fts
                    JOIN chunks c ON c.chunk_id = chunks_fts.rowid
                    WHERE chunks_fts MATCH ?
                    ORDER BY raw_bm25 ASC
                    LIMIT ?
                    """,
                    (fts_query, max(1, min(limit, 50))),
                ).fetchall()
        except sqlite3.OperationalError as exc:
            log.warning("FTS5 query failed for %r: %s", query, exc)
            return []

        results: list[dict[str, Any]] = []
        for row in rows:
            # SQLite FTS5 bm25() returns negative scores where more negative = better match.
            raw = float(row["raw_bm25"] or 0.0)
            norm_score = round(1.0 / (1.0 + math.exp(raw / 4.0)), 4) if raw < 0 else round(max(0.0, 0.5 - raw * 0.1), 4)
            results.append(
                {
                    "text": row["text"],
                    "source": row["source"],
                    "score": norm_score,
                    "bm25_raw": round(raw, 4),
                    "retrieval_method": "bm25_fts5",
                    "metadata": {
                        "filename": row["filename"],
                        "category": row["category"],
                        "page_number": row["page_number"],
                        "chunk_index": row["chunk_index"],
                    },
                }
            )
        return results

    def stats(self) -> dict[str, Any]:
        if not self.exists():
            return {"indexed": False, "path": str(self.db_path), "documents": 0, "chunks": 0}
        try:
            with self._connect() as conn:
                docs = conn.execute("SELECT COUNT(*) FROM index_manifest WHERE status='completed'").fetchone()[0]
                chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
                return {
                    "indexed": chunks > 0,
                    "path": str(self.db_path),
                    "documents": int(docs),
                    "chunks": int(chunks),
                    "size_mb": round(self.db_path.stat().st_size / (1024 * 1024), 2),
                }
        except sqlite3.Error:
            return {"indexed": False, "path": str(self.db_path), "documents": 0, "chunks": 0}
