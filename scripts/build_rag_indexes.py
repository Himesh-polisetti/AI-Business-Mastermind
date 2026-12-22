"""Build incremental local SQLite FTS5 BM25 + Knowledge Graph indexes from existing PDFs.

Read-only with respect to knowledge_base/ PDFs and Pinecone vectors.
Never deletes, modifies, or re-ingests Pinecone data.

Usage:
    python -m scripts.build_rag_indexes
    python -m scripts.build_rag_indexes --max-pages 80
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
from pathlib import Path

from pypdf import PdfReader

from backend.app.core.config import get_settings
from backend.app.services.bm25 import BM25IndexStore
from backend.app.services.knowledge_graph import KnowledgeGraphStore, extract_relations


log = logging.getLogger("abm.build_rag")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def split_chunk(text: str, size: int, overlap: int) -> list[str]:
    clean = " ".join(text.split())
    if not clean:
        return []
    overlap = min(overlap, size // 2)
    out: list[str] = []
    start = 0
    while start < len(clean):
        end = min(start + size, len(clean))
        if end < len(clean):
            boundary = clean.rfind(" ", start, end)
            if boundary > start + size // 2:
                end = boundary
        piece = clean[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return out


def build_indexes(*, max_pages_per_pdf: int = 120, force: bool = False) -> dict:
    settings = get_settings()
    kb_dir = Path(settings.rag_knowledge_base_dir)
    if not kb_dir.is_dir():
        raise FileNotFoundError(f"Knowledge base folder not found: {kb_dir}")

    bm25 = BM25IndexStore(settings.rag_local_index_path)
    kg = KnowledgeGraphStore(settings.rag_local_index_path)
    bm25.initialize()
    kg.initialize()

    pdf_files = sorted(
        p for p in kb_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"
    )
    print(f"Knowledge base: {kb_dir}")
    print(f"Local index DB: {bm25.db_path}")
    print(f"PDF files found: {len(pdf_files)} (max {max_pages_per_pdf} pages/PDF)")

    started = time.perf_counter()
    indexed_docs = 0
    skipped_docs = 0
    failed_docs = 0
    total_chunks = 0
    total_relations = 0

    for idx, path in enumerate(pdf_files, start=1):
        rel = path.relative_to(kb_dir).as_posix()
        category = path.relative_to(kb_dir).parts[0]
        try:
            digest = file_hash(path)
            if not force and bm25.is_indexed(digest):
                skipped_docs += 1
                continue

            reader = PdfReader(str(path))
            if reader.is_encrypted and not reader.decrypt(""):
                raise ValueError("Password-protected PDF")

            total_pages = len(reader.pages)
            page_limit = total_pages if max_pages_per_pdf <= 0 else min(total_pages, max_pages_per_pdf)

            doc_chunks: list[dict] = []
            doc_entities: list[tuple[str, str]] = []
            doc_relations: list[tuple[str, str, str, str, str]] = []
            pages_with_text = 0

            for page_idx in range(page_limit):
                try:
                    raw = reader.pages[page_idx].extract_text() or ""
                except Exception:
                    continue
                cleaned = " ".join(raw.split())
                if len(cleaned) < 40:
                    continue
                pages_with_text += 1
                page_no = page_idx + 1
                source = f"{rel}#page={page_no}"
                for c_idx, chunk_text in enumerate(
                    split_chunk(cleaned, settings.rag_chunk_size, settings.rag_chunk_overlap)
                ):
                    doc_chunks.append(
                        {
                            "source": source,
                            "page_number": page_no,
                            "chunk_index": c_idx,
                            "text": chunk_text,
                        }
                    )
                ents, rels = extract_relations(cleaned, source)
                doc_entities.extend(ents)
                doc_relations.extend(rels)

            if not doc_chunks:
                bm25.upsert_document_chunks(
                    doc_hash=digest,
                    relative_path=rel,
                    filename=path.name,
                    category=category,
                    total_pages=total_pages,
                    pages_indexed=0,
                    chunks=[],
                    status="empty",
                )
                print(f"[{idx}/{len(pdf_files)}] SKIP (no text): {rel}")
                continue

            written = bm25.upsert_document_chunks(
                doc_hash=digest,
                relative_path=rel,
                filename=path.name,
                category=category,
                total_pages=total_pages,
                pages_indexed=pages_with_text,
                chunks=doc_chunks,
                status="completed",
            )
            _, rel_count = kg.add_document_graph(entities=doc_entities, relations=doc_relations)

            indexed_docs += 1
            total_chunks += written
            total_relations += rel_count
            print(
                f"[{idx}/{len(pdf_files)}] OK: {rel} "
                f"(pages {pages_with_text}/{total_pages}, chunks={written}, rels={rel_count})",
                flush=True,
            )
        except Exception as exc:
            failed_docs += 1
            print(f"[{idx}/{len(pdf_files)}] WARN: {rel} -> {type(exc).__name__}: {exc}", flush=True)

    elapsed = round(time.perf_counter() - started, 2)
    summary = {
        "pdfs_found": len(pdf_files),
        "pdfs_indexed": indexed_docs,
        "pdfs_skipped": skipped_docs,
        "pdfs_failed": failed_docs,
        "chunks_added": total_chunks,
        "relations_added": total_relations,
        "elapsed_seconds": elapsed,
        "bm25_stats": bm25.stats(),
        "graph_stats": kg.stats(),
    }
    print("\nSUMMARY:", summary, flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local BM25 FTS5 and Knowledge Graph indexes.")
    parser.add_argument(
        "--max-pages",
        type=int,
        default=120,
        help="Max pages to index per PDF (0 = all pages). Default: 120 for fast memory-safe builds.",
    )
    parser.add_argument("--force", action="store_true", help="Re-index PDFs even if already indexed.")
    args = parser.parse_args()
    build_indexes(max_pages_per_pdf=args.max_pages, force=args.force)


if __name__ == "__main__":
    main()
