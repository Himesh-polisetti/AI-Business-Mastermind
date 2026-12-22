
import asyncio
import hashlib
import json
import time

from pathlib import Path
from pypdf import PdfReader

from backend.app.core.config import get_settings
from backend.app.services.rag import RAGService

# ==========================================
# CONFIGURATION
# ==========================================

KNOWLEDGE_BASE = Path(get_settings().rag_knowledge_base_dir)

MANIFEST = KNOWLEDGE_BASE / "ingestion_manifest.json"
ERROR_LOG = KNOWLEDGE_BASE / "ingestion_errors.txt"

PAGES_PER_BATCH = 5

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def file_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(65536), b""
        ):
            digest.update(block)

    return digest.hexdigest()

def load_manifest():
    if MANIFEST.exists():
        return json.loads(
            MANIFEST.read_text(encoding="utf-8")
        )

    return {}

def save_manifest(manifest):
    temporary = MANIFEST.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    temporary.replace(MANIFEST)

# ==========================================
# PDF INGESTION
# ==========================================

async def ingest_pdf(service, path, digest):

    relative_path = path.relative_to(KNOWLEDGE_BASE)

    reader = PdfReader(str(path))

    if reader.is_encrypted:
        if not reader.decrypt(""):
            raise ValueError("Password-protected PDF")

    total_pages = len(reader.pages)

    pdf_metadata = reader.metadata or {}

    title = str(
        pdf_metadata.get("/Title") or path.stem
    )

    author = str(
        pdf_metadata.get("/Author") or ""
    )

    category = relative_path.parts[0]

    subcategory = "/".join(
        relative_path.parts[1:-1]
    )

    total_chunks = 0
    empty_pages = 0

    for start in range(
        0, total_pages, PAGES_PER_BATCH
    ):

        end = min(
            start + PAGES_PER_BATCH,
            total_pages
        )

        for page_index in range(start, end):

            page = reader.pages[page_index]

            text = page.extract_text() or ""

            text = " ".join(text.split())

            if not text:
                empty_pages += 1
                continue

            page_number = page_index + 1

            source = (
                f"{relative_path.as_posix()}"
                f"#page={page_number}"
            )

            metadata = {
                "document_id": digest,
                "filename": path.name,
                "title": title,
                "author": author,
                "category": category,
                "subcategory": subcategory,
                "relative_path": relative_path.as_posix(),
                "page_number": page_number,
                "total_pages": total_pages
            }

            result = await service.ingest_text(
                text,
                source=source,
                metadata=metadata
            )

            total_chunks += result["chunks_ingested"]

        print(
            f"  Pages processed: {end}/{total_pages}"
            f" | Chunks: {total_chunks}",
            flush=True
        )

    if total_chunks == 0:
        raise ValueError(
            "No extractable text. OCR may be required."
        )

    return {
        "filename": path.name,
        "relative_path": relative_path.as_posix(),
        "pages": total_pages,
        "empty_pages": empty_pages,
        "chunks": total_chunks,
        "status": "completed"
    }

# ==========================================
# MAIN INGESTION PIPELINE
# ==========================================

async def main():

    if not KNOWLEDGE_BASE.is_dir():
        raise FileNotFoundError(
            f"Folder not found: {KNOWLEDGE_BASE}"
        )

    service = RAGService()

    manifest = load_manifest()

    pdf_files = sorted(
        path for path in KNOWLEDGE_BASE.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".pdf"
    )

    print("=" * 60)
    print("AI BUSINESS MASTERMIND")
    print("KNOWLEDGE BASE PDF INGESTION")
    print("=" * 60)

    print(f"Knowledge base: {KNOWLEDGE_BASE}")
    print(f"Pinecone index: {service.collection}")
    print(
        f"Namespace: "
        f"{service.settings.pinecone_namespace}"
    )
    print(f"PDF files found: {len(pdf_files)}")

    if not pdf_files:
        print("No PDF files found.")
        return

    # Verify embedding model and Pinecone index.
    from backend.app.services.llm import OllamaService

    print("\nChecking Ollama and Pinecone...")

    vectors = await OllamaService().embed(
        ["Knowledge base connection test"]
    )

    dimension = len(vectors[0])

    index = await asyncio.to_thread(
        service._index,
        dimension
    )

    print(f"Embedding dimensions: {dimension}")
    print("Connection check successful.")

    stats = await asyncio.to_thread(
        index.describe_index_stats
    )

    print(f"Existing index statistics:\n{stats}")

    downloaded = 0
    skipped = 0
    failed = 0
    total_chunks = 0

    errors = []

    started = time.perf_counter()

    for number, path in enumerate(
        pdf_files, start=1
    ):

        print(
            f"\n[{number}/{len(pdf_files)}] "
            f"{path.name}"
        )

        try:
            digest = file_hash(path)

            if digest in manifest:
                print(
                    "  Already indexed or duplicate. "
                    "Skipping."
                )
                skipped += 1
                continue

            result = await ingest_pdf(
                service,
                path,
                digest
            )

            manifest[digest] = result

            save_manifest(manifest)

            downloaded += 1
            total_chunks += result["chunks"]

            print(
                f"  SUCCESS: "
                f"{result['chunks']} chunks indexed"
            )

            if result["empty_pages"]:
                print(
                    f"  WARNING: "
                    f"{result['empty_pages']} pages "
                    "contained no extractable text."
                )

        except Exception as error:

            failed += 1

            message = (
                f"{path}\n"
                f"{type(error).__name__}: {error}\n"
            )

            errors.append(message)

            ERROR_LOG.write_text(
                "\n".join(errors),
                encoding="utf-8"
            )

            print(f"  FAILED: {error}")

    elapsed = time.perf_counter() - started

    ERROR_LOG.write_text(
        "\n".join(errors),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)

    print(f"Total PDFs found : {len(pdf_files)}")
    print(f"PDFs indexed     : {downloaded}")
    print(f"PDFs skipped     : {skipped}")
    print(f"PDFs failed      : {failed}")
    print(f"Chunks indexed   : {total_chunks}")
    print(f"Elapsed minutes  : {elapsed / 60:.2f}")

    print(f"\nManifest: {MANIFEST}")
    print(f"Error log: {ERROR_LOG}")

    stats = await asyncio.to_thread(
        index.describe_index_stats
    )

    print(f"\nFinal Pinecone statistics:\n{stats}")

if __name__ == "__main__":
    asyncio.run(main())