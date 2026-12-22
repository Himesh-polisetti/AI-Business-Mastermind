"""Local-only extraction and lightweight full-file retrieval for private uploads.

No shared RAG index, network search, embedding model, or paid API is used here.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from backend.app.services.bm25 import bm25_rank_texts

MAX_UPLOAD = 15 * 1024 * 1024
MAX_CHARS = 2_000_000
MAX_CHUNKS = 3500
MAX_FILES = 4
MAX_PAGES = 1000
MAX_SUMMARY_CHUNKS = 24
CHUNK_SIZE = 850
OVERLAP = 100
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED = IMAGE_TYPES | {".pdf", ".txt", ".md", ".csv", ".json", ".docx", ".xlsx", ".pptx"}


class DocumentError(ValueError):
    pass


class Chunk(BaseModel):
    location: str = Field(min_length=1, max_length=180)
    text: str = Field(min_length=1, max_length=CHUNK_SIZE)


class ExtractedDocument(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    chunks: list[Chunk] = Field(min_length=1, max_length=MAX_CHUNKS)
    warnings: list[str] = Field(default_factory=list, max_length=30)

    @model_validator(mode="after")
    def check_size(self):
        if sum(len(c.text) for c in self.chunks) > MAX_CHARS + MAX_CHUNKS * OVERLAP:
            raise ValueError("Extracted document exceeds text limit")
        if any(len(w) > 300 for w in self.warnings):
            raise ValueError("Invalid extraction warning")
        return self


def filename_only(name: str) -> str:
    return Path(name.replace("\\", "/")).name[:255] or "attachment"


def _ocr(image, *, executable: str = "", language: str = "eng") -> str:
    import pytesseract
    if executable:
        pytesseract.pytesseract.tesseract_cmd = executable
    try:
        return pytesseract.image_to_string(image, lang=language, timeout=45)
    except pytesseract.TesseractNotFoundError as exc:
        raise DocumentError("OCR requires Tesseract. Install it and set TESSERACT_CMD if needed.") from exc
    except (RuntimeError, pytesseract.TesseractError) as exc:
        raise DocumentError("OCR failed or timed out. Try a sharper image or check Tesseract language data.") from exc


def normalized_image(data: bytes):
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as source:
        if source.width * source.height > 25_000_000:
            raise DocumentError("Image exceeds the 25-megapixel limit.")
        if getattr(source, "n_frames", 1) > 1:
            raise DocumentError("Multi-frame images are unsupported; upload individual pages.")
        image = ImageOps.exif_transpose(source).convert("RGB")
        return image


def _check_office_zip(data: bytes):
    # Prevent oversized archive expansion and pathological entry counts.
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) > 10000 or sum(e.file_size for e in entries) > 100 * 1024 * 1024:
            raise DocumentError("Office document expands beyond the safe extraction limit.")


def _chunks(parts, name: str, data: bytes, warnings: list[str]) -> ExtractedDocument:
    result = []
    total = 0
    for loc, text in parts:
        text = str(text or "").replace("\x00", "").strip()
        if not text:
            continue
        total += len(text)
        if total > MAX_CHARS:
            raise DocumentError("Extracted text exceeds 2 million characters. Split the file into smaller documents.")
        start = 0
        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            if end < len(text):
                boundary = max(text.rfind("\n", start + 450, end), text.rfind(" ", start + 450, end))
                if boundary > start:
                    end = boundary
            piece = text[start:end].strip()
            if piece:
                result.append(Chunk(location=str(loc)[:180], text=piece))
            if len(result) > MAX_CHUNKS:
                raise DocumentError("Too many document chunks. Split the file into smaller documents.")
            if end == len(text):
                break
            start = end - OVERLAP
    if not result:
        raise DocumentError("No readable text found. " + (" ".join(warnings) if warnings else "Use OCR for scans or configure local vision for non-text images."))
    return ExtractedDocument(filename=name, sha256=hashlib.sha256(data).hexdigest(), chunks=result, warnings=warnings[:30])


def from_vision(name: str, data: bytes, description: str, truncated: bool = False):
    warnings = ["Local vision description is model-generated; verify visual details and extracted numbers."]
    if truncated:
        warnings.append("Vision output reached its generation limit.")
    return _chunks([("image (vision description)", description)], filename_only(name), data, warnings)


def extract(name: str, data: bytes, *, tesseract_cmd: str = "", language: str = "eng") -> ExtractedDocument:
    name = filename_only(name)
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise DocumentError("Unsupported file type.")
    if not data or len(data) > MAX_UPLOAD:
        raise DocumentError("File must be non-empty and no larger than 15 MB.")
    warnings: list[str] = []

    if suffix == ".pdf":
        import pymupdf
        from PIL import Image
        def parts():
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                if doc.needs_pass:
                    raise DocumentError("Password-protected PDF is unsupported.")
                if len(doc) > MAX_PAGES:
                    raise DocumentError("PDF exceeds 1,000 pages. Split it before uploading.")
                skipped = []
                ocr_pages = 0
                for i, page in enumerate(doc, 1):
                    text = page.get_text(sort=True)
                    if len(text.strip()) < 20 and page.get_images():
                        if ocr_pages >= 20:
                            skipped.append(i)
                            if text.strip():
                                yield f"page {i}", text
                            continue
                        ocr_pages += 1
                        try:
                            scale = min(2.0, 2400 / max(page.rect.width, page.rect.height))
                            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                            text = _ocr(Image.open(io.BytesIO(pix.tobytes("png"))), executable=tesseract_cmd, language=language) or text
                        except DocumentError:
                            skipped.append(i)
                        if not text.strip() and i not in skipped:
                            skipped.append(i)
                    if text.strip():
                        yield f"page {i}", text
                if skipped:
                    warnings.append(f"OCR incomplete on {len(skipped)} scanned page(s) (including page {skipped[0]}). Install OCR or split into <=20 scanned pages and retry.")
        return _chunks(parts(), name, data, warnings)

    if suffix in IMAGE_TYPES:
        image = normalized_image(data)
        image.thumbnail((2600, 2600))
        text = _ocr(image, executable=tesseract_cmd, language=language)
        return _chunks([("image (OCR)", text)], name, data, ["OCR can misread text; verify important values."])
    if suffix in {".docx", ".xlsx", ".pptx"}:
        _check_office_zip(data)
    if suffix == ".docx":
        from docx import Document
        document = Document(io.BytesIO(data))
        def parts():
            for n, p in enumerate(document.paragraphs, 1):
                yield f"paragraph {n}", p.text
            for n, table in enumerate(document.tables, 1):
                for r, row in enumerate(table.rows, 1):
                    yield f"table {n}, row {r}", " | ".join(cell.text for cell in row.cells)
        return _chunks(parts(), name, data, warnings)
    if suffix == ".xlsx":
        from openpyxl import load_workbook
        wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True, keep_links=False)
        warnings.append("Excel formula cells use cached results; formulas are not recalculated. Empty cached values may be missing.")
        def parts():
            for sheet in wb.worksheets:
                if (sheet.max_row or 0) * (sheet.max_column or 0) > 1_000_000:
                    raise DocumentError("Spreadsheet dimensions exceed 1 million cells per sheet.")
                batch, start = [], 1
                for n, row in enumerate(sheet.values, 1):
                    if n > 100000 or len(row) > 1000:
                        raise DocumentError("Spreadsheet exceeds the safe row or column limit.")
                    batch.append(" | ".join("" if cell is None else str(cell) for cell in row))
                    if len(batch) >= 15:
                        yield f"sheet {sheet.title}, rows {start}-{n}", "\n".join(batch)
                        batch, start = [], n + 1
                if batch:
                    yield f"sheet {sheet.title}, rows {start}-{start+len(batch)-1}", "\n".join(batch)
        try:
            return _chunks(parts(), name, data, warnings)
        finally:
            wb.close()
    if suffix == ".pptx":
        from pptx import Presentation
        ppt = Presentation(io.BytesIO(data))
        def parts():
            for n, slide in enumerate(ppt.slides, 1):
                text = []
                for shape in slide.shapes:
                    if shape.has_text_frame:
                        text.append(shape.text)
                    if shape.has_table:
                        text.extend(" | ".join(cell.text for cell in row.cells) for row in shape.table.rows)
                yield f"slide {n}", "\n".join(text)
        return _chunks(parts(), name, data, warnings)
    decoded = data.decode("utf-8-sig")
    if suffix == ".json":
        decoded = json.dumps(json.loads(decoded), ensure_ascii=False, indent=2)
    if suffix == ".csv":
        def parts():
            batch, start = [], 1
            for n, row in enumerate(csv.reader(io.StringIO(decoded)), 1):
                batch.append(" | ".join(row))
                if len(batch) >= 15:
                    yield f"rows {start}-{n}", "\n".join(batch)
                    batch, start = [], n + 1
            if batch:
                yield f"rows {start}-{start+len(batch)-1}", "\n".join(batch)
        return _chunks(parts(), name, data, warnings)
    return _chunks([("text", decoded)], name, data, warnings)


def legacy_document(text: str) -> ExtractedDocument:
    return _chunks([("text", text)], "Legacy text attachment", text.encode(), [])


def document_rows(documents: list[dict]) -> list[dict]:
    rows = []
    for doc in documents:
        for n, chunk in enumerate(doc["chunks"], 1):
            rows.append({
                "text": chunk["text"], "source": f'{doc["filename"]} · {chunk["location"]} · chunk {n}',
                "source_type": "document", "retrieval_method": "private_bm25",
            })
    return rows


def retrieve(documents: list[dict], question: str, limit: int = 5) -> list[dict]:
    """Rank every chunk across scoped documents; send only small evidence to the LLM."""
    rows = document_rows(documents)
    if not rows:
        return []
    ranked = bm25_rank_texts(question, [{**r, "text": r["source"] + " " + r["text"]} for r in rows])
    valid = [i for i, score in ranked if score > 0]
    # Broad/no-match questions return evenly distributed samples, not a first-page excerpt.
    overview = bool(re.search(r"\b(summary|summari[sz]e|overview|entire|whole|analy[sz]e this|key points)\b", question, re.I))
    explicit = re.search(r"\b(page|slide|paragraph)\s+(\d+)\b", question, re.I)
    if explicit:
        locator = re.compile(r"\b" + explicit.group(1) + r"\s+" + explicit.group(2) + r"\b", re.I)
        matches = [i for i, _ in ranked if locator.search(rows[i]["source"])]
        if matches:
            valid = matches
            overview = False
    if overview or not valid:
        sample_count = min(limit, len(rows))
        chosen = [round(i * (len(rows)-1) / max(1, sample_count-1)) for i in range(sample_count)]
        method = "private_overview_sample"
    else:
        chosen = valid[:limit]
        method = "private_bm25"
    evidence = [{**rows[i], "retrieval_method": method} for i in chosen]
    warning = [w for doc in documents for w in doc.get("warnings", [])]
    evidence.append({"text": f"Searched {len(rows)} chunks in {len(documents)} file(s); selected {len(chosen)} excerpts. "
                     "This is not exhaustive analysis of every page. " + " ".join(warning)[:400],
                     "source_type": "document"})
    return evidence
