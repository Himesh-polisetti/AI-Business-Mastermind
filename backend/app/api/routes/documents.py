"""Legacy private report route (not mounted by the chat application)."""
import asyncio

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from langsmith import tracing_context

from backend.app.agents.graph import business_graph
from backend.app.services.private_documents import DocumentError, MAX_UPLOAD, extract
from backend.app.core.config import get_settings

router = APIRouter(prefix="/documents", tags=["private report analysis"])


@router.post("/analyze")
async def analyze(file: UploadFile = File(...), question: str = Form("Analyze this business report")):
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File too large")
    settings = get_settings()
    try:
        doc = await asyncio.to_thread(
            extract, file.filename or "report", data,
            tesseract_cmd=settings.tesseract_cmd, language=settings.ocr_language,
        )
    except DocumentError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(422, "Could not process the uploaded file.") from exc
    try:
        with tracing_context(enabled=False):
            result = await business_graph.ainvoke({
                "question": question[:2000], "document": "Private document available",
                "private_documents": [doc.model_dump()], "findings": [], "replans": 0,
            })
        return {"answer": result["final_answer"], "verified": False, "chunks": len(doc.chunks),
                "warnings": doc.warnings, "errors": result.get("errors", [])}
    except Exception as exc:
        raise HTTPException(503, "Report analysis failed") from exc
