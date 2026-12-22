from pathlib import Path
from secrets import compare_digest
from backend.app.core.config import get_settings
from tempfile import NamedTemporaryFile
from fastapi import APIRouter, File, HTTPException, UploadFile, Header
from pydantic import BaseModel, Field
from backend.app.services.rag import RAGService

router=APIRouter(prefix="/knowledge",tags=["business knowledge RAG"])
class SearchRequest(BaseModel): query: str=Field(min_length=2,max_length=4000); limit: int=Field(default=5,ge=1,le=20)
@router.post('/ingest')
async def ingest_document(file: UploadFile=File(...), x_admin_key: str = Header(default="")):
    key=get_settings().knowledge_admin_key
    if not key or not compare_digest(key,x_admin_key): raise HTTPException(403,"Shared knowledge ingestion requires administrator key")
    suffix=Path(file.filename or '').suffix.lower()
    if suffix not in {'.pdf','.txt','.md'}: raise HTTPException(415,'Only PDF, TXT and Markdown files are supported.')
    data=await file.read(15*1024*1024+1)
    if len(data)>15*1024*1024: raise HTTPException(413,'Maximum upload size is 15 MB.')
    try:
        with NamedTemporaryFile(suffix=suffix) as tmp:
            tmp.write(data); tmp.flush(); content=RAGService.read_file(Path(tmp.name))
        return await RAGService().ingest_text(content,source=file.filename or 'uploaded-document')
    except Exception as exc: raise HTTPException(502,f'Document ingestion failed: {exc}') from exc
@router.post('/search')
async def search_knowledge(payload: SearchRequest):
    try: return {"query":payload.query,"results":await RAGService().search(payload.query,payload.limit)}
    except Exception as exc: raise HTTPException(502,f'Knowledge retrieval failed: {exc}') from exc
