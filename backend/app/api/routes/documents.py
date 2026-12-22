from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from backend.app.services.rag import RAGService
from backend.app.agents.graph import business_graph
router=APIRouter(prefix='/documents',tags=['private report analysis'])
@router.post('/analyze')
async def analyze(file: UploadFile=File(...), question: str=Form('Analyze this business report')):
    suffix=Path(file.filename or '').suffix.lower()
    if suffix not in {'.pdf','.txt','.md'}: raise HTTPException(415,'Unsupported file type')
    data=await file.read(15*1024*1024+1)
    if len(data)>15*1024*1024: raise HTTPException(413,'File too large')
    try:
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/('report'+suffix); path.write_bytes(data); content=RAGService.read_file(path)
        if not content.strip(): raise HTTPException(422,'No extractable text; scanned PDFs need OCR separately')
        result=await business_graph.ainvoke({'question':question[:2000],'document':content[:6500],'findings':[],'replans':0})
        return {'answer':result['final_answer'],'verified':result.get('verified',False),'truncated':len(content)>6500,'errors':result.get('errors',[])}
    except HTTPException: raise
    except Exception as exc: raise HTTPException(503,'Report analysis failed') from exc
