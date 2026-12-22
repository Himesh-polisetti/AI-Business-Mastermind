from pathlib import Path
import asyncio
import hashlib
import json
from pypdf import PdfReader
from pinecone import Pinecone
from backend.app.core.config import get_settings
from backend.app.services.llm import OllamaService

class RAGService:
    def __init__(self):
        self.settings = get_settings()
        self.collection = self.settings.pinecone_index

    def _index(self, dimension: int):
        if not self.settings.pinecone_api_key:
            raise ValueError("Set PINECONE_API_KEY in .env.")
        client = Pinecone(api_key=self.settings.pinecone_api_key)
        info = client.describe_index(self.collection)
        if info.dimension != dimension or info.metric != "cosine":
            raise ValueError(f"Pinecone index must use cosine and dimension {dimension}.")
        return client.Index(host=info.host)

    @staticmethod
    def read_file(path: Path) -> str:
        suffix=path.suffix.lower()
        if suffix=='.pdf':
            reader=PdfReader(str(path)); return '\n'.join(page.extract_text() or '' for page in reader.pages)
        if suffix in {'.txt','.md'}: return path.read_text(encoding='utf-8',errors='ignore')
        raise ValueError('Supported document formats are PDF, TXT and Markdown.')

    def split_text(self, text: str) -> list[str]:
        size=self.settings.rag_chunk_size; overlap=min(self.settings.rag_chunk_overlap,size//2)
        clean=' '.join(text.split())
        if not clean: return []
        chunks=[]; start=0
        while start<len(clean):
            end=min(start+size,len(clean));
            if end<len(clean):
                boundary=clean.rfind(' ',start,end)
                if boundary>start+size//2: end=boundary
            chunks.append(clean[start:end].strip())
            if end>=len(clean): break
            start=max(end-overlap,start+1)
        return chunks

    async def ingest_text(self, text: str, *, source: str, metadata: dict | None=None) -> dict:
        chunks=self.split_text(text)
        if not chunks: raise ValueError('The document contains no extractable text.')
        vectors = await OllamaService().embed(chunks)
        if len(vectors) != len(chunks):
            raise ValueError("Embedding count mismatch.")
        index = await asyncio.to_thread(self._index, len(vectors[0]))
        records = []
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            if len(vector) != len(vectors[0]):
                raise ValueError("Inconsistent embedding dimensions.")
            key = hashlib.sha256(f"{source}\0{i}\0{chunk}".encode()).hexdigest()
            records.append({"id": key, "values": vector, "metadata": {
                "text": chunk, "source": source, "chunk_index": i,
                "extra_json": json.dumps(metadata or {}, ensure_ascii=False)}})
        for start in range(0, len(records), 50):
            await asyncio.to_thread(index.upsert, vectors=records[start:start+50],
                                    namespace=self.settings.pinecone_namespace)
        return {"source": source, "chunks_ingested": len(records), "collection": self.collection}

    async def search(self, query: str, limit: int | None = None) -> list[dict]:
        vector = (await OllamaService().embed([query]))[0]
        index = await asyncio.to_thread(self._index, len(vector))
        result = await asyncio.to_thread(index.query, vector=vector,
                                         top_k=limit or self.settings.rag_top_k,
                                         include_metadata=True,
                                         namespace=self.settings.pinecone_namespace)
        hits = []
        for match in result.matches:
            payload = match.metadata or {}
            extra = json.loads(payload.get("extra_json", "{}"))
            if match.score < 0.30 or not payload.get("text"): continue
            hits.append({"text": payload.get("text", ""), "source": payload.get("source", "unknown"),
                         "score": match.score, "metadata": {**extra, "chunk_index": payload.get("chunk_index")}})
        return hits
