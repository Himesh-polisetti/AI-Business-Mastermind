import asyncio
from pathlib import Path
from backend.app.services.rag import RAGService
async def main():
    service=RAGService()
    for path in Path('knowledge_base').glob('*.md'):
        print(await service.ingest_text(path.read_text(encoding='utf-8'),source=path.name))
if __name__=='__main__': asyncio.run(main())
