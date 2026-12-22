import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from backend.app.services import rag


def test_pinecone_roundtrip(monkeypatch):
    settings = SimpleNamespace(pinecone_index='business-knowledge', pinecone_api_key='fake', pinecone_namespace='shared', rag_chunk_size=1000, rag_chunk_overlap=180, rag_top_k=5)
    monkeypatch.setattr(rag, 'get_settings', lambda: settings)
    monkeypatch.setattr(rag, 'OllamaService', lambda: SimpleNamespace(embed=AsyncMock(return_value=[[0.1, 0.2]])))
    client = Mock()
    client.describe_index.return_value = SimpleNamespace(dimension=2, metric='cosine', host='example.invalid')
    index = client.Index.return_value
    monkeypatch.setattr(rag, 'Pinecone', lambda **kwargs: client)
    service = rag.RAGService()
    result = asyncio.run(service.ingest_text('Business strategy', source='test.md'))
    assert result['chunks_ingested'] == 1
    record = index.upsert.call_args.kwargs['vectors'][0]
    assert index.upsert.call_args.kwargs['namespace'] == 'shared'
    index.query.return_value = SimpleNamespace(matches=[SimpleNamespace(metadata=record['metadata'], score=0.9)])
    assert asyncio.run(service.search('strategy'))[0]['text'] == 'Business strategy'
    assert index.query.call_args.kwargs['namespace'] == 'shared'
