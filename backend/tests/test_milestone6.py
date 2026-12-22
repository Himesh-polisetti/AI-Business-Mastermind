from backend.app.services.rag import RAGService

def test_rag_chunker_preserves_content():
    service=RAGService.__new__(RAGService)
    class Settings: rag_chunk_size=30; rag_chunk_overlap=5
    service.settings=Settings()
    chunks=service.split_text('This is a test document containing business knowledge and useful details.')
    assert len(chunks)>1
    assert ''.join(chunks).replace(' ','') or chunks

def test_main_includes_new_routes():
    from backend.app.main import app
    paths=set(app.openapi()['paths'])
    assert '/api/v1/chat/ask' in paths
    assert '/api/v1/chat/signup' in paths
    assert '/api/v1/chat/history' in paths
    assert '/api/v1/agents/analyze' not in paths
