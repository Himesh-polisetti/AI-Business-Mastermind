"""Use the real RAG orchestration with mocked Pinecone/SQLite lookups, no network."""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace

from backend.app.services.rag import RAGService, reciprocal_rank_fusion, _evaluate_sufficiency
from backend.app.services.rag_selector import RAGSelection

def hit(source,text,score,method):
    return {"source":source,"text":text,"score":score,"retrieval_method":method,"source_type":"knowledge_base"}

def service():
    svc=RAGService.__new__(RAGService)
    svc.settings=SimpleNamespace(rag_hybrid_enabled=True,rag_dense_weight=.6,rag_bm25_weight=.4,
        rag_rrf_k=60,rag_top_k=3,rag_agentic_max_iterations=2,rag_graph_max_results=3,
        pinecone_namespace="test-only",cache_enabled=False)
    svc.collection="mock"
    svc._kg=SimpleNamespace(exists=lambda:True,stats=lambda:{"relations":1})
    return svc

class ServiceQualityTests(unittest.TestCase):
    def test_duplicate_lane_does_not_inflate_rrf(self):
        a=hit("a.pdf","Cash flow collections",.8,"pinecone_dense")
        b=hit("b.pdf","Invoice collections",.7,"pinecone_dense")
        compare=reciprocal_rank_fusion([([a,b],.6)],limit=2)
        duplicated=reciprocal_rank_fusion([([a,a,a,b],.6)],limit=2)
        self.assertEqual([x["rrf_score"] for x in compare],[x["rrf_score"] for x in duplicated])

    def test_fusion_preserves_dense_similarity_separately(self):
        dense=hit("a.pdf","Cash flow collections",.71,"pinecone_dense")
        sparse=hit("a.pdf","Cash flow collections",.98,"bm25_fts5")
        fused=reciprocal_rank_fusion([([sparse],.4),([dense],.6)],limit=1)
        self.assertEqual(fused[0]["dense_score"],.71)
        self.assertEqual(fused[0]["retrieval_method"],"bm25_fts5+pinecone_dense")

    def test_sparse_failure_retains_dense(self):
        svc=service()
        svc._dense_search=AsyncMock(return_value=[hit("a.pdf","Cash flow collections",.8,"pinecone_dense")])
        svc._bm25_search=AsyncMock(side_effect=RuntimeError("unavailable"))
        rows,meta=asyncio.run(svc._hybrid_once("cash flow collections",3))
        self.assertEqual(rows[0]["source"],"a.pdf")
        self.assertEqual(meta["sparse_error"],"RuntimeError")
        self.assertEqual(svc._dense_search.await_count,1)

    def test_dense_failure_retains_independent_sparse(self):
        svc=service()
        svc._dense_search=AsyncMock(side_effect=RuntimeError("unavailable"))
        svc._bm25_search=AsyncMock(return_value=[hit("b.pdf","Cash flow collections",.9,"bm25_fts5")])
        rows,meta=asyncio.run(svc._hybrid_once("cash flow collections",3))
        self.assertEqual(rows[0]["retrieval_method"],"bm25_fts5")
        self.assertEqual(meta["dense_error"],"RuntimeError")

    def test_graph_failure_does_not_erase_passages(self):
        svc=service()
        svc._graph_search=AsyncMock(side_effect=RuntimeError("unavailable"))
        svc._hybrid_once=AsyncMock(return_value=([hit("a.pdf","Cash flow collections",.8,"pinecone_dense")],{}))
        with patch("backend.app.services.rag.select_rag_strategy",return_value=RAGSelection("hybrid+graph",True,True,False,"test")):
            result=asyncio.run(svc.search_adaptive("cash flow collections",requested_mode="hybrid+graph"))
        self.assertEqual(result["items"][0]["source"],"a.pdf")
        self.assertTrue(any("Graph lookup degraded" in e for e in result["errors"]))
        self.assertEqual(svc._hybrid_once.await_count,1)

    def test_graph_does_not_satisfy_passage_search(self):
        graph=[{"source":"book.pdf","text":"Cash flow collections","score":.9,"source_type":"knowledge_graph","retrieval_method":"graph_rag"}]*3
        self.assertFalse(_evaluate_sufficiency("cash flow collections",graph,3)[0])

    def test_vector_only_stays_single_lane(self):
        svc=service()
        svc._dense_search=AsyncMock(return_value=[hit("a.pdf","Cash flow collections",.8,"pinecone_dense")])
        svc._bm25_search=AsyncMock(side_effect=AssertionError("Unexpected sparse call"))
        svc._graph_search=AsyncMock(side_effect=AssertionError("Unexpected graph call"))
        with patch("backend.app.services.rag.select_rag_strategy",return_value=RAGSelection("vector",False,False,False,"test")):
            result=asyncio.run(svc.search_adaptive("cash flow collections",requested_mode="vector"))
        self.assertEqual(result["strategy"],"vector")
        self.assertEqual(svc._dense_search.await_count,1)
        self.assertEqual(svc._bm25_search.await_count,0)
        self.assertEqual(svc._graph_search.await_count,0)

if __name__=="__main__":
    unittest.main()
