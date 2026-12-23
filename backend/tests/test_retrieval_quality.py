"""Network-free retrieval-quality tests: rankings are heuristics, not fact checks."""
import asyncio
import json
import unittest
from unittest.mock import AsyncMock
from backend.app.reliability.retrieval import (
    rank_candidates, retrieve, alternative_queries, sufficiently_relevant,
    focus_excerpt, scoped_location, select_diverse,
)
from backend.app.reliability.evidence import evidence_rows, source_errors, citation_errors
from backend.app.reliability.unified_synthesis import compact_workspace

def hit(source, text, score=.8, method="pinecone_dense", **kwargs):
    return {"source":source,"text":text,"score":score,"retrieval_method":method,**kwargs}

class RankingTests(unittest.TestCase):
    def test_raw_bm25_score_is_not_cosine(self):
        rows=[hit("inventory.pdf","Machine maintenance",99,"bm25_fts5"),
              hit("cash.pdf","Invoice collections and receivables",.62)]
        result=rank_candidates("invoice receivables",rows,2)
        self.assertEqual(result[0]["source"],"cash.pdf")
        self.assertTrue(result[1]["weak_relevance"])

    def test_graph_score_and_filename_not_topic_evidence(self):
        rows=[hit("cash flow receivables.pdf","Machinery maintenance",12,"graph_rag")]
        self.assertTrue(rank_candidates("cash flow receivables",rows,1)[0]["weak_relevance"])

    def test_semantic_paraphrase_is_not_rejected_for_zero_overlap(self):
        result=rank_candidates("local coconut demand",[{"url":"https://example.org","text":"Indian edible oil wholesale sales","score":.85}],5,location="Srikakulam")
        self.assertFalse(result[0]["weak_relevance"])
        self.assertEqual(result[0]["evidence_scope"],"broader/non-local evidence")

    def test_repeated_sources_do_not_crowd_out_alternative(self):
        rows=[hit(f"book.pdf#page={i}","Pricing strategy customer positioning "+str(i),.8) for i in range(5)]
        rows.append(hit("other.pdf#page=1","Pricing strategy customer positioning and retention",.79))
        self.assertIn("other.pdf#page=1",[x["source"] for x in rank_candidates("pricing customer positioning",rows,2)])

    def test_distinct_ends_and_same_source_methods_survive(self):
        prefix="Pricing customer positioning "+("prior evidence "*20)
        rows=[hit("a.pdf#page=1",prefix+" first",.8),hit("a.pdf#page=1",prefix+" second",.8),
              hit("a.pdf#page=1",prefix+" first",.9,"bm25_fts5")]
        result=rank_candidates("pricing positioning",rows,5)
        self.assertEqual(len(result),2)
        found=next(x for x in result if x["text"].endswith("first"))
        self.assertEqual(found["retrieval_method"],"bm25_fts5+pinecone_dense")
        self.assertEqual(found["dense_score"],.8)

    def test_tracking_urls_dedup_but_preserve_original(self):
        rows=[{"url":"https://example.org/report?utm_source=x","text":"Retail demand varies","score":.7},
              {"url":"https://www.example.org/report?utm_source=y","text":"Retail demand varies","score":.7}]
        result=rank_candidates("retail demand",rows,5)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["url"],rows[0]["url"])

    def test_sparse_lane_preserved_when_useful(self):
        rows=[hit("dense.pdf","Pricing and positioning",.95),hit("a.pdf","Pricing and positioning tactics",.94),
              hit("sparse.pdf","Pricing rules",.5,"bm25_fts5")]
        picked=rank_candidates("pricing positioning",rows,2,required_methods=("pinecone_dense","bm25_fts5"))
        self.assertIn("sparse.pdf",[x["source"] for x in picked])

    def test_weak_lane_never_forced(self):
        rows=[hit("dense.pdf","Pricing and positioning",.95),hit("a.pdf","Pricing and positioning tactics",.94),
              hit("sparse.pdf","Machinery",.99,"bm25_fts5")]
        picked=rank_candidates("pricing positioning",rows,2,required_methods=("pinecone_dense","bm25_fts5"))
        self.assertNotIn("sparse.pdf",[x["source"] for x in picked])

    def test_only_two_usable_distinct_passages_stop_retry(self):
        r=[hit("a.pdf","Cash receipts and collection",.8),hit("b.pdf","Machinery",.05)]
        ranked=rank_candidates("cash collection",r,5)
        self.assertFalse(sufficiently_relevant(ranked))
        q="My distributors delay payment and cash flow is poor"
        mock=AsyncMock(side_effect=[[hit("unrelated.pdf","machinery maintenance",.05)],
           [hit("cash.pdf#page=7","Receivables credit terms collections working capital",.85),
            hit("cash.pdf#page=8","Improve cash flow by monitoring receivables",.9)]])
        picked,meta=asyncio.run(retrieve(q,q,"kb",mock,limit=3,max_attempts=2))
        self.assertEqual(meta["queries"],2)
        self.assertTrue(picked[-1]["weak_relevance"])

    def test_old_location_not_forced_on_general_question(self):
        self.assertEqual(scoped_location("Porter five forces","Explain Porter's five forces","Hyderabad"),"")
        self.assertEqual(scoped_location("organic suppliers","Find local organic suppliers","Hyderabad"),"Hyderabad")

    def test_query_redaction_retained(self):
        vals=alternative_queries("coconut demand api_key=EXAMPLESECRET test@example.com ₹450000","coconut demand","web","Srikakulam",2)
        self.assertTrue(all("EXAMPLESECRET" not in x and "test@example.com" not in x and "450000" not in x for x in vals))

class EvidenceTests(unittest.TestCase):
    def test_excerpt_is_contiguous_and_finds_late_topic(self):
        source="Generic introductory material. "*40+"Invoice collection deadlines reduce receivables exposure. "+"More text. "*40
        excerpt=focus_excerpt(source,"invoice collection receivables",160)
        self.assertIn("Invoice collection",excerpt)
        self.assertIn(excerpt,source)
        self.assertLessEqual(len(excerpt),160)

    def test_evidence_rows_keep_graph_and_allow_only_true_sparse(self):
        items=[hit("dense.pdf","Pricing positioning",.8),hit("rerank.pdf","Pricing positioning",.8,"bm25_rerank")]
        policy={"required":["strategy"],"mode":"hybrid"}
        rows=evidence_rows([{"agent":"strategy","items":items}])
        self.assertTrue(source_errors(policy,rows))
        items += [hit("sparse.pdf","Pricing positioning",.8,"bm25_fts5"),hit("graph.pdf","Pricing influences positioning",.6,"graph_rag",source_type="knowledge_graph")]
        rows=evidence_rows([{"agent":"strategy","items":items}],question="pricing positioning")
        self.assertFalse(source_errors({**policy,"mode":"hybrid+graph"},rows))
        compact,selected=compact_workspace({"question":"pricing positioning"},rows,None,policy,[],reduced=True)
        self.assertEqual({x["id"] for x in json.loads(compact)["evidence"]},{x["id"] for x in selected})
        self.assertFalse(source_errors({**policy,"mode":"hybrid+graph"},selected))

    def test_weak_only_does_not_satisfy_source_policy(self):
        rows=evidence_rows([{"agent":"strategy","items":[hit("a.pdf","Offtopic",.05,weak_relevance=True)]}])
        self.assertTrue(source_errors({"required":["strategy"],"mode":"vector"},rows))

    def test_citation_identity_preserved(self):
        rows=evidence_rows([{"agent":"market","items":[{"url":"https://example.org/market","text":"Intro. "*180+"Retail demand varies by region."}]}],question="retail demand")
        self.assertIn("Retail demand",rows[0]["text"])
        self.assertFalse(citation_errors(f"Demand varies [{rows[0]['id']}].",rows,required=True))
        self.assertTrue(citation_errors("Demand varies [E99].",rows))

if __name__=="__main__":
    unittest.main()
