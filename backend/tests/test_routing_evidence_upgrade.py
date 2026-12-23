import unittest
from unittest.mock import AsyncMock
from backend.app.reliability.policy import source_policy, capability_hints
from backend.app.reliability.retrieval import alternative_queries, retrieve
from backend.app.reliability.evidence_sufficiency import assess

class UpgradeTests(unittest.IsolatedAsyncioTestCase):
    def test_local_people_requires_market(self):
        q='Who is the best business man in Srikakulam?'
        self.assertIn('market',capability_hints(q,{},source_policy(q)))
        self.assertNotIn('market',capability_hints(q,{},source_policy(q,'knowledge')))
    def test_retail_strategy(self):
        q='Our worker opened another shop. Give strategies to win customers back.'
        self.assertIn('strategy',capability_hints(q,{},source_policy(q)))
    def test_decomposition(self):
        q='Improve inventory turnover and cash flow with late payment.'
        queries=alternative_queries(q,q,'kb','',2)
        self.assertIn('cash flow',queries[0]); self.assertIn('inventory',queries[1])
    def test_insufficient(self):
        q='Improve inventory turnover and cash flow.'
        rows=[{'source':'a.pdf','text':'Inventory turnover and stock aging'}]
        self.assertEqual(assess(q,rows)['status'],'partial')
        self.assertEqual(assess(q,[dict(rows[0],weak_relevance=True)])['status'],'unavailable')
    async def test_missing_topic_triggers_retry(self):
        q='Improve inventory turnover and cash flow.'
        def hit(source,text): return dict(source=source,text=text,score=.9,retrieval_method='pinecone_dense')
        fetch=AsyncMock(side_effect=[[hit('a','Cash flow receivables collections'),hit('b','Cash flow working capital credit terms')],[hit('c','Inventory turnover stock aging demand forecasting')]])
        rows,meta=await retrieve(q,q,'kb',fetch,max_attempts=2)
        self.assertEqual(fetch.await_count,2)
        self.assertEqual(meta['coverage']['status'],'topically_supported')
