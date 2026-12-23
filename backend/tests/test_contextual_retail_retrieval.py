import unittest
from unittest.mock import AsyncMock
from backend.app.reliability.retrieval import relevant_concepts, rank_candidates, retrieve

QUESTION = 'Our worker built customer relations and now he kept another shop beside ours. People attracted to that shop. Give strategies.'

def hit(source,text):
    return dict(source=source,text=text,score=.85,retrieval_method='pinecone_dense')

class ContextualRetailTests(unittest.IsolatedAsyncioTestCase):
    async def test_rewrites_and_filters_generic_employee_passages(self):
        bad=hit('operations.pdf','Increase wages for production workers and machinery maintenance.')
        good=hit('retail.pdf','Customer loyalty and retention improve through service quality and competitive differentiation.')
        other=hit('marketing.pdf','Customer relationships and feedback help win back customers.')
        fetch=AsyncMock(side_effect=[[bad],[good,other]])
        rows,meta=await retrieve(QUESTION,QUESTION,'kb',fetch,max_attempts=2,min_attempts=2)
        self.assertIn('customer loyalty',fetch.call_args_list[0].args[0])
        self.assertEqual(meta['queries'],2)
        self.assertTrue(rows[-1]['weak_relevance'])
        self.assertFalse(rows[0]['weak_relevance'])
    async def test_generic_dense_match_not_usable_for_relationship_case(self):
        rows=rank_candidates(QUESTION,[hit('operations.pdf','Machine production capacity and worker wages.')],5,concepts=relevant_concepts(QUESTION))
        self.assertTrue(rows[0]['weak_relevance'])
