import unittest
from decimal import Decimal
from backend.app.reliability.unit_economics import calculate_unit_economics
from backend.app.reliability.extended_finance import reconcile

class ExtendedFinanceTests(unittest.TestCase):
    def test_kitchen(self):
        r=calculate_unit_economics('Monthly orders: 3000. AOV ₹400. Food cost ₹140 per order. Packaging cost ₹20 per order. Commission 25%. Monthly fixed costs ₹3 lakh. Calculate operating profit and break-even.')
        v={x['tool']:Decimal(x['value']) for x in r['results']}
        self.assertEqual(v['operating_profit'],120000)
        self.assertEqual(v['break_even'],2143)
        self.assertEqual(reconcile(r),r)
        next(x for x in r['results'] if x['tool']=='operating_profit')['value']='999'
        self.assertFalse(reconcile(r)['results'])
    def test_skincare(self):
        r=calculate_unit_economics('Monthly orders 2500; AOV ₹800; manufacturing cost ₹240 per unit; packaging cost ₹40 per order; shipping cost ₹60 per order; payment processing fee 2%; monthly fixed costs ₹5 lakh; CAC ₹350; new customer share 40% of orders. Calculate operating profit and break-even.')
        v={x['tool']:Decimal(x['value']) for x in r['results']}
        self.assertEqual(v['operating_profit'],260000)
        self.assertEqual(v['break_even'],1645)
