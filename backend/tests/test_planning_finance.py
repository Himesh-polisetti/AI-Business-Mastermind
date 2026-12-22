from backend.app.agents.planning import classify_rules, parse_plan, fallback_plan
from backend.app.analytics import FinancialInputs, calculate

def test_opportunity(): assert classify_rules('Suggest a business with 5 lakh budget')=='opportunity'
def test_invalid_plan(): assert parse_plan('not json','opportunity')==fallback_plan('opportunity')
def test_cycle(): assert parse_plan('[{"agent":"finance","task":"calculate","depends_on":["finance"]}]','finance')==fallback_plan('finance')
def test_calculations():
    result=calculate(FinancialInputs(price=100,variable_cost=60,fixed_cost=1000,units=50,investment=5000))
    assert result['break_even_units']==25 and result['operating_profit']==1000
