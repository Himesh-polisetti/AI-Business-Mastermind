"""Conservative deterministic cost-component model and independent reconciliation."""
from decimal import Decimal as D, ROUND_CEILING, ROUND_HALF_UP
import re
from backend.app.reliability.calculator import decimal, CalculationError


def calculate_components(q, value, horizon):
    # Only explicit monthly order/session models with individually stated costs.
    price=value(q,r'\b(?:average order value|aov|average revenue per session|revenue per session|price per session)')
    count=value(q,r'\b(?:monthly (?:orders|sessions)|(?:orders|sessions) per month)')
    if not count:
        m=re.search(r'\b(\d[\d,]*)\s+(?:orders|sessions)\s+(?:per month|monthly)\b',q,re.I)
        if m: count={'value':D(m[1].replace(',','')),'quote':m[0]}
    fixed=value(q,r'\b(?:monthly fixed (?:expenses|costs?)|fixed monthly (?:expenses|costs?))')
    if not all((price,count,fixed)): return None
    fields={'price':price,'volume':count,'fixed':fixed}
    labels={'manufacturing':r'\bmanufacturing costs?(?: per order| per unit)?','food':r'\bfood costs?(?: per order)?','packaging':r'\bpackaging costs?(?: per order| per unit)?','shipping':r'\bshipping costs?(?: per order| per unit)?','maintenance':r'\bmaintenance costs?(?: per session)?','delivery':r'\bdelivery costs?(?: per order)?'}
    for k,label in labels.items():
        x=value(q,label)
        if x: fields[k]=x
        elif re.search(label,q,re.I): return None
    margin=value(q,r'\bgross margin',True)
    if margin: fields['margin']=margin
    for k,label in {'commission':r'\b(?:platform |aggregator )?commission(?: rate)?','processing':r'\b(?:payment processing|payment gateway)(?: fees?| charges?)?'}.items():
        x=value(q,label,True)
        if x: fields[k]=x
        elif re.search(label,q,re.I): return None
    if not (margin or 'food' in fields or 'manufacturing' in fields): return None
    if margin and ('food' in fields or 'manufacturing' in fields): return None
    # Existing order-margin model retains priority for its supported inputs.
    if margin and not ('maintenance' in fields): return None
    cac=value(q,r'\b(?:customer acquisition costs?|cac)(?: per new customer)?')
    share=re.search(r'\b(?:new customers(?: acquired)?(?: per month)?(?: are| represent| equal| account for)?|new customer share)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*%\s+of\s+(?:completed |total )?(?:orders|sessions)\b',q,re.I)
    if cac or share:
        if not cac or not share: return None
        fields['cac']=cac; fields['share']={'value':D(share[1])/100,'quote':share[0]}
    elif re.search(r'\b(?:cac|customer acquisition cost)\b',q,re.I): return None
    v={k:x['value'] for k,x in fields.items()}; p,n,f=(v[k] for k in ('price','volume','fixed'))
    if p<=0 or n!=n.to_integral_value() or any(x<0 or x>D('1e12') for x in v.values()) or any(v.get(k,0)>1 for k in ('margin','commission','processing','share')): return None
    unit='sessions' if re.search(r'\bsessions\b',count['quote'],re.I) else 'orders'
    cost=p*(1-v['margin']) if margin else D(0)
    cost+=sum(v.get(k,D(0)) for k in labels)+p*(v.get('commission',0)+v.get('processing',0))+v.get('cac',0)*v.get('share',0)
    c=p-cost; results=[]; forecast=[]; missing=[]
    note='Assumes stated per-unit costs are additional and non-overlapping; percentage fees apply to revenue; unlisted costs and taxes excluded.'
    def add(tool,title,amount,u,formula,scenario='baseline'):
        results.append(dict(tool=tool,title=title,value=str(amount),unit=u,formula=formula,status='registered',scenario=scenario,note=note,inputs={k:dict(x,value=str(x['value']),unit='fraction' if k in ('margin','commission','processing','share','growth') else 'INR or count') for k,x in fields.items()}))
    add('revenue','Monthly revenue',p*n,'INR/month','price × volume')
    add('variable_cost_total','Monthly variable costs including stated acquisition',cost*n,'INR/month','unit variable cost × volume')
    add('contribution','Contribution per unit',c,'INR/'+unit.rstrip('s'),'price − unit variable cost')
    add('operating_profit','Monthly operating profit',c*n-f,'INR/month','contribution × volume − fixed costs')
    if n: add('operating_margin','Operating margin',(c*n-f)/(p*n)*100,'%','operating profit ÷ revenue × 100')
    if c>0: add('break_even','Monthly break-even volume',(f/c).to_integral_value(rounding=ROUND_CEILING),unit+'/month','ceil(fixed ÷ contribution)')
    else: missing.append('No finite break-even at nonpositive contribution.')
    growth=value(q,r'\b(?:expected )?monthly (?:order |sales |volume )?growth(?: rate)?',True); period=horizon(q)
    if growth and period and 0<=growth['value']<=1:
        fields['growth']=growth; fields['months']=period
        for i in range(int(period['value'])):
            qty=(n*(1+growth['value'])**i).quantize(D(1),rounding=ROUND_HALF_UP)
            forecast.append(dict(month=i+1,quantity=int(qty),revenue=str(p*qty),operating_result=str(c*qty-f)))
        add('forecast_revenue','Forecast total revenue',sum(D(r['revenue']) for r in forecast),'INR','sum monthly revenue','forecast')
        add('forecast_operating_result','Forecast total operating profit',sum(D(r['operating_result']) for r in forecast),'INR','sum monthly operating profit','forecast')
    return dict(toolkit=True,model='typed_components',results=results,missing=missing,forecast=forecast,quantity_unit=unit)


def reconcile(calculation):
    """Fail closed on inconsistent cross-metric totals; no claim of full verification."""
    if not calculation or not calculation.get('toolkit'): return calculation
    try:
        rows=calculation.get('results',[])
        base={r['tool']:decimal(r['value']) for r in rows if r.get('scenario','baseline')=='baseline'}
        for r in rows: decimal(r['value'])
        errors=[]
        if calculation.get('model') in ('typed_volume','typed_components') and {'revenue','variable_cost_total','operating_profit'}<=base.keys():
            op=next(r for r in rows if r['tool']=='operating_profit' and r.get('scenario','baseline')=='baseline')
            fixed=op['inputs'].get('fixed',op['inputs'].get('fixed_cost'))
            if fixed and base['revenue']-base['variable_cost_total']-decimal(fixed['value'])!=base['operating_profit']: errors.append('Operating profit reconciliation failed.')
        forecast=calculation.get('forecast',[])
        for metric,key in [('forecast_revenue','revenue'),('forecast_operating_result','operating_result')]:
            totals=[decimal(r['value']) for r in rows if r['tool']==metric]
            if forecast and totals and any(t!=sum(decimal(r[key]) for r in forecast) for t in totals): errors.append('Forecast total reconciliation failed: '+metric)
        if not errors: return calculation
    except (CalculationError,KeyError,TypeError,ValueError,StopIteration): errors=['Invalid calculation record.']
    return dict(calculation,results=[],forecast=[],comparison=[],missing=list(calculation.get('missing',[]))+errors)
