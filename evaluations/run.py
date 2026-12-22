"""Local live-model routing benchmark; no external tracing or search calls."""
import asyncio,json,time
from backend.app.agents.router import route
CASES=[('hello how its goin','','direct',[]),('i wanna start a bussiness','','direct',[]),('what is SWOT analysis','','direct',[]),('major markets in vizag','','agent',['market']),('how can I attract customers to my fish shop','','agent',['strategy']),('find suppliers','user: I want a fish shop in Visakhapatnam','agent',['market']),('Analyze demand, suppliers, competition, strategy and profitability for a fish business in Vizag with 2 lakh','','planned',['market','finance','opportunity'])]
async def main():
    results=[]
    for q,context,expected,agents in CASES:
        start=time.perf_counter(); r=await route({'question':q,'context':context}); actual=r.get('decision',{}).get('agents',[])
        results.append({'question':q,'expected':expected,'actual':r['route'],'agents':actual,'pass':r['route']==expected and set(agents)<=set(actual),'seconds':round(time.perf_counter()-start,2)})
    print(json.dumps({'passed':sum(x['pass'] for x in results),'total':len(results),'results':results},indent=2))
if __name__=='__main__': asyncio.run(main())
