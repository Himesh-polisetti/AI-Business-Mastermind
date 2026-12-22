"""Live release checks. No writes to remote indexes. Keep test data non-private."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import statistics
import time
from backend.app.agents.router import route
from backend.app.agents.graph import business_graph
from backend.app.core.config import get_settings
from backend.app.core.telemetry import RequestTelemetry, bind_telemetry, reset_telemetry
from backend.app.services.rag import RAGService
from backend.app.services.llm import close_ollama_client
from backend.app.services.research import close_research_client

HERE=Path(__file__).parent

def load(name):
    return [json.loads(x) for x in (HERE/name).read_text(encoding="utf-8").splitlines() if x.strip()]

async def routing():
    results=[]
    for case in load("reliability_cases.jsonl"):
        state={k:v for k,v in case.items() if k not in ("expected","agents","forbidden","category","rag_mode")}
        tel=RequestTelemetry(); token=bind_telemetry(tel)
        start=time.perf_counter()
        try:
            r=await route(state); d=r.get("decision") or {}
            agents=set(d.get("agents",[]))
            ok=r["route"]==case["expected"] and agents==set(case["agents"]) and not agents.intersection(case.get("forbidden",[]))
            if case.get("rag_mode"): ok=ok and d.get("rag_mode")==case["rag_mode"]
            row={"question":case["question"],"category":case["category"],"expected":case["expected"],"actual":r["route"],"agents":sorted(agents),"pass":ok,"ms":round((time.perf_counter()-start)*1000,2),"llm_calls":len(tel.ollama_calls)}
        except Exception as exc:
            row={"question":case["question"],"pass":False,"error":type(exc).__name__}
        finally: reset_telemetry(token)
        print(json.dumps(row,ensure_ascii=False),flush=True);results.append(row)
    return summarize(results)

def summarize(rows):
    times=[r["ms"] for r in rows if "ms" in r]
    return {"passed":sum(r["pass"] for r in rows),"total":len(rows),"accuracy":sum(r["pass"] for r in rows)/max(1,len(rows)),"median_ms":statistics.median(times) if times else None,"results":rows}

async def retrieval():
    results=[]
    for case in load("retrieval_cases.jsonl"):
        try:
            data=await RAGService().search_adaptive(case["question"],requested_mode=case["mode"],limit=5)
            sources=[str(x.get("source","")) for x in data["items"][:5]]
            expected=set(case["expected_sources"])
            relevance=[any(s.endswith(e) for e in expected) for s in sources]
            hits={e for e in expected if any(s.endswith(e) for s in sources)}
            first=next((i+1 for i,r in enumerate(relevance) if r),0)
            row={"mode":case["mode"],"pass":bool(first) and not data["errors"],"hit_at_5":int(bool(first)),"precision_at_5":sum(relevance)/5,"recall_at_5_known_labels":len(hits)/len(expected),"reciprocal_rank":1/first if first else 0,"sources":sources,"errors":data["errors"],"ms":data["elapsed_ms"]}
        except Exception as exc:
            row={"mode":case["mode"],"pass":False,"error":type(exc).__name__}
        print(json.dumps(row,ensure_ascii=False),flush=True);results.append(row)
    return summarize(results)

async def end_to_end():
    results=[]
    for mode in ("vector","hybrid","graph","agentic"):
        q="What business opportunity screening criteria are discussed in the knowledge base?" if mode!="graph" else "What relationships connect CGTMSE and MSME in the knowledge graph?"
        try:
            start=time.perf_counter()
            r=await asyncio.wait_for(business_graph.ainvoke({"question":q,"source_mode":mode}),timeout=get_settings().chat_request_timeout_seconds)
            row={"mode":mode,"pass":r.get("quality_status")=="checks_passed" and bool(r.get("sources")),"review_status":r.get("review_status"),"quality_status":r.get("quality_status"),"rag_strategy":r.get("rag_strategy"),"sources":r.get("sources",[]),"ms":round((time.perf_counter()-start)*1000,2),"answer":r.get("final_answer")}
        except Exception as exc: row={"mode":mode,"pass":False,"error":type(exc).__name__}
        print(json.dumps(row,ensure_ascii=False),flush=True);results.append(row)
    return summarize(results)

async def main():
    p=argparse.ArgumentParser()
    p.add_argument("--suite",choices=("routing","retrieval","e2e","all"),default="routing")
    p.add_argument("--router-model",help="Override router only for comparison")
    p.add_argument("--output",default="evaluation-report.json")
    args=p.parse_args()
    if args.router_model:
        os.environ["OLLAMA_ROUTER_MODEL"]=args.router_model
        get_settings.cache_clear()
    report={"router_model":get_settings().effective_router_model,"suite":args.suite}
    try:
        for label,fn in (("routing",routing),("retrieval",retrieval),("e2e",end_to_end)):
            if args.suite in (label,"all"): report[label]=await fn()
    finally:
        await close_ollama_client();await close_research_client()
    Path(args.output).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print("Report saved:",args.output)
    # strict regression check for small known-case suites; not an independent accuracy claim.
    if any(v["passed"]!=v["total"] for v in report.values() if isinstance(v,dict)): raise SystemExit(1)
if __name__=="__main__": asyncio.run(main())
