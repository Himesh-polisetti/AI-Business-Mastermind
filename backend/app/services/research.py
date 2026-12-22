import logging
from urllib.parse import urlsplit
import httpx
import trafilatura
from backend.app.core.config import get_settings

class ResearchService:
    def __init__(self): self.settings=get_settings()
    async def search(self, query: str) -> list[dict]:
        if not self.settings.tavily_api_key:
            raise RuntimeError('Web search is not configured. Add TAVILY_API_KEY to .env to enable live research.')
        async with httpx.AsyncClient(timeout=self.settings.web_request_timeout) as client:
            response=await client.post('https://api.tavily.com/search',json={"api_key":self.settings.tavily_api_key,"query":query,"search_depth":"advanced","max_results":self.settings.web_search_max_results,"include_answer":False})
            response.raise_for_status(); data=response.json()
        logging.getLogger("uvicorn.error").info("Tavily query=%r results=%d", query, len(data.get("results", [])))
        return [{"title":r.get('title'),"url":r.get('url'),"content":r.get('content'),"score":r.get('score'),"published_date":r.get('published_date')} for r in sorted(data.get('results',[]), key=lambda r:r.get('score') or 0, reverse=True) if r.get('content') and urlsplit(r.get('url') or '').scheme in ('http','https') and (r.get('score') or 0)>=0.25]
    async def extract(self, url: str) -> dict:
        async with httpx.AsyncClient(timeout=self.settings.web_request_timeout,follow_redirects=True,headers={"User-Agent":"AI-Business-Mastermind/0.6 research bot"}) as client:
            response=await client.get(url); response.raise_for_status()
        text=trafilatura.extract(response.text,include_comments=False,include_tables=True) or ''
        if not text: raise RuntimeError('No readable article text could be extracted from this URL.')
        return {"url":str(response.url),"title":trafilatura.extract_metadata(response.text).title if trafilatura.extract_metadata(response.text) else None,"text":text[:30000]}
