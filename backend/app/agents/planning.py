"""Validated task plans; deterministic fallback when the local model misbehaves."""
import json
from pydantic import BaseModel, Field
from typing import Literal

Agent = Literal['profile','knowledge','market','competitor','finance','supply','opportunity','strategy','document']
class Task(BaseModel):
    agent: Agent
    task: str = Field(min_length=1,max_length=400)
    depends_on: list[Agent] = Field(default_factory=list)

INTENTS = {'chat': [], 'knowledge':['knowledge'], 'market':['market'], 'validation':['profile','market','competitor','finance'], 'opportunity':['profile','market','supply','finance','opportunity'], 'strategy':['profile','knowledge','market','strategy'], 'finance':['finance'], 'document':['document']}

def classify_rules(q):
    q=q.lower()
    for intent, words in [('document',('uploaded report','document analysis')),('opportunity',('business idea','business opportunities','what business','suggest a business','start a business','suggest business')),('validation',('feasib','validate','competitor','compare')),('finance',('break-even','break even','roi','profit margin','calculate')),('strategy',('strategy','marketing plan','growth plan')),('market',('market','supplier','demand','logistics','current','latest')),('knowledge',('swot','porter','business model'))]:
        if any(w in q for w in words): return intent
    return 'chat'

def fallback_plan(intent):
    agents=INTENTS[intent]
    return [Task(agent=a,task=f'Analyze {a} for the user request',depends_on=[b for b in agents if b not in ('opportunity','strategy')] if a in ('opportunity','strategy') else []).model_dump() for a in agents]

def parse_plan(raw, intent):
    try:
        data=json.loads(raw.strip().removeprefix('```json').removesuffix('```').strip())
        tasks=[Task.model_validate(x).model_dump() for x in data]
        ids={t['agent'] for t in tasks}
        if not tasks or len(tasks)>9 or len(ids)!=len(tasks) or not set(INTENTS[intent]).issubset(ids): raise ValueError()
        remaining=tasks[:]; done=set()
        while remaining:
            ready=[t for t in remaining if set(t['depends_on'])<=done]
            if not ready: raise ValueError('Invalid dependencies')
            done.update(t['agent'] for t in ready); remaining=[t for t in remaining if t not in ready]
        return tasks
    except (ValueError,TypeError,AttributeError): return fallback_plan(intent)
