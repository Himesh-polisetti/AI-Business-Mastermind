from fastapi import APIRouter, HTTPException, Depends
from uuid import UUID
from backend.app.analytics import FinancialInputs, calculate
from sqlalchemy.orm import Session
from backend.app.database.dependencies import get_db
from backend.app.database.repositories.conversations import get_conversation
from backend.app.database.repositories.messages import list_recent_messages, create_message
from backend.app.database.repositories.memories import list_user_memories
from pydantic import BaseModel, Field
from backend.app.agents.graph import business_graph
router=APIRouter(prefix='/agents',tags=['agentic business intelligence'])
class BusinessAnalysisRequest(BaseModel):
    question: str=Field(min_length=5,max_length=12000)
    conversation_id: UUID | None = None
    financial_inputs: FinancialInputs | None = None
@router.post('/analyze')
async def analyze_business(payload: BusinessAnalysisRequest, db: Session=Depends(get_db)):
    context=''; conversation=None
    if payload.conversation_id:
        conversation=get_conversation(db,str(payload.conversation_id))
        if conversation is None: raise HTTPException(404,'Conversation not found')
        context='\n'.join([f'{m.memory_type}: {m.memory_content[:200]}' for m in list_user_memories(db,conversation.user_id)[:10]]+[f'{m.role}: {m.content[:250]}' for m in list_recent_messages(db,conversation_id=str(payload.conversation_id),limit=8)])[:3000]
    if payload.financial_inputs:
        context += "\nUser-input calculations: " + str(calculate(payload.financial_inputs))
    try:
        result=await business_graph.ainvoke({"question":payload.question,"context":context,"findings":[],"errors":[],"replans":0,"financial_inputs":payload.financial_inputs.model_dump() if payload.financial_inputs else None})
        if conversation:
            create_message(db,conversation=conversation,role="user",content=payload.question,message_metadata=None)
            create_message(db,conversation=conversation,role="assistant",content=result.get("final_answer") or result.get("draft"),message_metadata=None)
        return {"intent":result.get("intent"),"verified":result.get("verified",False),"calculations":calculate(payload.financial_inputs) if payload.financial_inputs else None,"answer":result.get('final_answer') or result.get('draft'),"complexity":result.get('complexity'),"plan":result.get('plan',[]),"findings":result.get('findings',[]),"critique":result.get('critique'),"errors":result.get('errors',[])}
    except Exception as exc: raise HTTPException(503,'Agent workflow failed; check local services.') from exc
