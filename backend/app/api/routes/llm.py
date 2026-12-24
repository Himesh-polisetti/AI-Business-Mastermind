from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from backend.app.core.config import get_settings
from backend.app.database.dependencies import get_db
from backend.app.database.repositories.conversations import get_conversation
from backend.app.database.repositories.messages import create_message, list_recent_messages
from backend.app.services.llm import LLMProviderError, OllamaService

router=APIRouter(prefix="/llm", tags=["llm"])
class ChatRequest(BaseModel):
    conversation_id: UUID
    message: str = Field(min_length=1, max_length=20000)
    system_prompt: str | None = None
class ChatResponse(BaseModel):
    conversation_id: UUID
    response: str
    model: str
    used_fallback: bool

@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, db: Session=Depends(get_db)):
    conversation=get_conversation(db, str(payload.conversation_id))
    if conversation is None:
        raise HTTPException(404, "Conversation not found.")
    settings=get_settings()
    history=list_recent_messages(db, conversation_id=str(payload.conversation_id), limit=settings.llm_history_limit)
    messages=[]
    if payload.system_prompt:
        messages.append({"role":"system","content":payload.system_prompt})
    messages.extend({"role":m.role if m.role in {"user","assistant","system"} else "user", "content":m.content} for m in history)
    messages.append({"role":"user","content":payload.message})
    create_message(db, conversation=conversation, role="user", content=payload.message, message_metadata=None)
    try:
        result=await OllamaService().generate(messages)
    except LLMProviderError as exc:
        raise HTTPException(503, str(exc)) from exc
    create_message(db, conversation=conversation, role="assistant", content=result["content"], message_metadata={"model":result["model"],"used_fallback":result["used_fallback"]})
    return ChatResponse(conversation_id=payload.conversation_id,response=result["content"],model=result["model"],used_fallback=result["used_fallback"])

@router.get("/models")
async def list_models():
    s=get_settings()
    if s.llm_provider in ("groq", "cloudflare"):
        health = await OllamaService().health()
        if not health.get("reachable"):
            raise HTTPException(503, "Configured LLM provider is not reachable.")
        return {"models": [{"name": name} for name in health["models"]]}
    import httpx
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response=await client.get(f"{s.ollama_base_url.rstrip('/')}/api/tags")
            response.raise_for_status()
        return response.json()
    except httpx.HTTPError as exc:
        raise HTTPException(503,"Ollama is not reachable.") from exc
