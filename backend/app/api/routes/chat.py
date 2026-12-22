import logging
from backend.app.analytics import FinancialInputs
import asyncio, hashlib, secrets, hmac, json
from datetime import datetime, timedelta, timezone
from fastapi import APIRouter, HTTPException, Request, Response, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import select
from backend.app.database.models import User, Conversation, Message, ChatCredential, ChatSession, utc_now
from backend.app.database.session import get_session_factory
from backend.app.agents.graph import business_graph
router=APIRouter(prefix='/chat')

def digest(token): return hashlib.sha256(token.encode()).hexdigest()
def password_hash(password,salt): return hashlib.scrypt(password.encode(),salt=bytes.fromhex(salt),n=16384,r=8,p=1).hex()
def identity(request):
    token=request.cookies.get('abm_session')
    if not token: return None
    with get_session_factory()() as db:
        session=db.get(ChatSession,digest(token))
        if not session or session.expires_at.replace(tzinfo=timezone.utc)<=datetime.now(timezone.utc): raise HTTPException(401,'Session expired; sign in again.')
        return session.user_id

def required(request):
    uid=identity(request)
    if not uid: raise HTTPException(401,'Sign in required')
    return uid
class Account(BaseModel):
    email: EmailStr
    password: str=Field(min_length=8,max_length=128)
    name: str=Field(default='User',max_length=120)

def session_cookie(db,response,uid):
    token=secrets.token_urlsafe(32)
    db.add(ChatSession(token_hash=digest(token),user_id=uid,expires_at=utc_now()+timedelta(days=7)))
    db.commit(); response.set_cookie('abm_session',token,httponly=True,samesite='strict',max_age=604800,path='/')
@router.post('/signup')
def signup(p:Account,response:Response):
    from sqlalchemy.exc import IntegrityError
    with get_session_factory()() as db:
        if db.scalar(select(User).where(User.email==str(p.email).lower())): raise HTTPException(409,'Email already exists; legacy profiles cannot be claimed automatically.')
        try:
            u=User(name=p.name,email=str(p.email).lower()); db.add(u); db.flush(); salt=secrets.token_hex(16)
            db.add(ChatCredential(user_id=u.user_id,salt=salt,password_hash=password_hash(p.password,salt)))
            session_cookie(db,response,u.user_id)
        except IntegrityError: raise HTTPException(409,'Email already exists')
        return {'name':u.name}
@router.post('/signin')
def signin(p:Account,response:Response):
    with get_session_factory()() as db:
        u=db.scalar(select(User).where(User.email==str(p.email).lower())); c=db.get(ChatCredential,u.user_id) if u else None
        if not c or not hmac.compare_digest(c.password_hash,password_hash(p.password,c.salt)): raise HTTPException(401,'Invalid email or password')
        session_cookie(db,response,u.user_id); return {'name':u.name}
@router.post('/signout')
def signout(request:Request,response:Response):
    token=request.cookies.get('abm_session')
    if token:
        with get_session_factory()() as db:
            s=db.get(ChatSession,digest(token))
            if s: db.delete(s); db.commit()
    response.delete_cookie('abm_session'); return {'ok':True}
@router.get('/me')
def me(request:Request):
    uid=identity(request)
    if not uid:return None
    with get_session_factory()() as db:return {'name':db.get(User,uid).name}
@router.get('/history')
def history(request:Request):
    uid=required(request)
    with get_session_factory()() as db:return [{'id':c.conversation_id,'title':c.title} for c in db.scalars(select(Conversation).where(Conversation.user_id==uid).order_by(Conversation.updated_at.desc()))]
def owned(db,uid,cid):
    c=db.get(Conversation,cid)
    if not c or c.user_id!=uid:raise HTTPException(404,'Chat not found')
    return c
@router.get('/history/{cid}')
def messages(cid:str,request:Request):
    uid=required(request)
    with get_session_factory()() as db:return [{'role':m.role,'content':m.content} for m in owned(db,uid,cid).messages]
class Turn(BaseModel):
    role: str
    content: str=Field(max_length=12000)
class Query(BaseModel):
    question: str=Field(min_length=1,max_length=12000)
    conversation_id: str|None=None
    history: list[Turn]=Field(default_factory=list,max_length=12)
    financial_inputs: FinancialInputs|None=None
    document: str|None=Field(default=None,max_length=6500)
@router.post('/ask')
async def ask(p:Query,request:Request):
    uid=identity(request); cid=p.conversation_id; context=''
    if cid and not uid:raise HTTPException(401,'Sign in required')
    if uid and cid:
        with get_session_factory()() as db: context='\n'.join(f'{m.role}: {m.content[:1000] if m.role=='user' else m.content[:350]}' for m in owned(db,uid,cid).messages[-8:])
    elif not uid: context='\n'.join(f'{m.role}: {m.content[:1000] if m.role=='user' else m.content[:350]}' for m in p.history if m.role in ('user','assistant'))
    async def events():
        nonlocal cid
        def event(data):return json.dumps(data,ensure_ascii=False)+'\n'
        try:
            yield event({'status':'Understanding your question'})
            state={'question':p.question,'context':context[-3000:],'document':p.document,'findings':[],'errors':[],'replans':0,'financial_inputs':p.financial_inputs.model_dump() if p.financial_inputs else None}
            async with asyncio.timeout(600):
                async for update in business_graph.astream(state,stream_mode='updates'):
                    for node,values in update.items():
                        if await request.is_disconnected(): return
                        if values:state.update(values)
                        yield event({'status':{'supervisor':'Choosing how to help','moderate_plan':'Preparing selected tools','planner':'Researching evidence','execute':'Preparing answer','synthesis':'Reviewing answer','critic':'Review complete','quick_answer':'Answer ready'}.get(node,node)})
            answer=state.get('final_answer') or state.get('draft')
            if not answer:raise RuntimeError('Empty answer')
            if await request.is_disconnected(): return
            if uid:
                with get_session_factory()() as db:
                    c=owned(db,uid,cid) if cid else Conversation(user_id=uid,title=p.question[:100]); db.add(c); db.flush(); cid=c.conversation_id
                    db.add_all([Message(conversation_id=cid,role='user',content=p.question),Message(conversation_id=cid,role='assistant',content=answer)]); c.updated_at=utc_now(); db.commit()
            yield event({'answer':answer,'conversation_id':cid,'errors':state.get('errors',[]),'route':state.get('route'),'complexity':state.get('complexity')})
        except asyncio.TimeoutError:yield event({'error':'Analysis timed out. Try a narrower question.'})
        except Exception:
            logging.getLogger('uvicorn.error').exception('Chat execution failed')
            yield event({'error':'Analysis failed. Check Ollama and backend logs.'})
    return StreamingResponse(events(),media_type='application/x-ndjson',headers={'Cache-Control':'no-store'})

from fastapi import UploadFile, File
from pathlib import Path
from tempfile import TemporaryDirectory
from backend.app.services.rag import RAGService
@router.post('/attachment')
async def attachment(file:UploadFile=File(...)):
    suffix=Path(file.filename or '').suffix.lower()
    if suffix not in ('.pdf','.txt','.md'):raise HTTPException(415,'Use PDF, TXT or Markdown')
    data=await file.read(15*1024*1024+1)
    if len(data)>15*1024*1024:raise HTTPException(413,'File too large')
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/('report'+suffix);path.write_bytes(data)
        content=await asyncio.to_thread(RAGService.read_file,path)
    if not content.strip():raise HTTPException(422,'No extractable text')
    return {'text':content[:6500],'truncated':len(content)>6500}
