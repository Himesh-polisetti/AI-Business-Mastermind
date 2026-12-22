import json
import pytest
from backend.app.api.routes import chat
from backend.app.database.models import Message
from sqlalchemy import select

@pytest.fixture
def fake_graph(monkeypatch):
    async def stream(*args,**kwargs):
        yield {'quick_answer':{'final_answer':'Hello!','route':'direct','complexity':'simple'}}
    monkeypatch.setattr(chat.business_graph,'astream',stream)

def signup(client,email='test@example.com'):
    r = client.post('/api/v1/chat/signup',json={'name':'Test','email':email,'password':'test-password-123'})
    if r.status_code != 202:
        return r
    return client.post('/api/v1/chat/signup/verify', json={'challenge_id':r.json()['challenge_id'], 'code':client.test_mailbox[email][-1]})

def ask(client):
    r=client.post('/api/v1/chat/ask',json={'question':'hello'})
    assert r.status_code==200
    return json.loads(r.text.splitlines()[-1])

def test_signup_signin(client):
    assert signup(client).status_code==200
    assert client.get('/api/v1/chat/me').json()=={'name':'Test'}
    client.post('/api/v1/chat/signout')
    assert client.get('/api/v1/chat/me').json() is None
    assert client.post('/api/v1/chat/signin',json={'email':'test@example.com','password':'test-password-123'}).status_code==200

def test_duplicate(client):
    assert signup(client).status_code==200
    assert signup(client).status_code==409

def test_guest_not_persisted(client,fake_graph):
    assert ask(client)['conversation_id'] is None
    with chat.get_session_factory()() as db: assert not list(db.scalars(select(Message)))

def test_signed_chat_persisted_and_private(client,fake_graph):
    signup(client); cid=ask(client)['conversation_id']; assert cid
    assert len(client.get('/api/v1/chat/history/'+cid).json())==2
    client.post('/api/v1/chat/signout'); signup(client,'other@example.com')
    assert client.get('/api/v1/chat/history/'+cid).status_code==404

def test_guest_history_denied(client):
    assert client.get('/api/v1/chat/history').status_code==401

def test_database_health_uses_configured_session(client):
    assert client.get('/api/v1/database/health').json()=={'status':'ok','database':'connected'}
