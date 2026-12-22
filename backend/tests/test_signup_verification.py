"""Signup verification with a fake SMTP transport, no real emails sent."""
from datetime import timedelta
from unittest.mock import MagicMock

import pytest
from pydantic import SecretStr
from sqlalchemy import select, func, inspect

from backend.app.api.routes import chat
from backend.app.database.models import User, ChatCredential, ChatSession, PendingSignup, SignupThrottle, utc_now
from backend.app.services import signup_email

BASE = "/api/v1/chat"
EMAIL = "new-founder@example.com"
ACCOUNT = {"name":"Founder", "email":EMAIL, "password":"strong-password-123"}


def start(client, email=EMAIL):
    return client.post(BASE + "/signup", json={**ACCOUNT, "email":email})


def verify(client, challenge, code):
    return client.post(BASE + "/signup/verify", json={"challenge_id":challenge,"code":code})


def counts():
    with chat.get_session_factory()() as db:
        return tuple(db.scalar(select(func.count()).select_from(model)) for model in (User, ChatCredential, ChatSession))


def edit_pending(**changes):
    with chat.get_session_factory()() as db:
        pending = db.get(PendingSignup, EMAIL)
        for key, value in changes.items():
            setattr(pending, key, value)
        db.commit()


def test_only_verified_code_creates_account(client):
    r = start(client)
    assert r.status_code == 202
    data = r.json()
    assert data["verification_required"] and data["expires_in"] <= 600
    assert set(data) == {"verification_required","challenge_id","expires_in","resend_after"}
    assert counts() == (0,0,0)
    assert not client.cookies.get("abm_session")
    assert client.get(BASE + "/me").json() is None
    assert client.post(BASE + "/signin", json=ACCOUNT).status_code == 401
    code = client.test_mailbox[EMAIL][-1]
    with chat.get_session_factory()() as db:
        p = db.get(PendingSignup, EMAIL)
        assert p.code_hash != code and len(p.code_hash)==64
        assert p.password_hash != ACCOUNT["password"]
        assert p.challenge_hash != data["challenge_id"]
    wrong = "999999" if code != "999999" else "888888"
    assert verify(client,data["challenge_id"],wrong).status_code == 400
    assert counts() == (0,0,0)
    assert verify(client,data["challenge_id"],code).json() == {"name":"Founder"}
    assert counts() == (1,1,1)
    assert client.get(BASE + "/me").json() == {"name":"Founder"}
    assert verify(client,data["challenge_id"],code).status_code == 410
    with chat.get_session_factory()() as db:
        assert db.get(PendingSignup,EMAIL) is None
    client.post(BASE + "/signout")
    assert client.post(BASE + "/signin",json=ACCOUNT).status_code == 200


def test_resend_cooldown_old_code_and_expiry(client,monkeypatch):
    r = start(client); challenge=r.json()["challenge_id"]
    old = client.test_mailbox[EMAIL][-1]
    new = "000001" if old != "000001" else "000002"
    monkeypatch.setattr(chat,"make_code",lambda:new)
    assert client.post(BASE+"/signup/resend",json={"challenge_id":challenge}).status_code == 429
    edit_pending(resend_after=utc_now()-timedelta(seconds=1),expires_at=utc_now()-timedelta(seconds=1))
    assert verify(client,challenge,old).status_code == 410
    assert client.post(BASE+"/signup/resend",json={"challenge_id":challenge}).status_code == 202
    assert client.test_mailbox[EMAIL][-1] == new
    assert verify(client,challenge,old).status_code == 400
    assert counts()==(0,0,0)
    assert verify(client,challenge,new).status_code==200


def test_five_wrong_attempts_lock_code(client):
    challenge=start(client).json()["challenge_id"]
    actual=client.test_mailbox[EMAIL][-1]
    wrong="111111" if actual!="111111" else "222222"
    for _ in range(5):
        assert verify(client,challenge,wrong).status_code==400
    assert verify(client,challenge,actual).status_code==429
    edit_pending(resend_after=utc_now()-timedelta(seconds=1))
    assert client.post(BASE+"/signup/resend",json={"challenge_id":challenge}).status_code==429
    assert counts()==(0,0,0)


def test_cross_challenge_binding(client):
    a = start(client).json()["challenge_id"]
    b_email="other@example.com"
    b = start(client,b_email).json()["challenge_id"]
    # Code is bound to its challenge; use a guaranteed wrong code for B.
    a_code=client.test_mailbox[EMAIL][-1]
    b_code=client.test_mailbox[b_email][-1]
    if a_code==b_code:
        a_code="000000" if b_code!="000000" else "000001"
    assert verify(client,b,a_code).status_code==400
    assert counts()==(0,0,0)
    assert verify(client,a,client.test_mailbox[EMAIL][-1]).status_code==200


def test_missing_smtp_fails_closed(client,monkeypatch):
    monkeypatch.setattr(chat,"get_settings",lambda:client.test_settings.model_copy(update={"smtp_host":""}))
    assert start(client).status_code==503
    assert counts()==(0,0,0)
    assert not client.test_mailbox
    assert client.get(BASE+"/me").json() is None


def test_smtp_failure_leaves_no_active_signup(client,monkeypatch):
    def fail(*args):
        raise OSError("SMTP unavailable")
    monkeypatch.setattr(chat,"send_signup_code",fail)
    assert start(client).status_code==503
    assert counts()==(0,0,0)
    with chat.get_session_factory()() as db:
        assert db.get(PendingSignup,EMAIL) is None
        assert db.scalar(select(func.count()).select_from(SignupThrottle))==2


def test_signup_reissue_invalidates_prior_challenge(client):
    first=start(client).json()["challenge_id"]
    first_code=client.test_mailbox[EMAIL][-1]
    assert start(client).status_code==429
    edit_pending(resend_after=utc_now()-timedelta(seconds=1))
    second=start(client).json()["challenge_id"]
    assert second!=first
    assert verify(client,first,first_code).status_code==410
    assert verify(client,second,client.test_mailbox[EMAIL][-1]).status_code==200


def test_email_hourly_limit(client):
    for i in range(signup_email.EMAIL_SEND_LIMIT):
        r=start(client)
        assert r.status_code==202, r.text
        edit_pending(resend_after=utc_now()-timedelta(seconds=1))
    assert start(client).status_code==429
    assert len(client.test_mailbox[EMAIL])==signup_email.EMAIL_SEND_LIMIT


def test_smtp_tls_before_login(client,monkeypatch):
    transport=MagicMock()
    smtp=transport.return_value.__enter__.return_value
    monkeypatch.setattr(signup_email.smtplib,"SMTP",transport)
    signup_email.send_signup_code(client.test_settings,EMAIL,"123456")
    calls=[c[0] for c in smtp.method_calls]
    assert calls.index("starttls") < calls.index("login") < calls.index("send_message")
    msg=smtp.send_message.call_args.args[0]
    assert msg["To"]==EMAIL and "123456" in msg.get_content()


def test_migration_creates_verification_tables():
    from sqlalchemy import create_engine
    from scripts.init_db import upgrade
    engine=create_engine("sqlite://")
    upgrade(engine)
    assert {"pending_signups","signup_throttles"} <= set(inspect(engine).get_table_names())
    upgrade(engine)
    engine.dispose()
