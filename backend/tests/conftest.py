import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database.base import Base
from backend.app.database import models  # noqa: F401 - registers ORM models with Base
from backend.app.database.dependencies import get_db
from backend.app.main import app


@pytest.fixture()
def client(monkeypatch):
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    Base.metadata.create_all(bind=test_engine)
    from backend.app.api.routes import chat
    monkeypatch.setattr(chat, "get_session_factory", lambda: TestingSessionLocal)
    from backend.app.core.config import get_settings
    from pydantic import SecretStr
    test_settings = get_settings().model_copy(update={
        "email_provider": "smtp",
        "smtp_security": "starttls",
        "smtp_host": "smtp.test.invalid",
        "smtp_username": "sender@example.com",
        "smtp_password": SecretStr("test-smtp-password"),
        "smtp_from_email": "sender@example.com",
        "signup_otp_secret": SecretStr("test-only-otp-secret-with-32-characters-abcdef"),
    })
    mailbox = {}
    monkeypatch.setattr(chat, "get_settings", lambda: test_settings)
    monkeypatch.setattr(chat, "send_signup_code", lambda settings, email, code: mailbox.setdefault(email, []).append(code))

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        test_client.test_mailbox = mailbox
        test_client.test_settings = test_settings
        yield test_client
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()
