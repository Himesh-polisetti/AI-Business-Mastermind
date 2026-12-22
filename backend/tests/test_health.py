from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_root_endpoint_returns_welcome_message() -> None:
    response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["message"] == "Welcome to AI Business Mastermind API"
    assert body["docs"] == "/docs"


def test_health_endpoint_returns_ok_status() -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "AI Business Mastermind"
    assert body["version"] == "0.9.0"
