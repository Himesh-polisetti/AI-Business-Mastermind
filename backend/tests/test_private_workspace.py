import asyncio
import io
import json
import shutil
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import create_engine, inspect, select, text

from backend.app.agents import nodes, router
from backend.app.api.routes import chat
from backend.app.database.models import PrivateDocument
from backend.app.services.private_documents import extract, retrieve
from scripts.init_db import upgrade

API = "/api/v1/chat"


def post_file(client, name, data, **form):
    response = client.post(API + "/attachment", files={"file": (name, data)}, data=form)
    assert response.status_code == 200, response.text
    return response.json()["document"]


def signup(client, email="workspace@example.com"):
    r = client.post(API + "/signup", json={"name":"Founder", "email":email, "password":"test-password-123"})
    assert r.status_code == 202, r.text
    assert client.post(API + "/signup/verify", json={"challenge_id":r.json()["challenge_id"], "code":client.test_mailbox[email][-1]}).status_code == 200


def ask(client, **kwargs):
    resp = client.post(API + "/ask", json={"question":"Find the projected revenue", **kwargs})
    assert resp.status_code == 200, resp.text
    result = json.loads(resp.text.splitlines()[-1])
    assert "answer" in result, result
    return result


def test_pdf_late_page_retrieval():
    import pymupdf
    pdf = pymupdf.open()
    for n in range(15):
        page = pdf.new_page()
        for line in range(18):
            page.insert_text((60, 70 + 22*line), "General operational context and routine business notes " + str(n))
    page = pdf.new_page()
    page.insert_text((60, 70), "Projected revenue for the Zephyr contract is INR 923456.")
    data = pdf.tobytes()
    pdf.close()
    doc = extract("forecast.pdf", data).model_dump()
    assert sum(len(c["text"]) for c in doc["chunks"]) > 6500
    result = retrieve([doc], "What is the Zephyr projected revenue?")
    assert "923456" in result[0]["text"]
    assert "page 16" in result[0]["source"]


@pytest.mark.parametrize("filename,data,expected", [
    ("notes.txt", b"Projected revenue 12345", "12345"),
    ("notes.md", b"# Budget\nProjected revenue 12345", "12345"),
    ("report.csv", b"metric,value\nrevenue,12345", "12345"),
    ("report.json", b'{"revenue":12345}', "12345"),
])
def test_text_formats(filename, data, expected):
    assert expected in extract(filename, data).chunks[0].text


def test_office_formats():
    from docx import Document
    from openpyxl import Workbook
    from pptx import Presentation
    doc = Document()
    doc.add_paragraph("Revenue 923456")
    b = io.BytesIO()
    doc.save(b)
    assert "923456" in extract("report.docx", b.getvalue()).chunks[0].text
    wb = Workbook()
    wb.active.title = "Finance"
    wb.active.append(["Revenue", 923456])
    b = io.BytesIO()
    wb.save(b)
    result = extract("report.xlsx", b.getvalue())
    assert "923456" in result.chunks[0].text and "Finance" in result.chunks[0].location
    slides = Presentation()
    slide = slides.slides.add_slide(slides.slide_layouts[0])
    slide.shapes.title.text = "Projected Revenue 923456"
    b = io.BytesIO()
    slides.save(b)
    assert "923456" in extract("report.pptx", b.getvalue()).chunks[0].text


@pytest.mark.skipif(not shutil.which("tesseract"), reason="Tesseract binary not installed")
def test_image_ocr():
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (900, 160), "white")
    font = ImageFont.truetype("DejaVuSans.ttf", 46)
    ImageDraw.Draw(image).text((20, 30), "Revenue 923456", fill="black", font=font)
    b = io.BytesIO()
    image.save(b, format="PNG")
    result = extract("receipt.png", b.getvalue())
    assert "923456" in result.chunks[0].text


def test_vision_optional(client, monkeypatch):
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (60, 60), "white").save(b, format="PNG")
    monkeypatch.setattr(chat.get_settings(), "ollama_vision_model", "test-local-vision")
    generator = AsyncMock(return_value={"content":"White square diagram"})
    monkeypatch.setattr(chat.OllamaService, "generate", generator)
    doc = post_file(client, "diagram.png", b.getvalue(), image_mode="vision")
    assert "White square" in doc["chunks"][0]["text"]
    assert generator.call_args.kwargs["model"] == "test-local-vision"
    assert generator.call_args.args[0][-1]["images"]


def test_project_documents_move_rename_and_isolation(client, monkeypatch):
    seen = []
    async def stream(state, stream_mode="updates"):
        seen.append(state["private_documents"])
        yield {"synthesis":{"final_answer":"Received", "route":"agent"}}
    monkeypatch.setattr(chat.business_graph, "astream", stream)
    signup(client)
    project = client.post(API+"/projects", json={"name":"Fish", "description":"Coastal shop"}).json()
    other = client.post(API+"/projects", json={"name":"Bakery"}).json()
    doc = post_file(client, "private.txt", b"Projected revenue 923456")
    cid = ask(client, project_id=project["id"], attachments=[doc])["conversation_id"]
    assert "923456" in seen[-1][0]["chunks"][0]["text"]
    files = client.get(API+"/files", params={"project_id":project["id"]}).json()
    did = files[0]["id"]
    assert files[0]["filename"] == "private.txt"
    assert client.get(API+"/files", params={"project_id":other["id"]}).json() == []
    ask(client, project_id=other["id"], use_saved_documents=True)
    assert seen[-1] == []
    ask(client, project_id=project["id"], use_saved_documents=True)
    assert seen[-1][0]["filename"] == "private.txt"
    assert client.patch(API+"/history/"+cid, json={"title":"Fish market analysis"}).json()["title"] == "Fish market analysis"
    assert client.patch(API+"/history/"+cid, json={"project_id":other["id"]}).status_code == 200
    assert client.get(API+"/files", params={"project_id":project["id"]}).json() == []
    assert client.get(API+"/files", params={"project_id":other["id"]}).json()[0]["id"] == did
    client.post(API+"/signout")
    signup(client, "separate@example.com")
    assert client.get(API+"/files", params={"project_id":other["id"]}).status_code == 404
    assert client.delete(API+"/files/"+did).status_code == 404
    assert client.patch(API+"/history/"+cid, json={"title":"Intruder"}).status_code == 404
    assert client.post(API+"/ask", json={"question":"hi","project_id":other["id"]}).status_code == 404
    client.post(API+"/signout")
    assert client.post(API+"/signin", json={"email":"workspace@example.com","password":"test-password-123"}).status_code == 200
    assert client.delete(API+"/projects/"+other["id"]).status_code == 200
    assert next(c for c in client.get(API+"/history").json() if c["id"]==cid)["project_id"] is None
    assert client.get(API+"/files", params={"conversation_id":cid}).json()[0]["id"] == did
    assert client.delete(API+"/files/"+did).status_code == 200
    assert client.get(API+"/files", params={"conversation_id":cid}).json() == []


def test_guest_does_not_save_documents(client, monkeypatch):
    async def stream(state, stream_mode="updates"):
        assert state["private_documents"]
        yield {"synthesis":{"final_answer":"Received"}}
    monkeypatch.setattr(chat.business_graph, "astream", stream)
    doc = post_file(client, "guest.txt", b"guest secret")
    assert ask(client, attachments=[doc])["conversation_id"] is None
    with chat.get_session_factory()() as db:
        assert not list(db.scalars(select(PrivateDocument)))
    assert client.get(API+"/projects").status_code == 401


def test_document_worker_uses_all_extracted_chunks(monkeypatch):
    doc = extract("long.txt", ("routine operational notes "*1000+"unique Zephyr revenue 923456").encode()).model_dump()
    state = {"question":"Zephyr revenue", "resolved_request":"Zephyr revenue",
             "private_documents":[doc], "document":"available"}
    result = asyncio.run(nodes.worker({"id":"t1","agent":"document","task":"Zephyr revenue"}, state, []))
    assert "923456" in result["items"][0]["text"]
    # Routing is now model-driven; mock the semantic decision, not a live Ollama call.
    generate = AsyncMock(return_value={"content": json.dumps({
        "route": "agent", "intent": "document",
        "request": "Summarize this file", "agents": ["document"]
    })})
    monkeypatch.setattr(router.OllamaService, "generate", generate)
    routed = asyncio.run(router.route({**state, "question": "summarize this file"}))
    assert routed["decision"]["agents"] == ["document"]
    generate.assert_awaited_once()
    prompt = json.loads(generate.call_args.args[0][-1]["content"])
    assert prompt["latest"] == "summarize this file"
    assert prompt["attachment_present"] is True
    assert prompt["attachment_names"] == ["long.txt"]
    assert "923456" not in json.dumps(prompt)  # Never copy private chunks into routing.


def test_whole_summary_visits_every_chunk(monkeypatch):
    doc = extract("long.txt", ("data line words "*400).encode()).model_dump()
    calls = []
    async def fake_ask(prompt, **kwargs):
        calls.append(prompt)
        return {"content":"Section summary"}, False
    monkeypatch.setattr(nodes, "ask", fake_ask)
    result = asyncio.run(nodes.worker({"id":"t1","agent":"document","task":"summarize"},
        {"question":"Summarize","private_documents":[doc],"full_document_summary":True}, []))
    assert len(result["items"]) == (len(doc["chunks"])+3)//4
    assert f"chunk {len(doc['chunks'])}" in calls[-1]


def test_full_summary_limit(client):
    doc = extract("long.txt", ("data line words "*3000).encode()).model_dump()
    response = client.post(API+"/ask",json={"question":"Summary","attachments":[doc],"document_mode":"full_summary"})
    assert response.status_code == 422
    assert "24 chunks" in response.json()["detail"]


def test_upgrade_preserves_old_conversation():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE users (user_id VARCHAR(36) PRIMARY KEY)"))
        conn.execute(text("CREATE TABLE conversations (conversation_id VARCHAR(36) PRIMARY KEY, user_id VARCHAR(36), title VARCHAR(200))"))
        conn.execute(text("INSERT INTO conversations VALUES ('old','u1','Existing conversation')"))
    upgrade(engine)
    upgrade(engine)
    assert "project_id" in {c["name"] for c in inspect(engine).get_columns("conversations")}
    with engine.connect() as conn:
        assert conn.execute(text("SELECT title, project_id FROM conversations WHERE conversation_id='old'")).one() == ("Existing conversation", None)
    engine.dispose()


def test_real_graph_private_document_answer_without_web(client, monkeypatch):
    # This fixture uses the previous release's wire protocol; exercise its compatibility switch.
    from backend.app.core.config import get_settings
    legacy_settings = get_settings().model_copy(update={"unified_synthesis_enabled": False})
    monkeypatch.setattr(nodes, "get_settings", lambda: legacy_settings)
    from backend.app.services.research import ResearchService
    from backend.app.services.rag import RAGService
    from backend.app.services.llm import OllamaService
    async def generate_response(messages, *, purpose, **kwargs):
        if purpose == "router":
            assert kwargs.get("schema") is not None
            return {"content": json.dumps({
                "route": "agent", "intent": "document",
                "request": "Find the projected revenue", "agents": ["document"]
            })}
        if purpose == "synthesis":
            # The final answer must depend on actual retrieved evidence.
            assert "923456" in messages[-1]["content"]
            return {"content": "Zephyr revenue is 923456, based on the uploaded file. [E01]"}
        if purpose == "relevance_check":
            return {"content": '{"passes":true,"feedback":""}'}
        raise AssertionError(f"Unexpected LLM call: {purpose}")

    generate = AsyncMock(side_effect=generate_response)
    web = AsyncMock(side_effect=AssertionError("Private document query must not require web search"))
    shared = AsyncMock(side_effect=AssertionError("Private document query must not query shared Pinecone"))
    monkeypatch.setattr(OllamaService, "generate", generate)
    monkeypatch.setattr(ResearchService, "search", web)
    monkeypatch.setattr(RAGService, "search", shared)
    doc = post_file(client, "forecast.txt", ("Background operational notes. "*400+"Zephyr revenue 923456").encode())
    result = ask(client, attachments=[doc])
    assert "923456" in result["answer"]
    assert result["route"] == "agent"
    assert any(s["type"] == "document" and "forecast.txt" in s["title"] for s in result["sources"])
    assert "923456" in generate.call_args.args[0][-1]["content"]
    assert [call.kwargs["purpose"] for call in generate.await_args_list] == ["router", "synthesis", "relevance_check"]
    web.assert_not_awaited()
    shared.assert_not_awaited()
