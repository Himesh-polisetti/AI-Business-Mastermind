# AI Business Mastermind – v1.4.0 LLM-only routing upgrade

This release builds on v1.3.0 Email OTP. All previous application features remain: SMTP signup, guest chat, projects, multi-format files, Pinecone, Tavily and LangGraph.

## Upgrade your existing installation

1. Stop the backend and frontend; back up the project and MySQL database.
2. Extract the archive and overlay its contents into your existing project root. Preserve `.env`, `.venv`, `.git`, knowledge PDFs, SQLite RAG index and MySQL database. The old unused `backend/app/agents/intent_policy.py` may remain during an overlay; remove it if desired (nothing imports it).
3. Optionally set `APP_VERSION=1.4.0`, `OLLAMA_ROUTER_NUM_PREDICT=650` in your existing .env. No new dependencies, model downloads or Pinecone re-ingestion. Default router remains 2B to fit RTX 2050; optionally set `OLLAMA_ROUTER_MODEL=qwen3.5:4b-q4_K_M` for stronger but slower local routing. Single-model mode uses the primary model. 
4. Memory is stored in the existing assistant message metadata JSON column. No new column/table is required when upgrading from v1.3.0. Older installations must run the existing additive migrations with `python -m scripts.init_db` and set up SMTP following [Email verification](docs/EMAIL_VERIFICATION.md).
5. Run from the project root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest evaluations.test_llm_routing -v
python -m evaluations.run --routing-only
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal from the project root:

```powershell
cd frontend
npm install
npm run dev
```

## Verify the actual model

Start a new chat: "I want to start a business in Vizag", then "budget is 50000 and skills were i can cook". Expect a direct conversational response that acknowledges both facts. Follow up with "what ideas fit me?" and later "actually budget is 80000". Ask for current competition/demand when ready to research. The route badge should show llm, not deterministic; the RAG badge should appear only when strategy retrieval runs.

All semantic choices now come from the LLM. The 11 offline contract tests use mocked responses, not a live local model. Live semantic accuracy, full integration and latency still require testing on the target computer. Small models can still misunderstand requests, omit or mis-extract memory fields or over-route; do not interpret schema validation as factual verification. Memory is conversation-scoped and model-extracted, not an authoritative financial profile. Guest memory is lost when the current browser chat is cleared. Context remains bounded. Explicit opt-outs and separation of private facts rely on the LLM's adherence to prompts; avoid confidential details in web research. 
No paid APIs are added. Every message now incurs local router inference; route retries and selected evidence retrieval can add latency.

## Fresh setup

Follow [README.md](README.md) and [EMAIL_VERIFICATION.md](docs/EMAIL_VERIFICATION.md) for dependencies, database setup, SMTP and optional RAG indexing.

## Features and limits

| Feature | Implementation | Cost / latency |
|---|---|---|
| Chat rename | PATCH existing conversation title; no auto-title LLM | Negligible |
| Project folders | Create, edit, delete, move; MySQL ownership; optional project details used as chat context | Negligible |
| PDF / Office / CSV / JSON / text | Extract all readable text to page/table/row/slide-labeled chunks | CPU + local storage; no extraction LLM |
| Image OCR / scanned PDF | Tesseract; OCR on up to 20 image-based nearly textless PDF pages | CPU; slower for scans |
| Visual analysis | Explicit local Ollama image request | Additional inference; may spill to CPU / swap models on 4 GB VRAM |
| Private file retrieval | BM25 ranks all chunks in selected scope; five evidence excerpts by default | No embeddings, Pinecone writes, or external search required |
| Full summary | Opt-in sequential 4-chunk batches (24 chunks max) plus answer synthesis | Up to six additional LLM calls; can take minutes |

Upload size: 15 MB per file, up to four files per message; extracted text is bounded to 2 million characters, up to 3,500 chunks per file, and PDFs to 1,000 pages. Oversize files are rejected with a message rather than silently cut at 6,500 characters. Saved-scope retrieval supports at most 20 distinct files and 12,000 chunks at a time. Split unusually large assets, or attach only the files you need. Guest reuse supports up to four files in one chat. Text files should use UTF-8. Old binary Office formats (.doc/.xls/.ppt), archives, video and audio are not supported.

The normal path is retrieval across the full **extracted** content, not sending every page to the LLM. Broad overview questions use evenly spaced samples; precise questions use BM25 query matching. BM25 may miss synonyms and non-English queries. Large-file exhaustive summaries are intentionally not automatic. The full-summary mode is lossy and bounded to keep the 4GB GPU usable. It is rejected above the cap. Shorten the request or split the file if the existing five-minute chat timeout is exceeded.

Extraction is text-oriented: embedded Office images, complex slide shapes, formula recalculation, handwriting and elaborate table layout are not guaranteed. For image-only PDFs, OCR requires Tesseract; skipped scan pages are reported. Verify extracted figures and model-generated vision descriptions independently.

## Data model and privacy

- `projects`: project_id, user_id, name, description, created_at.
- `conversations.project_id`: nullable. Existing chats remain under Your chats.
- `private_documents`: document_id, conversation_id, filename, SHA-256, JSON chunks, warnings, created_at. The original file is not retained. SHA-256 prevents duplicate storage within a conversation during normal sequential uploads and deduplicates project retrieval.
- Only authenticated users can manage project and saved document records. Moving a chat moves its file scope. Deleting a folder leaves its chats and files unassigned. Deleting a saved file removes the stored chunks, not earlier answers that cited it.
- A successful signed-in chat turn stores the extracted chunks. Select **Use saved project/chat files in next answer** to retrieve them on future turns; the control resets after each successful answer. New chats inside the project can access its files when explicitly selected. Project details are shared context; there is no automatic cross-chat transcript summary.
- Guests keep extracted files only in browser memory; uploads are not stored in MySQL or shared Pinecone. Guests can clear files or start a fresh chat. Reloading the page clears guest state.
- Private graph requests disable LangSmith tracing. Search queries may be sent to Tavily during explicitly requested live research, so never include sensitive data in web research. Keep `LANGSMITH_TRACING=false` for private sessions. The local prototype is not a production security boundary, DLP system, or data-retention compliance solution.

## Verification

Run from the project root:

```powershell
python -m compileall -q backend scripts
python -m pytest backend/tests -q
cd frontend
npm run build
```

Tests cover parser formats, a PDF answer found on a later page beyond 6,500 characters, local OCR, mocked vision, full-summary limits, old-schema migration, project ownership, chat rename and move, guest non-persistence, saved document retrieval and mocked real LangGraph flow. The existing 55-PDF local-index smoke test requires your private knowledge folder and built SQLite index. Live Windows/MySQL, Ollama GPU, Pinecone and Tavily calls were not run in the packaging environment. Visual frontend browser testing was blocked by a missing browser executable, but the Vite production build passed.

Suggested Git message: `Add project workspaces, editable chat titles and private multi-format document analysis`
