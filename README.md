# AI Business Mastermind

AI Business Mastermind is a local-first, multi-agent business intelligence assistant powered by **FastAPI**, **React + Vite**, **LangGraph**, **Ollama**, **Pinecone**, **SQLite FTS5 BM25 + Knowledge Graph**, **Tavily**, and **MySQL**.

**Current release: v2.1.0 release candidate** — adaptive response depth, unified evidence report, targeted review and typed order economics. See [v2.1 upgrade guide](V2_1_UPGRADE.md).

**Previous release: v2.0.0 release candidate** — claim-aware synthesis, adaptive retrieval, natural-language financial tool binding, safe custom formulas, bounded provider calls and progressive SSE. See [v2.0 upgrade and testing guide](V2_0_UPGRADE.md) before running.

Existing installation? Start with [V2_0_UPGRADE.md](V2_0_UPGRADE.md). Earlier upgrade files document historical releases only.

## Key Capabilities

- **Email-verified signup:** Six-digit emailed verification code with expiry, resend cooldown and bounded attempts. User and session are created only after verification. SMTP is configurable; guest access and existing accounts are preserved. See [Email verification setup](docs/EMAIL_VERIFICATION.md).


- **5 Specialist Agents:** Market (Tavily live research), Strategy (Pinecone dense/iterative RAG), Finance (structured tools, extracted user inputs and restricted Decimal expressions), Document (private uploaded reports), and Opportunity (dependency-aware idea comparison).
- **Constrained Semantic Routing & Orchestration:** Every message goes to the semantic router, which selects direct conversation, clarification, web search, knowledge-base RAG, or specialist tasks. The same call extracts memory updates and chooses RAG mode. Python validates schema, explicit source constraints, capability hints, tool availability and execution limits. Independent research tasks remain bounded and parallel.
- **Pinecone-first RAG:** Automatic and Knowledge Base modes use the existing dense index; Automatic may select bounded iterative dense retrieval. Local BM25 and Graph RAG are retained for backward-compatible explicit API modes only, not normal routing.
- **Adaptive synthesis:** Complex requests use a bounded section plan and claim-level checks. Unsupported facts are removed; conditional actions and deterministic calculations survive factual evidence gaps. Sections arrive through SSE as assessed, with explicit limitations.
- **Private multi-format documents:** Upload up to four files at once (PDF, DOCX, XLSX, PPTX, CSV, JSON, TXT, Markdown, PNG, JPEG, WebP, BMP, TIFF). Extract text across the file, retrieve relevant chunks with page/row/slide references, and optionally request a bounded full summary. OCR and local vision support scanned pages and images.
- **Project workspaces & editable chat titles:** Organize conversations into separate business projects, add project details, rename chats manually, move chats, and reuse or remove saved extracted documents. Guests remain supported without persistent chat or document storage.
- **Real-Time SSE Streaming:** Live draft tokens for direct chat and assessed-section delivery for complex reports, live agent execution badges, retrieval progress indicators, collapsible Sources & Evidence drawer, and per-response timing summaries via `POST /api/v1/chat/stream` (plus backward-compatible `POST /api/v1/chat/ask`).
- **Performance & Reliability:** Pooled Ollama/Tavily HTTP clients, Ollama timing telemetry (`load_duration`, prompt/eval counts, model switches), bounded TTL LRU caches (embeddings, RAG, web search), configurable `OLLAMA_KEEP_ALIVE` and `OLLAMA_SINGLE_MODEL_MODE`, MySQL connection pooling, structured logging with secret redaction, security headers, CORS, and strictly opt-in LangSmith tracing.

See [docs/V2_ARCHITECTURE.md](docs/V2_ARCHITECTURE.md) for v2.0 execution, source constraints, tradeoffs and release gates.

## Routing and evaluation

Each turn uses a structured LLM decision. For direct conversation, a separate local LLM answer call follows the compact routing decision, without retrieval or specialist synthesis. For specialist research, use only selected agents. The router resolves follow-ups and extracts user-provided budget, skills, location, resources, business idea, goals and constraints in the same call. Signed-in chat memory is stored in existing assistant message metadata, while guests keep memory in the current browser chat only. The RAG executor respects index availability and iteration limits.

| User request | Expected path |
|---|---|
| Can you help me to start a bussiness? | Direct clarification; router and conversational answer calls, no retrieval |
| Suggest three low-cost business ideas | Direct local LLM; no retrieval |
| Major markets in Vizag | Market agent only |
| How can I attract customers to my fish shop? | Strategy agent only |
| Full local feasibility study with costs and competition | Planner + relevant agents + bounded review |

Run `python -m unittest evaluations.test_llm_routing -v` for mocked offline contract checks, or `python -m evaluations.run --routing-only` for live model routing and memory evaluation. The evaluator requires exact agent sets and reports over-routing, missing agents, latency and model calls.

## Prerequisites

- Python 3.11+
- Node.js 20+
- MySQL & Ollama (`qwen3.5:4b-q4_K_M`, `qwen3.5:2b-q4_K_M`, `nomic-embed-text`)
- Pinecone and Tavily API keys

## Setup & Execution

### 1. Backend Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env   # Skip if .env already exists
```

Configure `.env` with your MySQL credentials, Pinecone/Tavily API keys, and Ollama tuning. For **4 GB VRAM / 16 GB RAM** systems (e.g., RTX 2050 Laptop):

```dotenv
OLLAMA_KEEP_ALIVE=10m
OLLAMA_MAX_CONCURRENCY=1
AGENT_PARALLEL_LIMIT=2
OLLAMA_SINGLE_MODEL_MODE=true   # Optional: avoid router/synthesis text-model swaps
```

### 2. Initialize or Upgrade MySQL

For a new database, run `scripts/create_database.sql`. For an existing database, back up first; the following command adds the new project and document tables and a nullable project ID to existing chats without recreating them:

```powershell
python -m scripts.init_db
```

### 3. Optional: Build Local BM25 & Knowledge Graph Indexes (Read-Only)

Not required for Automatic, Knowledge Base, or Agentic Vector modes. Only for explicit legacy local hybrid/graph modes. This reads your existing PDFs in `knowledge_base/` without modifying PDFs or touching Pinecone. Skip this if your existing local indexes are already available. The source archive does not include your private PDFs or local index.

```powershell
python -m scripts.build_rag_indexes --max-pages 60
```

Use `--max-pages 0` for full-page indexing of every large textbook if desired. Reruns are incremental and skip already-indexed documents.

### 4. Start Backend & Frontend

```powershell
# Terminal 1 (Backend)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 (Frontend)
cd frontend
npm install
npm run dev
```

| Service | URL |
| --- | --- |
| Chat UI | http://localhost:5173 |
| API Docs | http://127.0.0.1:8000/docs |
| Health | http://127.0.0.1:8000/api/v1/health |
| Detailed Diagnostics | http://127.0.0.1:8000/api/v1/health/details |
| Database Health | http://127.0.0.1:8000/api/v1/database/health |
| SSE Stream Endpoint | `POST /api/v1/chat/stream` |

## Using Projects and Attachments

- Sign in to create a project from the sidebar. Add a name and optional business details. Use **+ Chat** inside the project, or move an existing chat with its arrow icon. The pencil icon changes a chat title directly; no LLM call is made.
- Attach a report using the composer. Normal document retrieval searches across all extracted chunks and includes only relevant evidence in the prompt. After a successful signed-in answer, extracted chunks are saved in MySQL and can be selected for the next answer via **Use saved project/chat files**. Deleting a project unassigns its conversations rather than deleting them. Removing a saved file stops future retrieval; historical answers remain.
- In a guest chat the extracted documents remain in browser memory until cleared or the session is closed; the backend does not persist them.
- OCR is the default image mode. Install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) separately for scanned documents and images containing text. On Windows, if necessary, put the full installed `tesseract.exe` path in `.env`, for example:

```dotenv
TESSERACT_CMD=C:/Program Files/Tesseract-OCR/tesseract.exe
OCR_LANGUAGE=eng
OLLAMA_VISION_MODEL=qwen3.5:2b-q4_K_M
```

- Select **Visual analysis** for non-text photos, diagrams and charts. The configured local Ollama model must support image input. [Qwen3.5 2B's Ollama listing](https://ollama.com/library/qwen3.5:2b-q4_K_M) advertises vision, so the existing tag is the default; actual hardware availability and speed depend on your installed Ollama version and model. Leave the setting empty to disable vision. No new paid LLM service is required.
- **Full summary** is opt-in for up to 24 extracted chunks and makes up to six additional sequential local LLM calls. Larger files remain searchable in normal mode. This is a lossy summary, not a guarantee that all information is captured.

See [UPGRADE.md](UPGRADE.md) for exact upgrade steps, limits, and test coverage.

## Testing, Evaluation & Build

```powershell
# Backend tests
python -m pytest backend/tests -v

# Live semantic routing + local RAG benchmark
python -m evaluations.run

# Frontend production build
cd frontend
npm run build
```
