# AI Business Mastermind v2.0.0 upgrade

This is a production-oriented release candidate, not a certified production deployment. The automated local regression suite validates tool behavior with simulated provider responses. It does not establish your local model's live accuracy or availability.

## Upgrade from v1.7 (Windows)

1. Stop the backend and frontend. Back up your MySQL database, previous project and private files. Extract this ZIP into a new directory.
2. Copy your existing **.env** into the new project root privately. Do not copy keys into .env.example, source control, logs or a ZIP. Rotate any keys/passwords previously shared.
3. Keep your existing Pinecone index and namespace:

```dotenv
PINECONE_INDEX=mastermind-vectors
PINECONE_NAMESPACE=shared-business-knowledge
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
RAG_TOP_K=5
```

Do not re-ingest the existing 23,108 vectors. The old empty business-knowledge index is not required. The correct environment variable is PINECONE_INDEX, not PINECONE_INDEX_NAME. This release does not modify the remote DB. Use the embedding model that originally indexed your documents; dimension alone is not enough for compatibility.

4. Edit existing values (do not append duplicate definitions) and add new settings:

```dotenv
APP_VERSION=2.0.0
ADAPTIVE_SECTIONS_ENABLED=true
CLAIM_AWARE_ENABLED=true
ADAPTIVE_RETRIEVAL_ENABLED=true
RETRIEVAL_MAX_ATTEMPTS=2
RETRIEVAL_CANDIDATE_K=10
MAX_LLM_CALLS=18
MAX_PINECONE_CALLS=6
MAX_WEB_CALLS=6
FINANCE_DYNAMIC_ENABLED=true
SECTION_NUM_PREDICT=720
SECTION_MAX_COUNT=4
SECTION_MAX_REPAIRS=1
SECTION_REVIEW_MODE=grounded
OLLAMA_NUM_CTX=4096
OLLAMA_KEEP_ALIVE=10m
OLLAMA_MAX_CONCURRENCY=1
AGENT_PARALLEL_LIMIT=2
CHAT_REQUEST_TIMEOUT_SECONDS=600
```

Retain the existing MySQL, SMTP, auth, Pinecone, Tavily and model configuration. For limited VRAM, optionally use OLLAMA_SINGLE_MODEL_MODE=true to reduce model swaps; benchmark quality and latency. 600 seconds is an upper deadline, not a promise of instant completion. Increase context only if hardware can handle it. Existing Tesseract configuration is optional for OCR, not chat or RAG. Keep users' existing private upload files and storage only if needed. Local hybrid/graph indexes aren't needed for normal automatic mode.

5. In PowerShell at the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m scripts.init_db
python -m pytest backend/tests -q
python -m evaluations.run --offline
ollama list
python -m evaluations.router_smoke
```

6. Start backend in terminal 1:
```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Start frontend in terminal 2:
```powershell
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173. Check http://127.0.0.1:8000/api/v1/health. For production operations remove --reload and follow infra/ and the existing deployment guide.

## Live acceptance, after dependencies are working

Run at project root:
```powershell
python -m evaluations.reliability --suite adaptive --output v2-live-report.json
```

This deliberately long test uses actual configured local Ollama, Pinecone and Tavily. It reports whether the expected agents, source types, exact revenue calculations, actionable recommendations and complete source checks succeeded. A useful partial answer is reported separately; it does not count as a full release-gate pass. Offline tests are not live-provider tests. Other suites: routing, retrieval, e2e. They consume API quota.

Automatic-mode manual test:

> I run a coconut oil processing business in Srikakulam. My monthly revenue fell from INR 4.5 lakh to INR 2.8 lakh. Raw material costs increased 25%, inventory is not selling, customers do not return and distributors pay late. Fixed costs are INR 1.2 lakh per month and working capital is INR 3 lakh. Diagnose the root causes, compare current market conditions and competitors, prioritize practical recovery steps, assess financial implications and develop a 90-day action plan. Separate confirmed findings, assumptions and information I must verify.

Expect (if available): market, strategy, finance, opportunity; web and Pinecone retrieval; revenue change −INR 170,000 and −37.7778%; no invented profit or local demand numbers; targeted recovery steps; partial coverage explicitly labeled if evidence insufficient. Assessed sections appear progressively. The exact selected agents and answer depend on runtime input, retrieved evidence, and local model.

Custom arithmetic test:

> I produce 120 units per day, operate 26 days per month, lose 8% to wastage and sell saleable units for ₹150 each. Calculate estimated saleable monthly revenue.

Expected arithmetic: 430,560 INR, using a conditional dynamic formula (not a verified forecast). If model cannot map the inputs, report the missing binding rather than inventing an answer. A registered formula needs no Pinecone chunk for arithmetic. 

Strict source test:
> Using Pinecone only, explain business opportunity screening criteria with document names and page references. Do not use web search.

Expect only Pinecone calls, no Tavily, no unsupported source substitution. If sources are unavailable, the answer states this explicitly.

## Rollback controls

Set CLAIM_AWARE_ENABLED=false to use the retained v1.7 section pipeline and ADAPTIVE_RETRIEVAL_ENABLED=false to use legacy retrieval. Set FINANCE_DYNAMIC_ENABLED=false to disable model-proposed arithmetic; structured inputs and explicitly paired revenue change are still supported. Keep default v2 settings for the intended improvements. Earlier upgrade documents are historical. No new MySQL schema migration is required specifically by v2.0; init_db remains safe intended schema setup for older versions.

See docs/V2_ARCHITECTURE.md and docs/VALIDATION_REPORT.md.
