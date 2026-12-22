# AI Business Mastermind v1.7.0 — adaptive synthesis release candidate

This is an incremental upgrade of v1.6.0. Keep your old project and back up MySQL.
No re-ingestion, new Pinecone index, provider, or SQL migration is required.

## Windows installation

1. Extract into a **new directory**. Open the directory containing README.md in VS Code.
2. Copy your existing local .env (not into Git). Remove duplicate APP_VERSION lines and use
   APP_VERSION=1.7.0. Do not paste credentials into chat. If you previously exposed keys,
   rotate them in their respective services.
3. Preserve your existing Pinecone index, namespace and embedding model:

    PINECONE_INDEX=mastermind-vectors
    PINECONE_NAMESPACE=shared-business-knowledge
    OLLAMA_EMBEDDING_MODEL=nomic-embed-text

   v1.7 does not write to the index during queries. Existing chunks remain usable.
   Copy your knowledge_base folder/local SQLite indexes only if you need legacy explicit
   Hybrid/Graph RAG or later document ingestion. They are NOT needed for automatic Pinecone RAG.

4. Add the following new/changed environment variables (replace duplicates, other defaults work):

    APP_VERSION=1.7.0
    CHAT_REQUEST_TIMEOUT_SECONDS=600
    OLLAMA_TIMEOUT_SECONDS=300
    AGENT_PARALLEL_LIMIT=2
    OLLAMA_MAX_CONCURRENCY=1
    ADAPTIVE_SECTIONS_ENABLED=true
    SECTION_NUM_PREDICT=540
    SECTION_MAX_COUNT=4
    SECTION_MAX_REPAIRS=1
    SECTION_REVIEW_MODE=grounded
    STREAM_DIRECT_DRAFTS=true

   Existing .env settings override the new defaults. Keep the original router/primary model
   and measure before changing them. General streaming is draft-only; set STREAM_DIRECT_DRAFTS=false
   for fully buffered direct answers. Do not use SECTION_REVIEW_MODE=deterministic unless you
   want explicit limited-check status. Disabling adaptive sections is a compatibility switch.

5. Run in PowerShell from the project root:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements-dev.txt
    python -m scripts.init_db
    python -m pytest backend/tests -q
    python -m evaluations.run --offline
    python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

6. Start frontend in another terminal:

    cd frontend
    npm ci
    npm run dev

   Open http://localhost:5173. The browser request timeout allows the backend-configured
   maximum 900-second deadline plus a 30-second completion margin.

## Sources

Automatic selects needed agents and uses Pinecone dense/iterative retrieval by default.
Knowledge Base enforces Pinecone-only and disables web/private documents. Ask explicitly
for Agentic RAG within Knowledge Base to request iterative dense retrieval (if enabled).
Web Search only, Uploaded Documents only, and Direct Chat are typed restrictions.
The previous explicit vector/hybrid/graph/agentic API modes remain valid for compatibility.
Explicit incompatible source instructions are blocked rather than silently switching sources.

## Live evaluation and diagnosis

Run from the project root with Ollama and the configured services running:

    python -m evaluations.router_smoke
    python -m evaluations.reliability --suite routing --output routing-v17.json
    python -m evaluations.reliability --suite retrieval --output retrieval-v17.json
    python -m evaluations.reliability --suite e2e --output e2e-v17.json
    python -m evaluations.reliability --suite adaptive --output adaptive-v17.json

The new adaptive case describes the struggling coconut oil business without telling the router
which tool to use. It expects Market and Strategy, a dense Pinecone strategy, retrieved
web/knowledge sources and reviewed sections. A partial result fails this strict release case,
even if the application gracefully shows a useful partial answer. The evaluator is not a
scientific faithfulness benchmark; review actual evidence and answer relevance manually.
Live runs consume Pinecone/Tavily usage but do not write to the Pinecone index. Reports contain
answers and metadata; do not commit reports with private business content.

Check console events:
- router.done, executor.done, pinecone.query.completed/accepted
- section.repair, section.done (status and reason), chat.done
- chat.partial_timeout, if an assessed section survived a global timeout

In DevTools Network, inspect the final SSE done payload for quality_status, quality_errors,
sections, first_section_ms, rag_strategy, source_policy and timing. No credentials required
to share a sanitized diagnostic log.

## What to expect

A complex request emits assessed sections individually. A failed section gets at most one
targeted repair; after that, it returns labeled original excerpts or an insufficient-information
notice, not the rejected model draft. Partial responses are labeled. A missing source or
forbidden source is never silently replaced with unsupported general knowledge. Direct
unverified draft streaming is labeled separately and can be disabled in .env.
A single-specialist request retains the compact single-pass/review path; its final
fallback is also evidence-only when permitted. Existing explicit legacy RAG code is retained.

The system does not guarantee factually correct answers, complete reasoning, or a faster
wall-clock time. Section generation may increase the number of sequential LLM calls.
See docs/ADAPTIVE_ARCHITECTURE.md and docs/VALIDATION_REPORT.md for remaining release gates.
