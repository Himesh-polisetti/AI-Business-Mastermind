# AI Business Mastermind v1.6.0 — release candidate

A reliability-focused upgrade of the user's v1.5.0 project, not a rewrite.
No migration from MySQL to PostgreSQL or re-ingestion into Pinecone is required.
Keep v1.5.0 and back up MySQL before upgrading. The old project remains untouched.

## Windows local setup

1. Extract this ZIP to a new folder and open the directory containing README.md in VS Code.
2. Copy your existing .env into this project. Change APP_VERSION=1.6.0 if present.
   Retain PINECONE_INDEX=mastermind-vectors, PINECONE_NAMESPACE=shared-business-knowledge,
   matching API keys, MySQL and SMTP settings. Do not copy secrets into shared ZIPs or Git.
3. Copy knowledge_base/ and storage/rag_index.sqlite from v1.5.0 if available and if
   no indexing process is running. Update any absolute paths in .env.
   Only rebuild local indexes if missing; do not re-ingest into Pinecone.
4. In PowerShell at the project root:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements-dev.txt
    python -m scripts.init_db
    # Only if the existing local SQLite RAG index is missing:
    # python -m scripts.build_rag_indexes --max-pages 60
    python -m pytest backend/tests -q
    python -m evaluations.run --offline
    python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

Use -c constraints-tested.txt with pip to try the exact direct dependencies used for
the Linux/Python 3.12 validation here. Windows Python 3.13 availability may differ.
Ensure MySQL and your existing Ollama models are running. In a second terminal:

    cd frontend
    npm ci
    npm run dev

Open http://localhost:5173. If port 8000 is blocked, use another free port and update
the backend proxy in frontend/vite.config.js.

## Verify the exact previously failing case

Select **Knowledge base only** or **Pinecone only** in the new Sources dropdown and ask:

> Using the internal knowledge base only, explain the business opportunity screening framework
> and feasibility criteria. Provide document names and page references. Do not use web search.

Expected: route=agent, strategy agent, retrieved evidence, IDs like [E01] plus exact document
paths/pages at the end. Pinecone-only mode calls dense retrieval directly; it cannot fall back
to BM25. Check pinecone.query.completed, pinecone.query.accepted, router.done,
the displayed quality status and sources. In Auto mode explicit source instructions are
recognized best-effort, and code enforces recognized constraints. The dropdown/API
source_mode is the reliable way to express a mandatory source selection.
Choose Automatic when switching to general conversation. Conflicting restrictions
return a clarification rather than selecting an unauthorized source.

## Live release checks

Run from the root with your .venv active and Ollama running:

    python -m evaluations.router_smoke
    python -m evaluations.run --routing-only
    python -m evaluations.reliability --suite routing --output routing-v16.json
    python -m evaluations.reliability --suite retrieval --output retrieval-v16.json
    python -m evaluations.reliability --suite e2e --output e2e-v16.json

Compare router models if the 2B still misses complex or ambiguous cases:

    python -m evaluations.reliability --suite routing --router-model qwen3.5:2b-q4_K_M --output routing-2b.json
    python -m evaluations.reliability --suite routing --router-model qwen3.5:4b-q4_K_M --output routing-4b.json

Set OLLAMA_ROUTER_MODEL=qwen3.5:4b-q4_K_M in .env only if your measured
quality/latency tradeoff warrants it; the existing 2B configuration is preserved.
When OLLAMA_SINGLE_MODEL_MODE=true the primary model overrides the router selection.

The old runner exercises 83 routing cases; new reliability runner adds 12 targeted
cases, two retrieval checks using known labels from your successful diagnostic, and four
end-to-end retrieval/generation scenarios. The labels cover only known passages, not
a comprehensive ground truth. These reports do not establish independent faithfulness
or production readiness. Add independently annotated cases and human review before
claiming a release target has been achieved. Live evaluations require your credentials
and models. Retrieval evals consume Pinecone RU but do not write to the index.

## Architecture and scope

See docs/PRODUCTION_ARCHITECTURE.md for implemented modules, explicit limitations,
and a deployment checklist. The code retains MySQL, FastAPI, LangGraph, React, Ollama,
Pinecone, SQLite FTS5/graph and Tavily. No new paid service or mandatory database.
