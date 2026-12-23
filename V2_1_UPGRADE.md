# AI Business Mastermind v2.1.0 — adaptive intelligence release candidate

## Architecture

The current cloud-ready source is the base. Existing Render/React/FastAPI, Groq/Ollama,
Pinecone, Tavily, TiDB/MySQL TLS, Brevo, login, chat persistence, attachments, and
snapshot scripts remain in place. No database migration or re-embedding is required.

* Response-intent controller selects brief/standard/deep and workflow, roadmap,
  comparison, summary, or natural response format independently of the agent route.
* Unified synthesis uses one evidence workspace with flexible report sections.
  A single semantic review checks material accuracy and deliverable coverage. One
  bounded repair can replace only flagged sections or add missing deliverables,
  followed by review. Unsupported sections are withheld; provider failure retains
  completed excerpts and Python calculations, not imagined research.
* Existing router and task graph remain; common plans are constructed from the
  router's task/query decisions without a redundant planning call. Source restrictions
  remain enforced. Automatic retrieval may use existing BM25/graph indexes if present.
* Typed Decimal order-economics calculations support explicitly stated INR/order
  price, gross margin, costs, volume, customer acquisition share, demand decline
  and bounded volume-growth forecast. Unknown costs/assumptions remain explicit.
  Other calculation types use the existing safe finance toolkit. Forecasts are
  conditional and do not claim real cash-flow projections.
* Groq gets provider-specific errors and a single bounded retry for certain
  transient non-streaming connection/HTTP failures; 429 is not repeatedly retried.
* The existing legacy synthesis pipeline remains available via a feature flag.

The report is buffered until checked; the UI still receives progress events.
A simple direct response can stream as before. Provider failures, weak evidence,
quota restrictions, long full-document tasks, and local model context limitations
can still cause partial results. Semantic reviews are not independent fact certification.

## Upgrade procedure — preserve the existing Git project

1. Stop local backend and frontend. Back up your current project and data.
2. In PowerShell, from the existing Git repository, run `git status`.
   Do not overwrite uncommitted work. Create a branch, e.g. `git switch -c v2.1-upgrade`.
3. Extract this ZIP to a temporary directory. Copy the contents of the
   AI-Business-Mastermind directory into your existing repository. Do not copy
   over .env or delete .git, storage, knowledge_base or any existing private data.
   This source-only ZIP deliberately has no .env, .git, .venv, node_modules, data
   snapshots, PDFs or compiled output. It preserves the existing source layout.
4. Keep all local and Render credentials and provider settings. Change APP_VERSION
   to 2.1.0 in the existing environment. The optional settings below are safe defaults
   for the new runtime, not a replacement .env.

```dotenv
APP_VERSION=2.1.0
UNIFIED_SYNTHESIS_ENABLED=true
CLOUD_RESPONSE_MAX_TOKENS=5000
CLOUD_EVIDENCE_CHAR_BUDGET=18000
MAX_LLM_CALLS=9
```

Existing environment values override defaults. Nine is a request cap, not an
API quota or guaranteed call count. Normal collaborative cases aim for 3–5 LLM
requests; repairs or long document analysis may use more. Deep output is targeted
at the configured CLOUD_RESPONSE_MAX_TOKENS (default 5000 completion tokens); local models
remain constrained by OLLAMA_NUM_CTX. Very large reports may need multiple turns.
Do not change Pinecone index or embedding provider. On Render keep
PINECONE_INDEX=mastermind-cloud-vectors, EMBEDDING_PROVIDER=pinecone,
the existing embedding model and namespace, Groq credentials/model, MYSQL_SSL=true,
TiDB settings and Brevo settings. Local configuration may retain Ollama and local MySQL.

5. Test (Windows PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest backend/tests -q
python -m evaluations.run --offline
cd frontend
npm ci
npm run build
cd ..
docker build -f infra/Dockerfile.backend -t ai-business-mastermind:v2.1.0 .
```
Run the normal local backend/frontend commands already documented in README.
No actual secret or paid API call is required for the regression tests.

6. Inspect changes with `git status --short` and `git diff --stat`.
   Stage intended source changes (exclude .env, storage, node_modules and private
   files). Commit and push the branch, then merge into the Render-connected branch
   after review. Do not commit any credentials.
7. Keep the Render startup command already configured for this deployment:
```sh
/bin/sh -c 'python -m scripts.init_db && python -m scripts.rag_cloud_snapshot restore && exec uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --workers 1'
```
This is a Linux container command, not a Windows PowerShell command.
Do not change your existing Render service or cloud database. Check deploy logs,
health version 2.1.0, provider groq, embedding_provider pinecone, both restored
local indexes, and actual live login/OTP, documents and chat.

## Rollback

If the new writer behaves poorly, set UNIFIED_SYNTHESIS_ENABLED=false on Render
and redeploy to use the legacy architecture; or revert the upgrade commit. Keep
database and vector data unchanged. No destructive schema changes introduced.
Restore existing env variables if changed.

## Release validation and limitations

Run the existing regression tests and new `test_v21_architecture.py`.
Historical synthesis-protocol mocks explicitly exercise the preserved legacy
path; the new suite exercises unified generation, graph integration, calculation
accuracy, conditional results, selective repair, strict-source behavior, depth
and provider failures. Local SQLite-index checks require a restored index.
No private credentials were read or used to run real cloud queries.

The target >9/10 requires a separate, blinded human-scored comparison using live
responses; test pass rate is not LLM accuracy. Use the independent benchmark in
`evaluations/v21_live.py` with deliberate limits to respect quotas. Outputs are
stored locally and must not be committed. Evaluate factual accuracy (25),
coverage (20), relevance/usefulness (20), grounding (15), arithmetic/logical
consistency (10), actionability (5), clarity (5), normalized for applicable criteria.
Hard failure: fabricated evidence, critical wrong calculation, unauthorized source,
or a misleading assertion that failed research succeeded. Score manually.
Do not automatically use the same model's self-review as release accuracy.

Known gaps: the old BM25 snapshot has partial document coverage; this package
does not re-index or rebuild it. Some finance requests still depend on model
bindings; richer accounting/cash-flow models require explicit typed inputs.
Full document summary uses the existing bounded batch pipeline. Provider quota,
free Render memory/cold-start limits and model JSON behavior require live tests.
