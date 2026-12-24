# Business Strategy Assistant

**AI Business Mastermind | Multi-agent business intelligence and strategic decision support**

![Version](https://img.shields.io/badge/version-2.1.0-blue)
![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)
![React](https://img.shields.io/badge/React-frontend-61DAFB)
![License](https://img.shields.io/badge/license-Apache%202.0-blue)

## Overview

Business Strategy Assistant is an AI-powered application designed to help entrepreneurs, small businesses and decision-makers develop actionable business strategies. It combines agentic AI application strategies, live market research, retrieval-augmented generation (RAG), deterministic financial calculations and contextual reasoning within a conversational workspace.

Rather than relying on a single language-model response, the application selects appropriate capabilities for each request, gathers relevant evidence, performs supported calculations and synthesizes recommendations with explicit assumptions and limitations. It supports both cloud inference and local-first development.

The primary objective is **business strategy and decision support**, with financial analysis serving as a supporting capability rather than replacing professional financial advice.

## Key capabilities

- Business planning, market analysis, customer acquisition, competitive positioning and operational recovery strategies.
- Five specialist agents for market research, strategy, finance, document analysis and opportunity evaluation.
- Structured semantic routing, dependency-aware planning and bounded parallel execution.
- Pinecone-first knowledge retrieval, iterative vector search and optional legacy hybrid and graph retrieval.
- Deterministic financial calculations, typed financial inputs, scenario analysis and restricted custom arithmetic.
- Adaptive evidence-aware synthesis, claim checks, report completeness checks and partial-response recovery.
- Live web research through Tavily, with source and evidence presentation.
- Streaming responses using Server-Sent Events (SSE), agent execution indicators and timing information.
- Private document analysis, saved project files, conversation history and business context.
- Email-verified registration, authenticated workspaces and guest conversations.
- Light and dark themes and Markdown-based answer presentation.

## System architecture

```mermaid
flowchart TD
    U[User] --> UI[React and Vite workspace]
    UI --> CF[Cloudflare Pages API proxy]
    CF --> API[FastAPI backend on Render]
    API --> CTX[Conversation context and request controls]
    CTX --> R[Semantic router]
    R -->|Direct or clarification| G[Response generation]
    R -->|Specialist request| P[Task planner and LangGraph orchestration]
    P --> M[Market agent]
    P --> S[Strategy agent]
    P --> F[Finance agent]
    P --> D[Document agent]
    P --> O[Opportunity agent]
    M --> T[Tavily research]
    S --> V[Pinecone retrieval]
    F --> C[Deterministic calculation engine]
    D --> X[Document extraction and retrieval]
    O --> E[Opportunity comparison]
    T --> Q[Evidence and calculation synthesis]
    V --> Q
    C --> Q
    X --> Q
    E --> Q
    Q --> H[Claim checks and report integrity]
    H --> G
    G --> SSE[SSE response delivery]
    SSE --> UI
    API <--> DB[(MySQL)]
    API --> MAIL[Brevo or SMTP]
    R -.-> L[Configurable LLM provider]
    G -.-> L
```

The diagram represents the logical cloud deployment and major execution paths. Not every request invokes every agent or validation stage. Local development uses the Vite proxy instead of Cloudflare Pages.

## AI application strategies

### 1. Semantic routing and adaptive orchestration

The router produces a structured decision describing the appropriate response path, selected specialists, retrieval mode and relevant conversation context. Python validates the decision and applies source constraints, tool availability and execution budgets. Simple conversational requests bypass unnecessary specialist execution; complex requests may use a dependency-aware task plan.

| Specialist | Responsibility |
| --- | --- |
| Market | Live market information, competition and external research |
| Strategy | Knowledge-backed recommendations and business planning |
| Finance | Structured calculations, financial diagnosis and scenarios |
| Document | Evidence extraction from private uploaded documents |
| Opportunity | Comparison and evaluation of business opportunities |

### 2. Retrieval-augmented generation

The normal Automatic and Knowledge Base paths use Pinecone dense retrieval. Bounded iterative retrieval can refine evidence when additional context is required. SQLite FTS5 BM25, reciprocal rank fusion and knowledge-graph retrieval remain available for explicit legacy retrieval modes; they are not automatically used for every request.

Retrieval is subject to relevance thresholds, evidence budgets and source restrictions. Missing evidence is surfaced rather than treated as verified knowledge.

### 3. Financial reasoning and deterministic calculations

The financial reliability layer separates supported arithmetic from natural-language generation. It includes typed order and volume economics, financial context extraction, scenario calculations and restricted Decimal-based custom expressions. Supported follow-ups can reuse recent user-provided figures and corrections.

Examples include revenue projections, cost breakdowns, unit economics, budget allocation and sensitivity analysis. Assumptions and illustrative scenarios should be distinguished from measured market data. Incomplete cost information limits any net-profit estimate.

### 4. Evidence-aware synthesis and reliability

Complex requests can use adaptive section planning, unified synthesis, claim-level evidence checks, targeted review and bounded repair. Report-integrity checks can identify certain missing sections and contradictions. Recovery paths can preserve supported calculations and provide a partial report when generation or retrieval fails.

Request-level LLM, retrieval and web-call budgets limit unbounded execution. These mechanisms improve reliability but do not guarantee factual accuracy, complete coverage or correct interpretation of every request.

### 5. Provider abstraction

| Provider | Role |
| --- | --- |
| Cloudflare Workers AI | Cloud inference for routing, generation and structured reasoning |
| Ollama | Local inference, optional local embeddings and vision |
| Groq | Alternative cloud inference provider |

Workers AI supports a default model and optional primary and secondary model overrides. With no secondary configured, routing and generation use the primary model. Provider selection is configurable; HTTP failures do not automatically trigger cross-provider failover.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Frontend | React 18, Vite 6, JavaScript, CSS, React Markdown, remark-gfm |
| Backend | Python, FastAPI, Uvicorn, Pydantic |
| AI orchestration | LangGraph, structured LLM routing and task planning |
| Inference | Cloudflare Workers AI, Ollama, Groq |
| Retrieval | Pinecone, SQLite FTS5 BM25, knowledge graph |
| Database | MySQL, SQLAlchemy |
| Research | Tavily API |
| Email | Brevo API or SMTP |
| Document processing | Multi-format text extraction, optional Tesseract OCR and local vision |
| Streaming | Server-Sent Events |
| Infrastructure | Cloudflare Pages, Render, Docker, Nginx |
| Observability and testing | Structured logs, optional LangSmith, pytest, Node test runner, GitHub Actions |

## Project structure

```text
AI-Business-Mastermind/
├── backend/
│   ├── app/
│   │   ├── agents/          # Routing, planning, state and orchestration
│   │   ├── api/routes/      # Chat, health and other route modules
│   │   ├── core/            # Configuration, caching, logs and telemetry
│   │   ├── database/        # Models, sessions and repositories
│   │   ├── reliability/     # Financial reasoning, evidence and recovery
│   │   ├── schemas/         # Request and response schemas
│   │   ├── services/        # LLM, RAG, research, documents and email
│   │   └── main.py          # FastAPI entry point
│   └── tests/
├── frontend/
│   ├── functions/api/       # Cloudflare Pages API proxy
│   ├── src/                 # React workspace and presentation
│   ├── tests/
│   └── package.json
├── docs/                    # Architecture and setup documentation
├── evaluations/             # Routing and reliability evaluations
├── infra/                   # Dockerfiles and Nginx configuration
├── scripts/                 # Database setup and knowledge ingestion
├── .github/workflows/       # CI configuration
├── .env.example
├── compose.yaml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Local installation

### Prerequisites

- Python 3.11+ (Python 3.12 recommended)
- Node.js 20+ and npm
- MySQL database
- Credentials for the selected inference, retrieval, research and email services
- Ollama and Tesseract only when using the corresponding local features

### 1. Create the Python environment

Run from the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

Create a local configuration file if one does not already exist:

```powershell
Copy-Item .env.example .env
```

Never overwrite an existing `.env` without backing up its settings.

### 2. Configure environment variables

The following is a cloud-oriented example. Replace placeholders privately and retain other relevant defaults from `.env.example`.

```dotenv
APP_NAME=Business Strategy Assistant
APP_ENV=development

MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=<your-password>
MYSQL_DATABASE=ai_business_mastermind
MYSQL_SSL=false

LLM_PROVIDER=cloudflare
CLOUDFLARE_ACCOUNT_ID=<your-account-id>
CLOUDFLARE_API_TOKEN=<your-token>
CLOUDFLARE_MODEL=@cf/openai/gpt-oss-20b
CLOUDFLARE_PRIMARY_MODEL=
CLOUDFLARE_SECONDARY_MODEL=
UNIFIED_SYNTHESIS_ENABLED=true
FINANCE_DYNAMIC_ENABLED=true

EMBEDDING_PROVIDER=pinecone
PINECONE_API_KEY=<your-key>
PINECONE_INDEX=mastermind-vectors
PINECONE_NAMESPACE=shared-business-knowledge
PINECONE_EMBEDDING_MODEL=llama-text-embed-v2

TAVILY_API_KEY=<your-key>

EMAIL_PROVIDER=brevo
BREVO_API_KEY=<your-key>
BREVO_FROM_EMAIL=<verified-sender-email>
BREVO_FROM_NAME=Business Strategy Assistant
SIGNUP_OTP_SECRET=<generated-secret>

CORS_ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

Use a model available in your Workers AI account. The example model is the repository template default, not a guarantee of the live deployment's current model. Ensure the Pinecone index is compatible with the selected embedding model and that existing vectors use the same embedding space. Configure database TLS as required by your host.

Generate an OTP secret locally:

```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

For local inference, set `LLM_PROVIDER=ollama` and configure the Ollama model variables in `.env.example`. If using the default local models:

```powershell
ollama pull qwen3.5:4b-q4_K_M
ollama pull qwen3.5:2b-q4_K_M
ollama pull nomic-embed-text
```

For Groq, set `LLM_PROVIDER=groq` and configure `GROQ_API_KEY` and `GROQ_MODEL`.

Check the effective provider without printing secrets:

```powershell
python -c "from backend.app.core.config import get_settings; print(get_settings().llm_provider)"
```

### 3. Initialize the database

Create the database using `scripts/create_database.sql` in your MySQL client for a new installation. Then run:

```powershell
python -m scripts.init_db
```

Back up an existing database before applying schema updates. The financial reliability patch itself does not require a new schema migration.

### 4. Prepare the knowledge base

Configure an existing populated Pinecone index, or ingest your authorized knowledge documents using the repository's ingestion scripts. See [Pinecone migration](docs/PINECONE_MIGRATION.md) for details. Do not rebuild an existing compatible cloud index solely for the reliability update.

For optional legacy local BM25 and graph indexes:

```powershell
python -m scripts.build_rag_indexes --max-pages 60
```

### 5. Start the backend

```powershell
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

### 6. Start the frontend

In a separate terminal:

```powershell
cd frontend
npm ci
npm run dev
```

| Service | Local URL |
| --- | --- |
| Application | http://localhost:5173 |
| Backend | http://127.0.0.1:8000 |
| Swagger UI | http://127.0.0.1:8000/docs |
| Health | http://127.0.0.1:8000/api/v1/health |
| Detailed health | http://127.0.0.1:8000/api/v1/health/details |
| Database health | http://127.0.0.1:8000/api/v1/database/health |

## Cloud deployment

| Service | Deployment responsibility |
| --- | --- |
| Cloudflare Pages | React frontend and same-origin API proxy |
| Render | FastAPI application |
| Cloudflare Workers AI | Cloud LLM inference |
| MySQL | Persistent application data |
| Pinecone | Shared vector knowledge base |
| Tavily | Live web research |
| Brevo | Transactional verification emails |
| GitHub | Version control and deployment integration |

### Backend — Render

Configure the backend service with the repository's Python dependencies and private environment variables. A Python-service start command is:

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT
```

For a Docker deployment, the repository also provides `infra/Dockerfile.backend`. Configure production database connectivity, provider credentials and `APP_ENV=production`. Verify the health endpoints before connecting the frontend.

### Frontend — Cloudflare Pages

| Setting | Value |
| --- | --- |
| Root directory | `frontend` |
| Build command | `npm run build` |
| Build output directory | `dist` |
| Environment variable | `RENDER_BACKEND_URL` = deployed backend origin |

The Pages Function in `frontend/functions/api/[[path]].js` forwards `/api` requests to Render and preserves streaming response bodies. It returns a structured 503 response when the backend is unavailable or returns an unexpected HTML page.

Set the correct backend URL in the Pages environment. Configure production CORS origins where applicable. Keep provider credentials exclusively on the backend.

When automatic Git deployment is enabled, pushing to the configured production branch triggers a new deployment. Frontend-only changes do not require a backend code change, although hosting services may still rebuild based on their configured triggers.

## API reference

The main application mounts the chat, health and database-health routers. The following are selected active endpoints under `/api/v1`:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Service health |
| GET | `/health/details` | Detailed diagnostics |
| GET | `/database/health` | Database connectivity |
| POST | `/chat/signup` | Start email-verified registration |
| POST | `/chat/signup/resend` | Resend verification code |
| POST | `/chat/signup/verify` | Complete verification |
| POST | `/chat/signin` | Sign in |
| POST | `/chat/signout` | Sign out |
| GET | `/chat/me` | Current session |
| POST | `/chat/ask` | Non-streaming answer |
| POST | `/chat/stream` | Streaming answer via SSE |
| POST | `/chat/attachment` | Process an attachment |
| GET | `/chat/history` | Conversation history |
| GET | `/chat/history/{cid}` | Retrieve a conversation |
| PATCH | `/chat/history/{cid}` | Update conversation metadata |
| GET / POST | `/chat/projects` | List or create projects |
| PATCH / DELETE | `/chat/projects/{pid}` | Update or remove a project |
| GET | `/chat/files` | List saved files |
| DELETE | `/chat/files/{did}` | Remove a saved file |

See `/docs` for request schemas and the complete active API contract.

## Workspaces and document analysis

Authenticated users can create business projects, organize conversations, rename chats and reuse saved extracted documents. Guest conversations do not persist chat or document data in MySQL.

The attachment workflow supports up to four files at a time, including PDF, DOCX, XLSX, PPTX, CSV, JSON, TXT, Markdown and common image formats. Retrieval selects relevant extracted chunks with available page, row or slide references. Optional full summaries are bounded and may omit details.

Scanned PDFs and image text require working OCR configuration. Non-text visual analysis depends on a compatible configured local vision model. Cloud text inference alone does not guarantee OCR or image-analysis support.

## Example use cases

| Request | Typical capability |
| --- | --- |
| Develop a six-week recovery plan for a clothing store | Strategy, market research and financial scenarios |
| Compare low-investment business opportunities | Opportunity evaluation and strategy |
| Calculate target revenue from daily customer volume | Deterministic financial reasoning |
| Analyze an uploaded business report | Private document retrieval and synthesis |
| Research competition in a specific locality | Live market research with source constraints |

## Security and privacy

- Email verification uses expiring codes, resend cooldowns and bounded attempts.
- Authenticated conversations and saved documents are scoped to their owners.
- Server-side credentials are configured through environment variables.
- Request size limits, production admission controls, security headers and CORS configuration are included.
- Structured logging includes secret-redaction mechanisms; LangSmith tracing is opt-in.
- Never commit `.env`, API tokens, private documents, database exports, virtual environments or dependency directories.

External inference and research services may receive information necessary for processing requests. Review provider policies before submitting confidential business data. The application is not represented as independently security-audited.

## Testing and validation

From the repository root with development dependencies installed:

```powershell
python -m pytest backend/tests -q
python -m evaluations.run --offline
python -m evaluations.recovery_replay
node --test frontend/tests/presentation.test.js
```

Frontend production build:

```powershell
cd frontend
npm ci
npm run build
```

Optional live checks (require credentials and consume provider quota):

```powershell
python -m backend.tests.live_cloudflare_smoke
python -m evaluations.recovery_replay --live
```

The reliability update's included verification notes report 374 backend tests, 20 routing evaluations, 10 frontend tests and a successful Vite build in its authoring environment. These are historical offline results, not independently rerun results for this checkout or proof of production behavior. Live evidence quality, latency and service availability must be tested separately.

## Current release and limitations

**v2.1.0 release candidate — Workers AI and financial reliability update**

This release extends unified synthesis with configurable Workers AI model roles, typed financial context, follow-up calculation recovery, bounded evidence comparisons and report-integrity checks.

- LLM outputs and retrieved sources can contain errors; important decisions require independent verification.
- Research snippets may be insufficient, undated or unrepresentative of local market conditions.
- Financial scenarios depend on the completeness and accuracy of inputs.
- Free-tier inference, research and hosting quotas may affect availability and latency.
- Cold starts can delay initial requests. An optional animated initialization indicator is a frontend presentation improvement, not a reduction in backend startup time.
- OCR and visual analysis depend on deployment-specific dependencies and model availability.

## Future improvements

- Improve research-source credibility and evidence ranking.
- Expand live regression coverage across business domains and model providers.
- Improve cold-start handling, latency and provider-quota visibility.
- Extend cloud document-processing support and financial reasoning coverage.

## Additional documentation

- [Reliability update](RELIABILITY_UPDATE.md)
- [v2.1 upgrade guide](V2_1_UPGRADE.md)
- [v2.0 architecture](docs/V2_ARCHITECTURE.md)
- [Production architecture](docs/PRODUCTION_ARCHITECTURE.md)
- [Email verification](docs/EMAIL_VERIFICATION.md)
- [Pinecone migration](docs/PINECONE_MIGRATION.md)
- [Validation report](docs/VALIDATION_REPORT.md)

## License

Licensed under the [Apache License 2.0](LICENSE).

## Author

**Polisetti Himesh**

Developed as an applied AI and full-stack engineering project focused on agentic workflows, reliable business reasoning and practical decision support.
