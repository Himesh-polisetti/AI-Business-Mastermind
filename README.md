# AI Business Mastermind

AI Business Mastermind is an AI-powered business intelligence assistant designed to help entrepreneurs discover business opportunities, evaluate ideas, conduct market research and develop practical business strategies. It combines local language models, retrieval-augmented generation (RAG), live web research and adaptive agent orchestration in a conversational interface.

## Features

- **Business opportunity discovery:** Explore ideas based on budget, skills, location and available resources.
- **Adaptive agent orchestration:** Select direct responses, targeted agent execution or conditional planning based on query complexity.
- **Knowledge-based assistance:** Retrieve relevant business frameworks, industry knowledge and strategies from Pinecone.
- **Live market research:** Use Tavily to investigate current market conditions, competitors and suppliers.
- **Financial analysis:** Perform deterministic financial calculations using supplied inputs.
- **Document analysis:** Analyze uploaded business reports without adding private documents to the shared knowledge base.
- **Conversational interface:** Support guest access, authentication and persistent chat history for signed-in users.
- **Bulk PDF ingestion:** Index local business documents with page-level metadata, duplicate detection and incremental ingestion.

## Technology Stack

| Layer | Technology |
| --- | --- |
| Frontend | React, Vite |
| Backend | Python, FastAPI |
| Agent orchestration | LangGraph, LangChain |
| Local LLMs | Ollama, Qwen 3.5 (2B and 4B) |
| Embeddings | nomic-embed-text (768 dimensions) |
| Vector database | Pinecone |
| Relational database | MySQL |
| Web research | Tavily |
| Evaluation | pytest, local routing benchmark, optional LangSmith tooling |

## Architecture

```mermaid
flowchart TD
    U[React chat interface] --> API[FastAPI]
    API --> R[Adaptive router]
    R -->|Simple| D[Direct response]
    R -->|Moderate| T[Selected tasks]
    R -->|Complex| P[Conditional planner]
    P --> T
    T --> M[Market research]
    T --> K[Knowledge retrieval]
    T --> F[Financial calculations]
    T --> A[Document analysis]
    T --> O[Opportunity assessment]
    M --> W[Tavily]
    K --> E[Ollama embeddings]
    E --> V[Pinecone]
    W --> S[Response synthesis]
    V --> S
    F --> S
    A --> S
    O --> S
    S --> U
    D --> U
    API <--> DB[(MySQL)]
```

Simple requests bypass planning. Moderate requests use a small set of selected tasks, while complex requests can use dependency-aware planning. Independent network operations may execute concurrently; local model calls are serialized to manage memory consumption. Opportunity assessment is incorporated into final synthesis rather than requiring a separate model call.

## Getting Started

### Prerequisites

- Python 3.11 or later
- Node.js 20 or later (a version compatible with the installed Vite release)
- MySQL and Ollama
- Pinecone and Tavily API keys

### 1. Install backend dependencies

From the project root, using Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

If `.env` already exists, retain it instead of overwriting it.

### 2. Configure services

Update `.env` with your local MySQL credentials and API keys. The current configuration uses:

```dotenv
APP_VERSION=0.9.0
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_local_password
MYSQL_DATABASE=ai_business_mastermind
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_PRIMARY_MODEL=qwen3.5:4b-q4_K_M
OLLAMA_SECONDARY_MODEL=qwen3.5:2b-q4_K_M
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
OLLAMA_NUM_CTX=4096
PINECONE_API_KEY=your_pinecone_key
PINECONE_INDEX=mastermind-vectors
PINECONE_NAMESPACE=shared-business-knowledge
TAVILY_API_KEY=your_tavily_key
LANGSMITH_TRACING=false
```

Create a dense Pinecone index with 768 dimensions and cosine similarity, or reuse a compatible existing index. Never publish `.env` or real credentials.

### 3. Prepare Ollama and MySQL

Ensure Ollama is running and download the configured models:

```powershell
ollama pull qwen3.5:4b-q4_K_M
ollama pull qwen3.5:2b-q4_K_M
ollama pull nomic-embed-text
ollama list
```

Start MySQL and execute `scripts/create_database.sql` using a MySQL client, then initialize the tables:

```powershell
python -m scripts.init_db
```

### 4. Initialize the knowledge base

Load the bundled starter frameworks:

```powershell
python -m scripts.seed_knowledge
```

For the extended PDF knowledge base, place authorized PDF documents in a local directory organized by topic. Update `KNOWLEDGE_BASE` in `scripts/ingest_pdfs.py` to point to that directory, then run:

```powershell
python -m scripts.ingest_pdfs
```

The ingestion pipeline extracts text, creates overlapping chunks, generates embeddings and stores vectors with source metadata in Pinecone. Its local manifest tracks successfully indexed files; rerunning the script retries failed documents and skips completed ones. Scanned PDFs may require OCR, and changed documents may require manual removal of outdated vectors. Keep the manifest aligned with the target index and namespace.

Original PDFs are maintained separately from the repository. Existing indexed knowledge can be retrieved without access to the original PDF directory.

### 5. Run the application

Start the backend:

```powershell
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

In a separate terminal, start the frontend:

```powershell
cd frontend
npm install
npm run dev
```

| Service | URL |
| --- | --- |
| Chat interface | http://localhost:5173 |
| API documentation | http://127.0.0.1:8000/docs |
| API health | http://127.0.0.1:8000/api/v1/health |
| Database health | http://127.0.0.1:8000/api/v1/database/health |

## Example Queries

- I want to start a business with a budget of ₹50,000. What should I consider?
- How can I attract more customers to my retail shop?
- What are the major wholesale fish markets in Visakhapatnam?
- How do I calculate the break-even point for my business?
- Analyze the feasibility of a small food processing business.

## Testing and Evaluation

```powershell
python -m pytest backend/tests -q
python -m evaluations.run
```

The evaluation script benchmarks live local-model routing decisions and latency. Unit tests cover selected backend behavior, but do not establish end-to-end answer quality. Build the frontend with `npm run build` from the frontend directory.

## Limitations and Privacy

- This is a local development prototype, not a production-hardened service.
- Local model inference, context limits and external API latency can affect response time and quality. Progress updates are supported; true token streaming is not yet implemented.
- Retrieved documents and web results may be incomplete, outdated or inaccurate. Recommendations are not guarantees of profitability.
- Financial calculations depend on accurate, user-confirmed inputs. Report analysis is limited to extracted text; OCR is not supported.
- Keep tracing disabled for confidential data. Optional LangSmith integration requires appropriate instrumentation and consent before transmitting prompts or traces.
- Use only documents you are authorized to index and reuse. Do not commit private reports, API keys, local environment files or restricted source documents.

## Future Enhancements

- Real-time token streaming and inference performance optimization
- Per-response retrieval tracing and source visualization
- Improved retrieval diversity, ranking and evaluation
- Automatic ingestion retries and document replacement
- Production deployment and security hardening
