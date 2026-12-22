> v1.6 design and status: see [PRODUCTION_ARCHITECTURE.md](PRODUCTION_ARCHITECTURE.md). The following describes earlier baseline architecture.

# Architecture Overview

```mermaid
flowchart TD
    U[React + Vite UI<br/>SSE Progressive Rendering] -->|POST /api/v1/chat/stream| API[FastAPI + Lifespan + Security Headers]
    API --> TEL[RequestTelemetry + Structured Logging]
    API --> G[LangGraph Orchestrator]

    G --> LLMR[LLM Router: Intent + Memory + RAG Mode]
    LLMR --> VALID[Schema and tool availability validation]
    VALID -->|direct| QA[Quick Answer: Local conversational LLM]
    VALID -->|agent| MP[Moderate Plan]
    VALID -->|planned| PL[Planner + Dependency Repair]

    MP --> EX[Bounded Parallel Executor]
    PL --> EX

    EX --> M[Market Agent<br/>Tavily Web Research + Cache]
    EX --> S[Strategy Agent<br/>Execute LLM-selected RAG Mode]
    EX --> F[Finance Agent<br/>Deterministic Calculator]
    EX --> D[Document Agent<br/>Private Full-file Chunk Retrieval]
    EX --> O[Opportunity Agent<br/>Dependency-aware Comparison]

    S --> H[Hybrid RAG<br/>Pinecone Dense + SQLite FTS5 BM25 + RRF]
    S --> KG[Graph RAG<br/>SQLite Entity-Relation BFS]
    S --> AR[Selective Agentic RAG<br/>Sufficiency Check + Query Refinement]

    H --> SYN[Synthesis Agent<br/>Evidence Dedup + URL Guard + Streaming]
    KG --> SYN
    AR --> SYN
    M --> SYN
    F --> SYN
    U -->|Upload| PARSE[Local File Parsers / OCR / Optional Vision]
    PARSE --> PRIV[Extracted Page / Row / Slide Chunks]
    PRIV --> D
    D --> SYN
    O --> SYN

    SYN -->|complex| CR[Critic + Bounded Retry]
    CR -->|retry failed tasks| EX
    CR --> DONE[SSE Done: Answer + Sources + Timing]
    SYN -->|moderate| DONE
    QA --> DONE

    DONE --> U
    API <--> DB[(MySQL: Accounts, Chats, Memory Metadata, Projects, Private Chunks)]
    DB -->|Owner + Project / Conversation Scope| D
    API <--> OLL[Ollama Pooled Client + Semaphore]
```

## Intent and evidence gates

Every message is classified by the local LLM. It selects the minimum useful route, resolves follow-ups, extracts memory updates and chooses a RAG mode. Python checks schema, agent availability, task counts and dependency constraints only. It does not guess semantic intent from keywords. The signed-in conversation's last saved memory is included independently of recent dialogue; guest memory stays in the browser conversation. If routing fails twice, the system reports that research was not performed.

## Key Architectural Upgrades

- **Telemetry & Performance:** Request-scoped `RequestTelemetry` records every stage (`router`, `planner`, `ollama_load`, `ollama_generate`, `embedding`, `pinecone_retrieval`, `bm25_retrieval`, `graph_retrieval`, `rag_total`, `agentic_rag`, `tavily_research`, `agent_*`, `synthesis`, `critic`, `retry`, `total_api_ms`), cache hits/misses, token counts, and model switches.
- **LLM-only Routing:** Every query invokes structured routing; direct responses use a separate local conversational answer call. Invalid decisions get one bounded retry using JSON mode; inference failures can switch to the alternate configured model; no deterministic agent selection.
- **Advanced RAG (Zero Extra DB Servers):**
  - **Hybrid RAG:** Cached Pinecone dense vector search + persistent SQLite FTS5 BM25 index (`storage/rag_index.sqlite`, built read-only from the 55 PDFs) fused via weighted Reciprocal Rank Fusion (RRF), with automatic in-memory BM25 rescoring fallback.
  - **Graph RAG:** SQLite-backed entity/relationship graph with bounded multi-hop BFS traversal and page-level citations.
  - **Agentic RAG:** Selective iterative retrieval triggered only on complex queries, with deterministic sufficiency checks and strict iteration caps.
  - **Tavily Web Research:** Kept strictly separate in the Market Agent with HTTP pooling, retries, and TTL caching.
- **Streaming UX:** Real-time Server-Sent Events (`POST /api/v1/chat/stream`) deliver `status`, `agent`, `retrieval`, `sources`, `token`, `done`, and `error` frames. `POST /api/v1/chat/ask` remains backward-compatible (NDJSON by default, SSE when `Accept: text/event-stream` or `?stream=sse`).

## Trust Boundaries

- User uploads are size-checked (15 MB per file), format-restricted, and parsed locally. Extracted chunks for signed-in accounts are stored in MySQL under the originating conversation; project retrieval joins through owned conversations. Guest chunks are not persisted.
- Conversations and history are strictly scoped by authenticated `user_id` ownership checks.
- Unauthenticated legacy routes remain intentionally unmounted in `backend/app/main.py`.
- Retrieved passages, web content, and history are treated as untrusted data, and generated URLs are validated against retrieved evidence.
- Private document graph requests additionally disable tracing; ordinary LangSmith tracing is strictly disabled unless both `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are explicitly configured.
