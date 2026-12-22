# v1.6 production-oriented architecture

```mermaid
flowchart TD
  U[React chat + explicit source mode] --> API[FastAPI auth, session isolation, request checks]
  API --> C[Bounded context resolution]
  C --> P[Source policy + capability hints]
  P --> R[Semantic router and decision validator]
  R -->|Invalid or ambiguous| R2[One retry / alternate model]
  R2 --> R3[Validated route or safe fallback]
  R --> R3
  R3 -->|Direct| D[Direct generation]
  R3 -->|Specialists| G[LangGraph plan and bounded DAG executor]
  G --> T[Tool policy gate]
  T --> W[Tavily]
  T --> K[Adaptive RAG: Pinecone / BM25 / Graph]
  T --> F[Deterministic finance]
  T --> A[Private file retrieval]
  W --> E[Request-local evidence IDs]
  K --> E
  F --> E
  A --> E
  E --> S[Grounded synthesis]
  D --> Q[Quality gate]
  S --> Q
  Q -->|Pass| O[Buffered answer + references]
  Q -->|One repair| S
  Q -->|Unavailable or rejected| X[Explicit limitation]
```

## Implemented design

- reliability/context.py: separates latest message, resolved pending task and
  relevant recent turns. A small deterministic resolver handles short confirmations
  and location replies; semantic router handles other cases. No separate LLM per turn.
- reliability/policy.py: explicit source modes and recognized affirmative/negative
  natural-language constraints, plus conservative domain capability hints. Router can
  select semantic tools but cannot override recognized prohibitions. Planner and
  worker enforce policy, with source evidence checks before synthesis.
- agents/router.py: validates structured route and agent eligibility; escalation on
  invalid/ambiguous results; direct/single/planned normalization. Mandatory source
  mode survives bad router JSON. Explicit contradictory requirements block.
- agents/task_plan.py and nodes.py: bounded DAG, parallel retrieval, one
  opportunity task downstream of prior evidence, finance calculator using confirmed
  inputs, per-task timeouts, bounded retrieval retries and one answer repair.
- services/llm.py: existing centralized Ollama gateway, pooled HTTP connections,
  model fallback and telemetry; deterministic temperature on structured decisions.
  Generation limits derived from configured context and route.
- services/rag.py: preserves existing dense/sparse fusion and embeddings.
  Explicit vector mode is dense only, graph mode is graph only, and strict modes
  reject unavailable modes. RAG logs accepted counts; no re-ingestion.
- reliability/evidence.py: exact evidence IDs, source validation, citation existence
  and unsupported URL checks; final display maps IDs to actual source metadata.
  A semantic reviewer checks relevance/faithfulness/completeness, not an infallible
  verifier. Strict source-bound answers fail closed when evidence or review is missing.
- reliability/finance.py: finance-only requests with structured inputs are rendered
  directly from the calculator, no LLM arithmetic or transcription.
- reliability/security.py: bounded per-process request rate limiting in production,
  content-length admission checks, existing cookie security, CORS and ownership checks.
  Existing opt-in LangSmith traces remain disabled for attached private documents.
- evaluations/reliability.py: reproducible small routing, retrieval and E2E reports,
  with optional model selection, measured latency and pass/fail results.
- infra/, compose.yaml and CI: example single-host container deployment, same-origin
  reverse proxy, health check, CI backend tests and frontend build.

## Operational limits and staging checklist

This is a release candidate, not certified production software. Preserve the
working MySQL implementation instead of imposing a new database migration; in-process
caches and rate limits remain single-worker by design. LangGraph state is request-scoped,
with existing persisted chat history/business memory; durable cross-restart workflow
checkpointing, distributed workers/concurrency, separate episodic memory, Redis,
PostgreSQL migrations and full Prometheus/Grafana dashboards are deferred until
there is a need and a deployment environment to verify them.

Natural-language policy parsing is bounded and cannot recognize every paraphrase or
resolve every reference. Typed source controls are authoritative for supported
modes. Exact citation ID existence does not prove claim entailment; semantic review
is model-dependent. The reviewer is not an independent ground-truth oracle. No
guaranteed zero hallucinations or 95% live accuracy is claimed.

Before public use:
- Test live Ollama and Pinecone, Tavily and SMTP, signed-in MySQL ownership and
  backups/restore, plus the exact regression queries and held-out human-reviewed set.
- Test load, memory/VRAM, timeouts, token budgets and cancellation. Single process
  limits are insufficient across multiple replicas; use ingress rate limits and
  identity-scoped quotas if scaling.
- Set production HTTPS at a trusted reverse proxy, configure secure cookies,
  allowed origins and trusted proxy handling, cap request body sizes at the proxy
  including chunked requests, configure secret rotation and disable debug access.
  The provided Docker compose is localhost-only development scaffolding, not a
  public TLS deployment. Existing local MySQL and Ollama must be reachable from
  containers; configure host networking/firewall, do not expose them publicly.
- Apply a real threat model, dependency audit, data retention/deletion policy, log
  access control, document prompt-injection testing and independent security review.
- Docker build/run, public TLS, scaling, monitoring dashboards and real credentials
  are not tested in this environment. On Linux ensure the non-root backend user can
  access mounted storage. On Windows prefer the documented direct setup.

## Release thresholds (not yet achieved/verified)
100% defined critical policy, financial and regression tests; >=95% independently
reviewed routing and context examples; >=90% retrieval Hit@5 and faithfulness on
labeled evaluation set; no unsupported required-source claims in tested scenarios;
latency and resource budgets measured on target hardware. Build the broader
evaluation suite gradually with human-reviewed and separate held-out examples.
