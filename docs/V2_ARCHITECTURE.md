# v2.0: capability-aware, evidence-aware business intelligence

```mermaid
flowchart TD
 U[User and source mode] --> A[Auth, admission, request budget]
 A --> R[Context resolver, constrained semantic router and capability hints]
 R --> P[Bounded task planner]
 R --> D[Direct response]
 P --> M[Market: Tavily]
 P --> S[Strategy: Pinecone]
 P --> F[Finance: extract user inputs]
 P --> X[Private document]
 M --> W[Rank, deduplicate, targeted alternative search]
 S --> V[Dense candidates, topical and concept ranking, bounded alternatives]
 F --> T[Registered financial tool or restricted Decimal expression]
 T --> C[Calculated figures, missing input list]
 W --> E[Evidence IDs and scope]
 V --> E
 X --> E
 E --> O[Opportunity and strategy synthesis]
 C --> O
 O --> Q[Section planner and typed claims]
 Q --> J[Validate citations, numeric provenance and factual claims]
 J --> K[Retain valid findings; label conditional actions and limitations]
 C --> K
 K --> SSE[Progressive assessed sections, references and telemetry]
```

## Architecture decisions

- **Routing & planner:** reuse the validated LangGraph state machine, source policy, capability hints and dependency-aware task planner. Numeric business questions enable finance independently from whether KB documents cover that formula.
- **Parallel execution:** bounded independent network research; local text-model calls remain serialized by default so a small GPU is not overloaded. Dependency-sensitive work runs after its requirements. A failed specialist is not a reason to throw away successful work.
- **Retrieval:** default Automatic and Knowledge Base remain Pinecone-only on the RAG side (existing index/namespace). Tavily is separate live research. The default vector worker asks for up to 10 candidates, combines provider score with simple topical and related-concept similarity, deduplicates and retains five. Sparse exact terms are not mandatory. Weak first results trigger up to two configured queries total; multi-symptom requests can force a second conceptual query. Agentic vector uses bounded iterations and reranking. For web research, one alternative local or broader topic query may be attempted. The ranker and locality flags are heuristics, not a learned cross-encoder. Out-of-domain queries and false semantic matches remain possible. No automatic local BM25 or graph substitution. Automatic routing may select both web and Pinecone; alternative attempts stay within the selected providers. Explicit only-source modes never switch without user permission.
- **Finance:** extractor identifies exact supplied quantities, percentages, currencies, Indian scales and nearby context. Direct explicitly paired revenue decline computes even if Ollama is unavailable. Other tools use a compact structured tool plan that references supplied number IDs. Missing/invalid bindings are rejected; basic unit/period and mixed currency protections are enforced. Approved formulas cover revenue, changes, gross/operating profit, margin, break-even, ROI, working capital, cash flow, runway, turnover, payback and conditional scenario profit. Existing explicit structured financial inputs retain their original path. If no registered tool applies, an AST allowlist evaluates bounded Decimal arithmetic and elementary statistics (mean, sample stdev, min/max, sqrt/log, ceil, bounded integer powers). No arbitrary Python, subprocess, network, imports, indexing or attributes. Formulas and inputs are exposed. Model-proposed formula interpretation and binding are conditional, not verified just because arithmetic executes correctly. No automatic invented inputs or assumed profit. No general-purpose optimizer, unrestricted statistical package, or unrestricted code execution.
- **Claim-aware synthesis:** 3–5 concise claims per section. Facts must cite real request-scoped evidence IDs and only supported numbers. A fact-specific semantic reviewer may reject the unsupported claim, not the whole report. Recommendations are identified as proposals rather than quotations; conditional assumptions are labeled; gaps say what is absent. A valid recommendation need not literally appear in a chunk. Weak evidence or failure permits conditional recovery actions in Automatic, but never pretending they were verified current market facts. Explicit source-only requests are stricter. Dynamic calculation interpretation is provisional and code-supplied figures are rendered without asking the synthesis LLM to copy them. The final status distinguishes full checks from partial or source-unavailable. Evaluation suites outside the request path do not rewrite or block runtime answers.
- **Generation and latency:** bounded sections emitted after their checks as SSE events; direct chat can stream tokens. This avoids a single final giant report and preserves accepted sections across later section failures. Section validation requires a complete unit before display; it is deliberately not raw token streaming for complex report facts. Maximum four sections by default, shared provider call caps, deadlines, limited targeted repair. Timing retains real provider calls. Embedding, local OCR and DB operations still have their own time/resource controls, not the full same call budget. The request clock stops response work, not necessarily already-running remote requests.
- **Security & operations:** existing auth, OTP, MySQL, document scope, redaction, input limits and admission control remain; provider budget is process/request-local, not distributed quota management. Web alternatives redact common explicit credential/email/amount patterns, not a general DLP solution. Never put secrets or private documents into market queries. No keys included and no destructive vector operations in upgrade.

## Release checks and remaining risks

A small local 2B/4B model may still misroute, produce malformed claims, choose the wrong formula or misunderstand a source. The fact review is model-based and cannot prove factual accuracy. Broad web coverage is not local demand, and a missing source must stay missing. Large reports remain slower than direct chat; provider quotas and outages remain external limits. A production deployment needs live regression runs with representative labeled retrieval cases, load/soak tests, monitoring with latency and coverage thresholds, durable distributed rate limiting for multiple replicas, secret rotation, security review and human verification of high-impact recommendations and finance. No assurance of a flawless answer or unconditional production readiness is claimed.
