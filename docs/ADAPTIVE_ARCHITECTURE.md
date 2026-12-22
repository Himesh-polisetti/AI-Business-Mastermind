# v1.7 architecture and release scope

## Execution paths
- Supervisor: resolve current conversational task, enforce typed source mode, select minimal agents.
- Direct: optional real-time draft streaming; existing final review and source safeguards.
- Single specialist: existing compact plan/retrieval/synthesis/review path, safe excerpt fallback.
- Complex: existing validated DAG planner, bounded parallel Market/Strategy I/O, dependency execution,
  critic/retrieval retry **before** response generation. This avoids duplicate progressive sections.
- Default dense retrieval: vector, or agentic_vector with a bounded sufficiency/rewrite loop.
  Explicit legacy local graph/hybrid modes remain available via API; not exposed by default UI.
- Section planner: deterministic bounded grouping of chosen research tasks, up to 4 groups by default.
  No separate planning LLM call; group scopes come from the selected tasks and latest question.
- Evidence: request-local stable IDs, per-group ranking and approximate context budget. Evidence
  from forbidden sources is blocked; explicit missing source modes cannot silently substitute.
- Section validation: deterministic citation/URL/required-source and truncation checks, semantic
  review for grounded/financial/recommendation sections by default. Structured financial results
  rendered deterministically. Semantic judgement is not proof of factual correctness.
- Targeted recovery: at most one retry per section; accepted sections never regenerated because
  another section fails. A failed or unreviewable section returns labeled bounded original excerpts
  or an insufficient-evidence message. No rejected draft final.
- SSE: section frames display progressively and the done frame reconciles canonical references.
  Draft tokens only for direct answers and clearly labeled. On global timeout after an assessed
  section, the API preserves emitted content in a labeled partial done response.
- Telemetry: per-section status and duration, first accepted section timing, overall request
  stages, model switches, retrieval mode and citation/quality reasons. Raw judge feedback is not
  written by the new section diagnostic logger.

## Tradeoffs and constraints

The prior whole-answer discard was observable, but the user's exact live rejection reason was not
provided. This release addresses known rejection pathways (truncation, missing citations, semantic
rejection/outage, missing evidence, deadline) with regression tests. It is not a verified diagnosis
of the user's actual hardware run. It does not remove strict source constraints or mark an
unreviewed generated claim as validated. An optional deterministic-only section setting is labeled
limited checks. Context budgeting uses approximate character-to-token conversion. Results may
still lack topics, make incorrect claims, or suffer slow local inference. A section plan based on
agents is deliberately coarse to avoid an extra planner model call.

Direct/SSE drafts are provisional until final review; users can disable direct draft streaming.
Single-specialist answers remain whole-response checked. Full independent claim-level review,
universal deterministic verification of free-text financial claims, model-provider cloud
abstraction, multi-worker/distributed auth/rate-limiting and durable persistence of in-progress
work across process restarts are not implemented. SQLite legacy indexes and auth/database
behavior remain intact. No new SQL migration.

## Objective release gates (targets, not achieved live results)

1. Automated regression/CI suite: all tests except explicitly unavailable optional local fixtures.
2. Live routing: 95%+ on independently reviewed, held-out queries; explicit source constraints 100%.
3. Valid sources/citations and correct structured arithmetic: 100% of deterministic cases.
4. Failure recovery: emit only accepted content or clearly labeled excerpts; preserve successful
   sections under failed review and global timeout in regression cases.
5. Live workload: target 95% completed, reviewed complex responses (partial is not full success).
   Measure time to first useful section and total latency on the actual local hardware against v1.6.
6. Independent human assessment of material claims, completeness, source grounding and business reasoning.
7. Production deployment: validate Docker, TLS, auth isolation, rate limits, prompt injection,
   load testing, data protection, backup and rollback. No public release certification here.
