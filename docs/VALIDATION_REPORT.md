# v2.0.0 release-candidate validation

Executed in the Linux/Python 3.12 build environment:

| Check | Result |
| --- | --- |
| python -m pytest backend/tests -q | 150 passed, 1 skipped, 1 warning; 5 subtests passed |
| New v2.0 recovery regressions | 23 passed (included in 150) |
| python -m evaluations.run --offline | 18 passed |
| npm ci and npm run build | Passed (Vite production bundle) |
| Python compileall | Passed |
| Uvicorn startup + GET /api/v1/health | HTTP 200, version 2.0.0 |

New cases cover natural-language INR/lakh/crore extraction, paired revenue decline, custom formula
with percentage and units, registered break-even, basic statistics, unsafe expression rejection,
mixed currency and period mismatch, unknown number IDs, weak retrieval alternatives, deduplication,
broader web scope, redaction, request call budgets, numerical provenance, strict source policy,
claim-level review and preservation of useful recommendations, partial section delivery, and a
simulated mixed coconut business end-to-end request.

One optional test was skipped because a local BM25/graph index is not built. The warning is
urllib3's optional SOCKS dependency (PySocks). Offline eval cases overlap project tests; counts are
not independent accuracy statistics. All provider-dependent behavioral tests used mock responses.
The API health check tests startup and version, not readiness of external dependencies.

No credentials were used. Live Ollama inference, the user's actual Pinecone/Tavily/MySQL/SMTP
connections, independent factual accuracy, retrieval benchmarking against the 23,108 real vectors,
Windows GPU latency, load and security tests, deployment, and live-browser front-end workflow
were not verified. See V2_0_UPGRADE.md for live acceptance and docs/V2_ARCHITECTURE.md for
explicit reliability boundaries. The test suite is a release gate, not proof of production readiness.
