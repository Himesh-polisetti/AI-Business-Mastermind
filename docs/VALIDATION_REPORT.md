# v1.6.0 release-candidate validation

Executed against the packaged source on Python 3.12 in Linux:

| Check | Result |
| --- | --- |
| python -m pytest backend/tests -q | 112 passed, 1 skipped, 2 warnings, 5 subtests passed |
| python -m evaluations.run --offline | 18 tests passed |
| npm ci and npm run build (frontend) | Passed |
| Uvicorn startup and GET /health | HTTP 200; version 1.6.0 |

The skipped test requires the user's existing local document index. Offline evaluations and
unit tests use fixtures and mocks, and some checks overlap. They do not measure live model
quality. Real Ollama inference, the user's Pinecone, Tavily and MySQL accounts, private
documents, Docker deployment and public production load/security tests were not available
in this environment. Run the live release checks in V1_6_UPGRADE.md before deployment.
