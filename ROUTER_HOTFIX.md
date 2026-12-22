# Router stability hotfix (v1.4.0)

Overlay the files in this ZIP onto the existing v1.4.0 project root. Preserve your .env, virtual environment, database, uploads and Pinecone index. Stop the backend before replacing files. No database migration, dependency update or re-ingestion is needed for this patch.

## Changes
- Compact route-only LLM schema, with a separate direct-answer generation call.
- Low-temperature routing, bounded retry, JSON-mode retry and alternate model on inference failure when single-model mode is off.
- Validation and normalization of response structure only; no keyword-based intent selection.
- Explicit fallback if both routing attempts fail; no claim that research occurred.
- Backend diagnostics report model and safe error category (HTTP status, connection, timeout, schema failure).
- Existing document-routing tests use structured router mocks instead of assuming deterministic intent routing.

## Local verification (PowerShell)
Activate your existing environment:
```powershell
.\.venv\Scripts\Activate.ps1
ollama list
ollama ps
python -m unittest evaluations.test_llm_routing -v
python -m evaluations.router_smoke
python -m pytest backend/tests -q
```
Run the smoke test while the backend is stopped and Ollama is already running. It uses four real local routing requests without asking Tavily or Pinecone or synthesizing answers. It exits nonzero if a route or selected agent set differs.

On a 4 GB GPU, start with these .env values (edit the existing assignments rather than adding duplicates):
```dotenv
OLLAMA_ROUTER_MODEL=qwen3.5:2b-q4_K_M
OLLAMA_ROUTER_NUM_PREDICT=650
OLLAMA_SINGLE_MODEL_MODE=false
```
If the 2B model makes semantic routing mistakes, test the 4B model by changing only OLLAMA_ROUTER_MODEL. Restart the evaluation process after editing .env. Model errors may still reflect Ollama availability, VRAM constraints or incompatible versions. Inspect router.attempt_failed messages and Ollama logs before making further changes.

When the smoke test succeeds:
```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
Start the existing frontend as usual.

## Verification and tradeoffs
18 mocked routing tests and Python compilation passed in the patch authoring environment. Full pytest and live Ollama integration were not verified there. A valid JSON response is not proof of correct semantic agent selection; use the live evaluation on your machine. Direct answers now require a second local LLM call, which trades some latency for simpler routing and better separation of responsibilities. No new paid service is needed.
