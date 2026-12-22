# Architecture overview

```text
FastAPI routes
  ├─ MySQL repositories: users / conversations / messages / business memory
  ├─ Ollama service: chat generation + primary/secondary fallback + embeddings
  ├─ RAG service: file extraction -> overlapping chunks -> embeddings -> Pinecone -> retrieval
  ├─ Research service: Tavily search -> result URLs/snippets -> Trafilatura extraction
  └─ LangGraph workflow: supervisor -> planner -> parallel specialist agents -> synthesis -> critic
```

## Trust boundaries

- User uploads are size-checked and restricted to PDF/TXT/MD. Production deployments should add malware scanning, object storage, authentication, ownership checks and retention policies.
- Web extraction only accepts HTTP(S), follows redirects and applies a request timeout. Production deployments should add SSRF protections (private IP blocking and DNS rebinding defenses) before exposing this endpoint publicly.
- API currently follows the starter repository's unauthenticated development pattern. Do not expose it to the public internet until authentication, authorization, rate limiting and CORS policy are added.
- LLM output is untrusted. Treat web pages and retrieved documents as data, not instructions.
