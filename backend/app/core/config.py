from functools import lru_cache
from pathlib import Path
from pydantic import Field, SecretStr
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    app_name: str = "AI Business Mastermind"
    app_version: str = "2.1.0"
    app_env: str = "development"
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"
    log_format: str = "text"  # "text" or "json"

    # MySQL / Database reliability
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = ""
    mysql_database: str = "ai_business_mastermind"
    mysql_ssl: bool = False
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=10, ge=0, le=50)
    db_pool_timeout: int = Field(default=30, ge=5, le=120)
    db_pool_recycle: int = Field(default=1800, ge=60, le=86400)

    # Signup verification: no email or OTP secret defaults in source.
    smtp_host: str = ""
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_username: str = ""
    smtp_password: SecretStr = SecretStr("")
    smtp_from_email: str = ""
    smtp_security: Literal["starttls", "ssl"] = "starttls"
    smtp_timeout_seconds: float = Field(default=15.0, ge=3, le=30)
    signup_otp_secret: SecretStr = SecretStr("")

    # Cloud email provider
    email_provider: Literal["smtp", "brevo"] = "smtp"
    brevo_api_key: SecretStr = SecretStr("")
    brevo_from_email: str = ""
    brevo_from_name: str = "AI Business Mastermind"
    # Cloud LLM Provider
    llm_provider: Literal["ollama", "groq", "cloudflare"] = "ollama"
    groq_api_key: SecretStr = SecretStr("")
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "qwen/qwen3.8-27b"
    cloudflare_account_id: str = ""
    cloudflare_api_token: SecretStr = SecretStr("")
    cloudflare_model: str = "@cf/openai/gpt-oss-20b"
    # Ollama local LLM inference (conservative defaults for 4GB VRAM / 16GB RAM)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_primary_model: str = "qwen3.5:4b-q4_K_M"
    ollama_secondary_model: str = "qwen3.5:2b-q4_K_M"
    ollama_router_model: str = ""  # Optional override for routing quality
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_single_model_mode: bool = False
    ollama_timeout_seconds: float = 180.0
    ollama_connect_timeout_seconds: float = 5.0
    ollama_temperature: float = 0.2
    ollama_num_ctx: int = Field(default=4096, ge=512, le=32768)
    ollama_num_predict: int = Field(default=768, ge=64, le=4096)
    ollama_moderate_num_predict: int = Field(default=1200, ge=128, le=4096)
    ollama_complex_num_predict: int = Field(default=1800, ge=256, le=4096)
    ollama_router_num_predict: int = Field(default=650, ge=128, le=1500)
    ollama_direct_num_predict: int = Field(default=640, ge=64, le=1500)
    ollama_keep_alive: str = "10m"
    ollama_max_concurrency: int = Field(default=1, ge=1, le=4)
    ollama_num_thread: int | None = Field(default=None, ge=1, le=64)
    llm_history_limit: int = Field(default=12, ge=1, le=50)

    # Agent orchestration
    agent_parallel_limit: int = Field(default=2, ge=1, le=8)
    agent_max_replans: int = Field(default=1, ge=0, le=2)
    evidence_char_budget: int = Field(default=6400, ge=1500, le=16000)
    chat_request_timeout_seconds: float = Field(default=600.0, ge=30.0, le=900.0)
    # v2.1 unified response architecture; disable for legacy compatibility.
    unified_synthesis_enabled: bool = True
    cloud_response_max_tokens: int = Field(default=5000, ge=512, le=12000)
    cloud_evidence_char_budget: int = Field(default=18000, ge=4000, le=48000)
    adaptive_sections_enabled: bool = True
    section_num_predict: int = Field(default=720, ge=128, le=1200)
    section_max_count: int = Field(default=4, ge=2, le=5)
    section_max_repairs: int = Field(default=1, ge=0, le=1)
    section_review_mode: Literal["grounded", "deterministic"] = "grounded"
    stream_direct_drafts: bool = True
    claim_aware_enabled: bool = True
    adaptive_retrieval_enabled: bool = True
    retrieval_max_attempts: int = Field(default=2, ge=1, le=3)
    retrieval_candidate_k: int = Field(default=10, ge=5, le=20)
    max_llm_calls: int = Field(default=9, ge=4, le=40)
    max_web_calls: int = Field(default=6, ge=1, le=15)
    max_pinecone_calls: int = Field(default=6, ge=1, le=15)
    finance_dynamic_enabled: bool = True

    # Pinecone & Advanced RAG
    pinecone_api_key: str | None = None
    pinecone_index: str = "mastermind-vectors"
    pinecone_namespace: str = "shared-business-knowledge"
    rag_chunk_size: int = Field(default=1000, ge=200, le=4000)
    rag_chunk_overlap: int = Field(default=180, ge=0, le=1000)
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_min_score: float = Field(default=0.28, ge=0.0, le=1.0)
    rag_hybrid_enabled: bool = True
    rag_graph_enabled: bool = True
    rag_agentic_enabled: bool = True
    rag_dense_weight: float = Field(default=0.6, ge=0.0, le=2.0)
    rag_bm25_weight: float = Field(default=0.4, ge=0.0, le=2.0)
    rag_rrf_k: int = Field(default=60, ge=1, le=200)
    rag_agentic_max_iterations: int = Field(default=2, ge=1, le=3)
    rag_graph_max_hops: int = Field(default=2, ge=1, le=3)
    rag_graph_max_results: int = Field(default=6, ge=1, le=20)
    rag_knowledge_base_dir: str = str(PROJECT_ROOT / "knowledge_base")
    rag_local_index_path: str = str(PROJECT_ROOT / "storage" / "rag_index.sqlite")
    embedding_provider: Literal["ollama", "pinecone"] = "ollama"
    pinecone_embedding_model: str = "llama-text-embed-v2"
    # Private attachments: optional CPU OCR and opt-in local vision model.
    tesseract_cmd: str = ""
    ocr_language: str = "eng"
    ollama_vision_model: str = "qwen3.5:2b-q4_K_M"

    # Caching
    cache_enabled: bool = True
    cache_ttl_seconds: int = Field(default=300, ge=10, le=86400)
    cache_max_entries: int = Field(default=512, ge=16, le=10000)

    # Tavily Web Research
    tavily_api_key: str | None = None
    web_search_max_results: int = Field(default=5, ge=1, le=15)
    web_request_timeout: float = Field(default=20.0, ge=3.0, le=60.0)
    web_min_score: float = Field(default=0.25, ge=0.0, le=1.0)

    # Optional LangSmith observability (opt-in only)
    langsmith_tracing: bool = False
    langsmith_api_key: str | None = None
    langsmith_project: str = "ai-business-mastermind"

    # Security / CORS
    request_rate_limit: int = Field(default=60, ge=0, le=1000)
    max_request_bytes: int = Field(default=32*1024*1024, ge=1024, le=100*1024*1024)
    knowledge_admin_key: str = ""
    local_access_key: str = ""
    cors_allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]

    @property
    def effective_router_model(self) -> str:
        if self.llm_provider == "cloudflare":
            return self.cloudflare_model
        if self.llm_provider == "groq":
            return self.groq_model
        if self.ollama_single_model_mode:
            return self.ollama_primary_model
        return self.ollama_router_model.strip() or self.ollama_secondary_model

    @property
    def effective_direct_model(self) -> str:
        if self.llm_provider == "cloudflare":
            return self.cloudflare_model
        if self.llm_provider == "groq":
            return self.groq_model
        if self.ollama_single_model_mode:
            return self.ollama_primary_model
        return self.ollama_secondary_model


@lru_cache
def get_settings() -> Settings:
    return Settings()
