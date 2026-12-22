from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str = "AI Business Mastermind"
    app_version: str = "0.9.0"
    app_env: str = "development"
    api_v1_prefix: str = "/api/v1"
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = ""
    mysql_database: str = "ai_business_mastermind"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_primary_model: str = "qwen3.5:4b-q4_K_M"
    ollama_secondary_model: str = "qwen3.5:2b-q4_K_M"
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_timeout_seconds: float = 180.0
    ollama_connect_timeout_seconds: float = 5.0
    ollama_temperature: float = 0.2
    ollama_num_ctx: int = 4096
    ollama_num_predict: int = 1024
    ollama_moderate_num_predict: int = 900
    ollama_complex_num_predict: int = 1400
    agent_parallel_limit: int = Field(default=3, ge=1, le=8)
    ollama_keep_alive: str = "30s"
    llm_history_limit: int = 12
    pinecone_api_key: str | None = None
    pinecone_index: str = "mastermind-vectors"
    pinecone_namespace: str = "shared-business-knowledge"
    rag_chunk_size: int = 1000
    rag_chunk_overlap: int = 180
    rag_top_k: int = 5
    tavily_api_key: str | None = None
    web_search_max_results: int = 6
    web_request_timeout: float = 20.0
    langsmith_tracing: bool = False
    langsmith_api_key: str | None = None
    langsmith_project: str = "ai-business-mastermind"
    knowledge_admin_key: str = ""
    local_access_key: str = ""
    agent_max_replans: int = 1
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore")

@lru_cache
def get_settings() -> Settings:
    return Settings()
