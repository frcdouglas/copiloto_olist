from functools import lru_cache
from pathlib import Path
from urllib.parse import quote_plus

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "olist"
    postgres_user: str = "postgres"
    postgres_password: str = ""

    # MongoDB
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "olist_copilot"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "company_knowledge_base"

    # LLM Provider
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    # NLP Models (CPU-friendly defaults)
    nlp_sentiment_model: str = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
    nlp_embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # MLflow & App
    mlflow_tracking_uri: str = "http://localhost:5000"
    api_base_url: str = "http://localhost:8000"

    @property
    def postgres_sqlalchemy_url(self) -> str:
        """Return a SQLAlchemy-compatible PostgreSQL URL using psycopg v3."""
        password = quote_plus(self.postgres_password)
        return (
            f"postgresql+psycopg://{self.postgres_user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def postgres_dsn(self) -> str:
        """Return a psycopg v3 connection URI."""
        password = quote_plus(self.postgres_password)
        return (
            f"postgresql://{self.postgres_user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
