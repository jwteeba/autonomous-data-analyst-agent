from __future__ import annotations

from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    anthropic_api_key: Optional[str] = None
    anthropic_model: str = "claude-sonnet-4-6"
    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o"

    # Postgres — app data source
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "analytics"
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"
    postgres_sample_table: str = "sample_sales"

    # App state persistence (separate DB or same one)
    app_state_database_url: Optional[str] = None  # e.g. postgresql+psycopg2://...


settings = Settings()
