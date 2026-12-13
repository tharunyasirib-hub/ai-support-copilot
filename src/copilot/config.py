from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="COPILOT_", env_file=".env", extra="ignore")

    # Primary: LoRA-fine-tuned Llama-3 behind an OpenAI-compatible server (vLLM).
    primary_base_url: str | None = None  # e.g. http://vllm:8000/v1
    primary_model: str = "support-llama3-lora"
    # Fallback: hosted GPT-4o.
    fallback_model: str = "gpt-4o"
    openai_api_key: str | None = None

    # Circuit breaker for the primary model
    breaker_failures: int = 3
    breaker_cooldown_s: float = 30.0

    docs_path: str | None = None  # folder of PDFs / Markdown to index at startup
    kafka_bootstrap: str | None = None  # e.g. kafka:9092
    feedback_topic: str = "copilot.feedback"
    allowed_link_domains: str = "acme.example"


@lru_cache
def get_settings() -> Settings:
    return Settings()
