from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Server settings from environment variables (prefix ``PP_GPU_``) or ``.env``."""

    model_config = SettingsConfigDict(env_prefix="PP_GPU_", env_file=".env", extra="ignore")

    # Both keys are required: a server never starts without auth.
    model_api_key: str
    admin_api_key: str

    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    # batch requests waiting beyond this get 429 + Retry-After. qa is never rejected.
    batch_queue_limit: int = 32
    retry_after_s: int = 5

    # finished transcription jobs are kept this long, then deleted
    job_ttl_s: int = 3600
