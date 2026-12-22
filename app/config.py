from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    aws_region: str = "eu-west-1"
    bedrock_region: str = "eu-west-1"

    # Which Laravel backend environment this service's own deployment talks
    # to (local/development/testing/production) — used to pick the webhook
    # URL and reported in the ai-credit-usage payload, same as APP_ENV in the
    # assessment-analyze worker.
    app_env: str = "local"

    db_port: int = 3306

    bedrock_model_id: str = "anthropic.claude-sonnet-5"
    # Small/fast model for the lead-status classification call (not the
    # conversational reply) — a simple classification task doesn't need the
    # main model, and keeps that extra call's added cost/latency low.
    bedrock_haiku_model_id: str = "anthropic.claude-haiku-4-5"

    pdf_s3_bucket: str = "learnostic-assistant-documents"
    pdf_s3_key: str = "Directors Training Manual.pdf"

    learnostic_readonly_db_username: str
    learnostic_readonly_db_password: str
    learnostic_db_replica_endpoint: str

    # Optional — tracing is skipped if these aren't set (see app/llm.py).
    langfuse_secret_key: str = ""
    langfuse_public_key: str = ""
    langfuse_base_url: str = ""

    # Where mpa-app stores uploaded knowledge base PDFs (same bucket as MPA_CUSTOMER_BUCKET in mpa-app).
    mpa_customer_bucket: str = ""

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection_name: str = "knowledge_base"

    # Shared x-internal-api-key secret, both directions; must equal mpa-app's MESSAGING_INTERNAL_API_KEY.
    laravel_internal_api_key: str = ""
    # Overrides the per-APP_ENV default in mpa_client._base_url() when set.
    laravel_internal_base_url: str = ""

    # Service JWT for mpa-app's /internal/v1 routes; must match mpa-app's SERVICE_AUTH_* settings.
    service_auth_client_id: str = "learnostic-assistant"
    service_auth_jwt_secret: str = ""
    service_auth_jwt_audience: str = "mpa-internal-api"

    # Agent engine.
    agent_max_tool_rounds: int = 8
    agent_max_tokens: int = 4096
    # Hard limit per run (engine 45 s < Laravel proxy 60 s < frontend 75 s); the last few seconds are kept for the hand-over flag.
    agent_run_deadline_seconds: float = 45.0
    agent_handover_reserve_seconds: float = 5.0

    # whatsapp-api, which /agent/run calls back with the reply; the key is whatsapp-api's INTERNAL_API_KEY.
    whatsapp_api_url: str = ""
    whatsapp_internal_api_key: str = ""

    # whatsapp-api's Redis, where it marks chats waiting for Sage; app.worker claims them from it.
    redis_url: str = ""
    # Pollers, each answering one chat at a time.
    agent_worker_concurrency: int = 5
    # Tries per chat before the run is reported as failed.
    agent_worker_max_attempts: int = 5
    # Load tests only: a scripted stand-in replaces Bedrock; never on in development or production.
    agent_fake_model: bool = False
    agent_fake_model_delay_seconds: float = 2.0

    class Config:
        env_file = ".env"


settings = Settings()


class DbCredentials:
    def __init__(self, username: str, password: str, endpoint: str):
        self.username = username
        self.password = password
        self.endpoint = endpoint


db_credentials = DbCredentials(
    username=settings.learnostic_readonly_db_username,
    password=settings.learnostic_readonly_db_password,
    endpoint=settings.learnostic_db_replica_endpoint,
)
