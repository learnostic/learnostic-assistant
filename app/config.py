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

    # Where mpa-app's KnowledgeBaseController stores uploaded PDFs (its
    # 'customer' disk, same bucket as MPA_CUSTOMER_BUCKET in mpa-app's .env).
    mpa_customer_bucket: str = ""

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection_name: str = "knowledge_base"

    learnostic_readonly_db_username: str
    learnostic_readonly_db_password: str
    learnostic_db_replica_endpoint: str

    # Optional — tracing is skipped if these aren't set (see app/llm.py).
    langfuse_secret_key: str = ""
    langfuse_public_key: str = ""
    langfuse_base_url: str = ""

    # Shared secret for calling Laravel's internal.api.key-protected routes
    # (e.g. /internal/profiles). Must match mpa-app's MESSAGING_INTERNAL_API_KEY.
    laravel_internal_api_key: str = ""

    # For calling Laravel's service.jwt-protected routes (leads, students,
    # parents) — see app/service_auth.py. service_auth_client_id is this
    # service's iss/sub claim and must exist as a key in mpa-app's
    # SERVICE_AUTH_CLIENTS; service_auth_jwt_secret must match mpa-app's
    # SERVICE_AUTH_JWT_SECRET exactly.
    service_auth_client_id: str = "learnostic-assistant"
    service_auth_jwt_secret: str = ""
    service_auth_jwt_audience: str = "mpa-internal-api"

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
