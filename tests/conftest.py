import os
import sys
from pathlib import Path

# Settings are read at import time; tests use dummy values, never the developer's real .env secrets.
os.environ.update(
    {
        "LEARNOSTIC_READONLY_DB_USERNAME": "test",
        "LEARNOSTIC_READONLY_DB_PASSWORD": "test",
        "LEARNOSTIC_DB_REPLICA_ENDPOINT": "localhost",
        "SERVICE_AUTH_JWT_SECRET": "test-secret",
        "LARAVEL_INTERNAL_API_KEY": "test-internal-key",
        "LARAVEL_INTERNAL_BASE_URL": "http://laravel.test",
        "BEDROCK_MODEL_ID": "anthropic.test-model",
    }
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
