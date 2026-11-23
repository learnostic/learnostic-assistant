import threading
import time

import jwt

from app.config import settings

# Laravel refuses tokens living over 300 s, so they're short-lived and cached to avoid minting one per call.
_TOKEN_TTL_SECONDS = 300
_REFRESH_MARGIN_SECONDS = 60

_cache: dict[tuple[str, ...], tuple[str, int]] = {}
_lock = threading.Lock()


def _mint_token(scopes: list[str]) -> tuple[str, int]:
    now = int(time.time())
    exp = now + _TOKEN_TTL_SECONDS

    payload = {
        "iss": settings.service_auth_client_id,
        "sub": settings.service_auth_client_id,
        "aud": settings.service_auth_jwt_audience,
        "token_use": "service",
        "iat": now,
        "nbf": now,
        "exp": exp,
        "scopes": scopes,
    }

    token = jwt.encode(payload, settings.service_auth_jwt_secret, algorithm="HS256")
    return token, exp


def get_service_token(scopes: list[str]) -> str:
    """A cached JWT for this scope set, re-minted when under a minute is left."""
    cache_key = tuple(sorted(scopes))
    now = int(time.time())

    with _lock:
        cached = _cache.get(cache_key)
        if cached and cached[1] - now > _REFRESH_MARGIN_SECONDS:
            return cached[0]

        token, exp = _mint_token(scopes)
        _cache[cache_key] = (token, exp)
        return token


def service_auth_headers(scopes: list[str], agent_key: str | None = None) -> dict[str, str]:
    """Auth headers for mpa-app's internal routes; agent_key adds X-Service-Agent-Key for agent routes."""
    headers = {
        "Authorization": f"Bearer {get_service_token(scopes)}",
        "Accept": "application/json",
    }

    if agent_key:
        headers["X-Service-Agent-Key"] = agent_key

    return headers
