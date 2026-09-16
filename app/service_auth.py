import threading
import time

import jwt

from app.config import settings

# Laravel's AuthenticateServiceJwt rejects any token whose (exp - iat) is
# greater than service_auth.max_ttl_seconds (300s by default) — so tokens
# minted here are always short-lived. Caching just avoids re-minting one on
# every single internal API call; see AuthenticateServiceJwt.php and the
# Performance Note in docs/Service_To_Service_Python_Client.md.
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
    """Returns a cached JWT for this exact scope set if it still has more
    than _REFRESH_MARGIN_SECONDS left on it, otherwise mints and caches a
    fresh one."""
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
    """Authorization + Accept headers for calling one of mpa-app's
    service.jwt-protected internal routes. Pass agent_key (an Agent.key
    value, e.g. 'sales-agent') for routes that also require
    X-Service-Agent-Key — omit it for service-only routes."""
    headers = {
        "Authorization": f"Bearer {get_service_token(scopes)}",
        "Accept": "application/json",
    }

    if agent_key:
        headers["X-Service-Agent-Key"] = agent_key

    return headers
