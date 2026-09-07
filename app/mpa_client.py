import httpx

from app.config import settings


class MpaClientError(Exception):
    """Raised when a call to an mpa-app internal endpoint fails."""


def _base_url() -> str:
    if settings.app_env == "local":
        return "http://host.docker.internal:8002"
    if settings.app_env == "development":
        return "https://api.development.learnostic.com"
    if settings.app_env == "testing":
        return "https://api.testing.learnostic.com"
    if settings.app_env == "production":
        return "https://api.learnostic.com"
    raise ValueError(f"Unknown APP_ENV: {settings.app_env!r}")


def create_wizard_profile(tenant_name: str, profile: dict) -> dict:
    """Calls mpa-app's internal-key-protected profile creation endpoint.
    Raises MpaClientError on any non-2xx response or network failure —
    callers decide how to surface that to the conversation."""
    url = f"{_base_url()}/t/{tenant_name}/internal/profiles"
    try:
        response = httpx.post(
            url,
            json=profile,
            headers={
                "x-internal-api-key": settings.laravel_internal_api_key,
                # Without this, Laravel's default exception handler treats a
                # validation/auth failure as a traditional web request and
                # redirects instead of returning JSON — which then breaks
                # the .json() parse below in a way raise_for_status() can't
                # catch (it's not a 4xx/5xx, just an empty/HTML body).
                "Accept": "application/json",
            },
            timeout=15.0,
            follow_redirects=True,
        )
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPStatusError as exc:
        raise MpaClientError(
            f"mpa-app returned {exc.response.status_code}: {exc.response.text}"
        ) from exc
    except httpx.HTTPError as exc:
        raise MpaClientError(f"failed to reach mpa-app: {exc}") from exc
    except ValueError as exc:
        raise MpaClientError(
            f"mpa-app returned a non-JSON response (status {response.status_code}): {response.text[:500]!r}"
        ) from exc

    return data["data"]
