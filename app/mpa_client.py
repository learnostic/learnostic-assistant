import time
from dataclasses import dataclass

import httpx

from app.config import settings

_TIMEOUT_SECONDS = 15.0
_STATUS_ATTEMPTS = 3


class MpaClientError(Exception):
    """Raised when a call to an mpa-app internal endpoint fails."""


class DeadlineExceeded(MpaClientError):
    """The run's deadline passed before this call could be made."""


def _base_url() -> str:
    if settings.laravel_internal_base_url:
        return settings.laravel_internal_base_url.rstrip("/")
    if settings.app_env == "local":
        return "http://host.docker.internal:8002"
    if settings.app_env == "development":
        return "https://api.development.learnostic.com"
    if settings.app_env == "testing":
        return "https://api.testing.learnostic.com"
    if settings.app_env == "production":
        return "https://api.learnostic.com"
    raise ValueError(f"Unknown APP_ENV: {settings.app_env!r}")


def update_knowledge_base_status(tenant_name: str, doc_id: str, status: str, error_message: str | None = None) -> None:
    """Best-effort ingestion result callback to mpa-app; a failed report never breaks the pipeline."""
    url = f"{_base_url()}/t/{tenant_name}/internal/knowledge-base/{doc_id}/status"
    body: dict = {"status": status}
    if error_message is not None:
        body["error_message"] = error_message

    # Up to 3 tries, so one failed call doesn't leave the document stuck as "processing" in the CRM.
    for attempt in range(_STATUS_ATTEMPTS):
        try:
            response = httpx.patch(
                url,
                json=body,
                headers={"x-internal-api-key": settings.laravel_internal_api_key, "Accept": "application/json"},
                timeout=_TIMEOUT_SECONDS,
                follow_redirects=True,
            )
            response.raise_for_status()
            return
        except httpx.HTTPError as exc:
            if attempt == _STATUS_ATTEMPTS - 1:
                print(f"[knowledge-base status] failed to report status for {doc_id} after {_STATUS_ATTEMPTS} tries: {exc}", flush=True)
            else:
                time.sleep(attempt + 1)


_shared_http: httpx.AsyncClient | None = None


def shared_http() -> httpx.AsyncClient:
    """One connection pool for every agent run, reused across requests; closed when the app shuts down."""
    global _shared_http
    if _shared_http is None or _shared_http.is_closed:
        _shared_http = httpx.AsyncClient(timeout=_TIMEOUT_SECONDS, follow_redirects=True)
    return _shared_http


async def close_shared_http() -> None:
    global _shared_http
    if _shared_http is not None:
        await _shared_http.aclose()
        _shared_http = None


@dataclass
class ApiResult:
    status: int
    body: dict

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def message(self) -> str:
        return str(self.body.get("message") or f"HTTP {self.status}")


class AgentApi:
    """Calls mpa-app's /internal/v1/t/{tenant} agent routes as one agent (service JWT + X-Service-Agent-Key)."""

    CONTACT_HEADER = "X-Agent-Contact-Phone"

    def __init__(
        self,
        tenant_domain: str,
        agent_key: str,
        http: httpx.AsyncClient | None = None,
        contact_phone: str | None = None,
        deadline: float | None = None,
    ):
        self.tenant_domain = tenant_domain
        self.agent_key = agent_key
        # Set by the engine from the run input, never by the model; Laravel scopes contact records to it.
        self.contact_phone = contact_phone
        # time.monotonic() value after which no call is started; each call's timeout fits in what's left.
        self.deadline = deadline
        self._http = http or shared_http()

    def call_timeout(self) -> float:
        if self.deadline is None:
            return _TIMEOUT_SECONDS
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise DeadlineExceeded("the run's time limit was reached")
        return min(_TIMEOUT_SECONDS, remaining)

    def url(self, path: str) -> str:
        return f"{_base_url()}/internal/v1/t/{self.tenant_domain}{path}"

    async def read(self, path: str, params: dict | None = None) -> ApiResult:
        return await self._send("GET", path, params=params)

    async def write(self, method: str, path: str, body: dict, idempotency_key: str, dry_run: bool) -> ApiResult:
        headers = {"Idempotency-Key": idempotency_key}
        if dry_run:
            headers["X-Dry-Run"] = "1"
        return await self._send(method, path, json_body=body, extra_headers=headers)

    async def _send(
        self,
        method: str,
        path: str,
        *,
        params: dict | None = None,
        json_body: dict | None = None,
        extra_headers: dict | None = None,
    ) -> ApiResult:
        # Laravel's internal routes check this key, then resolve the agent from X-Service-Agent-Key.
        headers = {
            "x-internal-api-key": settings.laravel_internal_api_key,
            "Accept": "application/json",
            "X-Service-Agent-Key": self.agent_key,
        }
        if self.contact_phone:
            headers[self.CONTACT_HEADER] = self.contact_phone
        headers.update(extra_headers or {})
        timeout = self.call_timeout()
        try:
            response = await self._http.request(
                method, self.url(path), params=params, json=json_body, headers=headers, timeout=timeout
            )
        except httpx.HTTPError as exc:
            raise MpaClientError(f"failed to reach mpa-app: {exc}") from exc

        try:
            body = response.json()
        except ValueError:
            body = {"message": f"mpa-app returned a non-JSON response (status {response.status_code})"}

        return ApiResult(status=response.status_code, body=body if isinstance(body, dict) else {"data": body})
