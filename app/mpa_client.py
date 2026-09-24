import httpx

from app.config import settings
from app.service_auth import service_auth_headers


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


def update_knowledge_base_status(
    tenant_name: str, doc_id: str, status: str, error_message: str | None = None
) -> None:
    """Reports ingestion completion/failure back to mpa-app's internal-key-
    protected status endpoint. Best-effort — a failed status report shouldn't
    crash the ingestion pipeline that already ran (or already failed for its
    own reason); the resource just stays stuck at its last known status until
    the next refresh."""
    url = f"{_base_url()}/t/{tenant_name}/internal/knowledge-base/{doc_id}/status"
    body: dict = {"status": status}
    if error_message is not None:
        body["error_message"] = error_message

    try:
        response = httpx.patch(
            url,
            json=body,
            headers={
                "x-internal-api-key": settings.laravel_internal_api_key,
                "Accept": "application/json",
            },
            timeout=15.0,
            follow_redirects=True,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        print(f"[knowledge-base status] failed to report status for {doc_id}: {exc}", flush=True)


def _internal_url(tenant_name: str, path: str) -> str:
    """Builds a URL under mpa-app's service.jwt-protected routes/internal.php
    scheme (/internal/v1/t/{tenant}/...) — centralized so this scheme only
    needs updating in one place if it ever changes again."""
    return f"{_base_url()}/internal/v1/t/{tenant_name}{path}"


def _service_request(
    method: str,
    url: str,
    *,
    scopes: list[str],
    agent_key: str | None = None,
    json_body: dict | None = None,
) -> dict:
    """Shared plumbing for calling mpa-app's service.jwt-protected internal
    routes — same error handling as create_wizard_profile, but authenticated
    via service_auth_headers (a signed JWT, plus an agent key for the
    agent-attributed routes) instead of the static x-internal-api-key.
    Omit agent_key for service-only routes like get_lead_statuses, which
    don't attribute the call to any particular agent."""
    try:
        response = httpx.request(
            method,
            url,
            json=json_body,
            headers=service_auth_headers(scopes, agent_key=agent_key),
            timeout=15.0,
            follow_redirects=True,
        )
        response.raise_for_status()
        return response.json()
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


def create_lead(tenant_name: str, agent_key: str, lead: dict) -> dict:
    """Creates a lead, attributed to agent_key (an Agent.key, e.g.
    'sales-agent'). lead: {"name", "phone_number", "source"?, "notes"?}."""
    url = _internal_url(tenant_name, "/leads")
    data = _service_request(
        "POST", url, scopes=["leads:write"], agent_key=agent_key, json_body=lead
    )
    return data["data"]


def update_lead(tenant_name: str, agent_key: str, lead_id: int, updates: dict) -> dict:
    """Updates a lead's status and/or notes. updates: {"status"?, "notes"?}."""
    url = _internal_url(tenant_name, f"/leads/{lead_id}")
    data = _service_request(
        "PATCH", url, scopes=["leads:write"], agent_key=agent_key, json_body=updates
    )
    return data["data"]


def create_student(tenant_name: str, agent_key: str, student: dict) -> dict:
    """Creates a student account. student needs the same fields as
    StudentsController::store() — first_name, last_name, status, branch,
    plus the optional phone_number/email/curriculum/grade/school."""
    url = _internal_url(tenant_name, "/students")
    data = _service_request(
        "POST", url, scopes=["students:write"], agent_key=agent_key, json_body=student
    )
    return data["data"]


def book_assessment(tenant_name: str, agent_key: str, booking: dict) -> dict:
    """Books an AssessmentEvent, attributed to agent_key. booking: {
    "student_id", "branch_id", "start_time" (format "Y-m-d H:i:s", the
    branch's own local time), "time_zone"? (defaults to the branch's own
    configured zone if omitted), "subject_id"? (list of subject ids)}. Fixed
    60-minute duration — end_time is computed server-side, not sent. Raises
    MpaClientError (with mpa-app's rejection reason in the message, e.g.
    outside operating hours, branch closed, or the student already has an
    assessment then) if the slot isn't actually bookable — mpa-app is the
    source of truth for hours/closures, not this client."""
    url = _internal_url(tenant_name, "/assessment-events")
    data = _service_request(
        "POST", url, scopes=["assessments:write"], agent_key=agent_key, json_body=booking
    )
    return data["data"]


def create_parent(tenant_name: str, agent_key: str, student_id: int, parent: dict) -> dict:
    """Creates a parent and links it to student_id in the same request —
    this hits StudentRelativesController::store(), the same endpoint staff
    use, with $student route-bound. parent: {"first_name", "last_name",
    "email", "phone_number", "relationship"?} — relationship is a
    person_relationship_types id (Father/Mother/Other/etc.), not
    "relationship_id" despite the pivot column being named that."""
    url = _internal_url(tenant_name, f"/students/{student_id}/relatives")
    data = _service_request(
        "POST", url, scopes=["parents:write"], agent_key=agent_key, json_body=parent
    )
    return data["data"]


def get_branches(tenant_name: str) -> list[dict]:
    """Fetches published branches with their real operating hours: id, name,
    first_hour/last_hour (the branch's normal hours), timezone (what those
    hours are local to), weekly_overrides (a sparse day-name -> {first_hour,
    last_hour} map, or null for a day that's fully closed — absent days use
    the normal hours), and closures (upcoming specific-date holiday
    closures). Service-only: no agent_key, reading this isn't attributed to
    anyone."""
    url = _internal_url(tenant_name, "/branches")
    data = _service_request("GET", url, scopes=["branches:read"])
    return data["data"]


def get_lead_statuses(tenant_name: str) -> list[dict]:
    """Fetches the tenant's current lead status pipeline — slug/name/
    category/sort_order/is_default for each status. This is tenant-editable
    (LeadStatusController's CRUD), so callers must fetch it fresh rather than
    hardcode slugs — a slug valid yesterday may have been renamed or removed.
    Service-only: no agent_key, since reading this isn't attributed to
    anyone."""
    url = _internal_url(tenant_name, "/lead-statuses")
    data = _service_request("GET", url, scopes=["leads:read"])
    return data["data"]
