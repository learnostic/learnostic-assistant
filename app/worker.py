"""Agent runs from whatsapp-api's Redis: claim a chat once the customer is quiet, read the history, run the agent, send the reply back."""

import asyncio
import signal
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import redis.asyncio as aioredis
from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic.alias_generators import to_camel

from app import whatsapp_callback
from app.agent_engine import AgentRunInput, AgentSwitchedOff, run_agent
from app.config import settings
from app.mpa_client import AgentApi, MpaClientError, close_shared_http, shared_http

_HISTORY_TIMEOUT_SECONDS = 15.0
# Shared with whatsapp-api; the {sage} hash tag keeps every agent key in one cluster slot.
WAITING_KEY = "{sage}:active_convos"
# Longer than a slow run (history 15 s + engine 45 s); renewed before the reply call, which can take 60 s.
_LOCK_SECONDS = 90
_POLL_SECONDS = 2.5
_POLL_ERROR_PAUSE_SECONDS = 5
# Waiting chats looked at per claim, so locked or backing-off ones don't hide the rest.
_CLAIM_SCAN = 100
_ATTEMPTS_TTL_SECONDS = 3600
_RETRY_FIRST_SECONDS = 10
_RETRY_MAX_SECONDS = 120

# First chat quiet for AGENT_QUIET_SECONDS with no lock and no backoff; locks it and returns id, score, failed tries so far.
_CLAIM_LUA = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local due = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', now - tonumber(ARGV[1]), 'WITHSCORES', 'LIMIT', 0, tonumber(ARGV[4]))
for i = 1, #due, 2 do
  local id = due[i]
  if redis.call('EXISTS', '{sage}:backoff:' .. id) == 0
     and redis.call('SET', '{sage}:lock:' .. id, ARGV[2], 'NX', 'EX', tonumber(ARGV[3])) then
    return {id, due[i + 1], redis.call('GET', '{sage}:attempts:' .. id) or '0'}
  end
end
return false
"""

_EXTEND_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('EXPIRE', KEYS[1], tonumber(ARGV[2])) end
return 0
"""

# Removes the chat only if no new message came during the run; only the owner deletes its lock.
_FINISH_LUA = """
if redis.call('ZSCORE', KEYS[1], ARGV[1]) == ARGV[2] then redis.call('ZREM', KEYS[1], ARGV[1]) end
if redis.call('GET', KEYS[2]) == ARGV[3] then redis.call('DEL', KEYS[2]) end
redis.call('DEL', KEYS[3])
return 1
"""

_RETRY_LUA = """
local n = redis.call('INCR', KEYS[2])
redis.call('EXPIRE', KEYS[2], tonumber(ARGV[3]))
redis.call('SET', KEYS[3], '1', 'EX', tonumber(ARGV[2]))
if redis.call('GET', KEYS[1]) == ARGV[1] then redis.call('DEL', KEYS[1]) end
return n
"""


def retry_delay(attempt: int) -> int:
    """10 s, 20 s, 40 s… capped at 120 s, so a busy CRM isn't hammered."""
    return min(_RETRY_FIRST_SECONDS * 2 ** (attempt - 1), _RETRY_MAX_SECONDS)


class AgentJob(BaseModel):
    tenant_domain: str
    conversation_id: str


class RunDetails(BaseModel):
    """The history's run block: what the job used to carry, read fresh at run time."""

    model_config = ConfigDict(alias_generator=to_camel)

    tenant_id: int
    agent_key: str
    contact_phone: str | None = None
    contact_name: str | None = None
    branch_id: int | None = None
    message_ref: str


@dataclass
class Claim:
    member: str
    score: str
    attempts: int


class ConversationGone(Exception):
    """whatsapp-api no longer has the conversation, so the job can never succeed."""


class NoRunDetails(Exception):
    """The history has no usable run block (no tenant id or customer message), so a retry can't help."""


def read_run_details(history: dict) -> RunDetails:
    try:
        return RunDetails.model_validate(history.get("run") or {})
    except ValidationError as exc:
        raise NoRunDetails(str(exc)) from exc


def parse_member(member: str) -> AgentJob | None:
    tenant, _, conversation = member.partition(":")
    return AgentJob(tenant_domain=tenant, conversation_id=conversation) if tenant and conversation else None


class AgentQueue:
    """The Redis side of the worker: claim, keep, finish or retry one chat."""

    def __init__(self, client: aioredis.Redis):
        self._claim = client.register_script(_CLAIM_LUA)
        self._extend = client.register_script(_EXTEND_LUA)
        self._finish = client.register_script(_FINISH_LUA)
        self._retry = client.register_script(_RETRY_LUA)

    async def claim(self, worker_id: str) -> Claim | None:
        found = await self._claim(keys=[WAITING_KEY], args=[int(settings.agent_quiet_seconds * 1000), worker_id, _LOCK_SECONDS, _CLAIM_SCAN])
        if not found:
            return None
        member, score, attempts = (v.decode() if isinstance(v, bytes) else str(v) for v in found)
        return Claim(member=member, score=score, attempts=int(attempts))

    async def extend(self, claim: Claim, worker_id: str) -> None:
        await self._extend(keys=[f"{{sage}}:lock:{claim.member}"], args=[worker_id, _LOCK_SECONDS])

    async def finish(self, claim: Claim, worker_id: str) -> None:
        await self._finish(
            keys=[WAITING_KEY, f"{{sage}}:lock:{claim.member}", f"{{sage}}:attempts:{claim.member}"],
            args=[claim.member, claim.score, worker_id],
        )

    async def retry(self, claim: Claim, worker_id: str, delay: int) -> int:
        return int(await self._retry(
            keys=[f"{{sage}}:lock:{claim.member}", f"{{sage}}:attempts:{claim.member}", f"{{sage}}:backoff:{claim.member}"],
            args=[worker_id, delay, _ATTEMPTS_TTL_SECONDS],
        ))


async def fetch_history(job: AgentJob) -> dict:
    url = (
        f"{settings.whatsapp_api_url.rstrip('/')}/api/internal/agent/tenants/{job.tenant_domain}"
        f"/conversations/{job.conversation_id}/history"
    )
    headers = {"x-internal-api-key": settings.whatsapp_internal_api_key, "Accept": "application/json"}
    response = await shared_http().get(url, headers=headers, timeout=_HISTORY_TIMEOUT_SECONDS)
    if response.status_code == 404:
        raise ConversationGone(response.text[:200])
    response.raise_for_status()
    return response.json()["data"]


_GIVE_UP_REASON = "The assistant couldn't reply after several tries; please reply to the contact."


async def flag_give_up(job: AgentJob, run: RunDetails) -> bool:
    """Asks staff to take over the contact's chat; True when Laravel accepted the flag."""
    if not run.contact_phone:
        return False
    api = AgentApi(job.tenant_domain, run.agent_key, contact_phone=run.contact_phone)
    try:
        result = await api.write(
            "POST", "/attention", {"reason_code": "agent_failed", "reason": _GIVE_UP_REASON},
            idempotency_key=f"{run.message_ref}:give-up", dry_run=False,
        )
    except MpaClientError as exc:
        print(f"[agent worker] couldn't flag {job.conversation_id} for staff: {exc}", flush=True)
        return False
    if not result.ok:
        print(f"[agent worker] CRM refused the staff flag for {job.conversation_id}: {result.message}", flush=True)
    return result.ok


async def handle_job(
    job: AgentJob, attempt: int, max_attempts: int, before_reply: Callable[[], Awaitable[None]],
) -> bool:
    """Runs one chat; True means done (remove it), False leaves it for a retry."""
    run: RunDetails | None = None
    payload: dict = {"reply": "", "agent": None, "handover_failed": False, "detail": None}
    try:
        history = await fetch_history(job)
        run = read_run_details(history)
        result = await run_agent(AgentRunInput(
            tenant_domain=job.tenant_domain,
            tenant_id=run.tenant_id,
            agent_key=run.agent_key,
            messages=history["messages"],
            contact_phone=run.contact_phone,
            contact_name=run.contact_name,
            branch_id=run.branch_id,
            message_ref=run.message_ref,
            conversation_id=job.conversation_id,
            welcome_available=bool((history.get("welcome") or {}).get("available")),
        ))
        payload.update(outcome="replied", reply=result.reply, agent=result.agent, handover_failed=result.handover_failed)
    except AgentSwitchedOff as exc:
        payload.update(outcome="agent_off", detail=str(exc))
    except ConversationGone as exc:
        print(f"[agent worker] conversation {job.conversation_id} is gone, dropped: {exc}", flush=True)
        return True
    except NoRunDetails as exc:
        print(f"[agent worker] no usable run details for {job.conversation_id}, dropped: {exc}", flush=True)
        return True
    except Exception as exc:  # noqa: BLE001 - nothing was sent yet, so a retry is safe
        print(f"[agent worker] run {attempt}/{max_attempts} failed for {job.conversation_id}: {exc!r}", flush=True)
        if attempt < max_attempts:
            return False
        if run is None:
            print(f"[agent worker] gave up on {job.conversation_id} before reading its run details", flush=True)
            return True
        payload.update(outcome="failed", detail=str(exc), handover_failed=not await flag_give_up(job, run))

    # Once the reply is posted the chat is never retried, as a retry could send it twice.
    await before_reply()
    await whatsapp_callback.report_agent_reply(job.tenant_domain, job.conversation_id, {"message_ref": run.message_ref, **payload})
    return True


async def process_claim(queue: AgentQueue, claim: Claim, worker_id: str, max_attempts: int) -> None:
    job = parse_member(claim.member)
    if job is None:
        print(f"[agent worker] unreadable chat {claim.member!r} dropped", flush=True)
        await queue.finish(claim, worker_id)
        return

    async def keep_locked() -> None:
        try:
            await queue.extend(claim, worker_id)
        except Exception as exc:  # noqa: BLE001 - the reply still goes out
            print(f"[agent worker] couldn't extend the lock on {claim.member}: {exc!r}", flush=True)

    attempt = claim.attempts + 1
    if await handle_job(job, attempt, max_attempts, keep_locked):
        await queue.finish(claim, worker_id)
    else:
        await queue.retry(claim, worker_id, retry_delay(attempt))


async def _pause(stop: asyncio.Event, seconds: float) -> None:
    try:
        await asyncio.wait_for(stop.wait(), timeout=seconds)
    except TimeoutError:
        pass


async def _poll(queue: AgentQueue, max_attempts: int, stop: asyncio.Event) -> None:
    worker_id = uuid.uuid4().hex
    while not stop.is_set():
        try:
            claim = await queue.claim(worker_id)
            if claim is None:
                await _pause(stop, _POLL_SECONDS)
                continue
            await process_claim(queue, claim, worker_id, max_attempts)
        except Exception as exc:  # noqa: BLE001 - keep polling; an unfinished chat's lock expires and it runs again
            print(f"[agent worker] poll failed: {exc!r}", flush=True)
            await _pause(stop, _POLL_ERROR_PAUSE_SECONDS)


async def main() -> None:
    if not settings.redis_url or not whatsapp_callback.configured():
        raise SystemExit("REDIS_URL, WHATSAPP_API_URL and WHATSAPP_INTERNAL_API_KEY must be set.")

    client = aioredis.from_url(settings.redis_url)
    queue = AgentQueue(client)
    stop = asyncio.Event()
    # On shutdown each poller finishes its current chat, then stops.
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)

    max_attempts = settings.agent_worker_max_attempts
    print(f"[agent worker] listening with {settings.agent_worker_concurrency} pollers, max attempts {max_attempts}", flush=True)
    if settings.agent_fake_model:
        print("[agent worker] LOAD TEST: the fake model replaces Bedrock", flush=True)
    try:
        await asyncio.gather(*(_poll(queue, max_attempts, stop) for _ in range(settings.agent_worker_concurrency)))
    finally:
        await close_shared_http()
        await client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
