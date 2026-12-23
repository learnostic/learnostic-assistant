import asyncio
import os

import pytest
import redis.asyncio as aioredis

from app import whatsapp_callback, worker
from app.agent_engine import AgentRunResult, AgentSwitchedOff, EngineError

JOB = worker.AgentJob(tenant_domain="tutoringclub", conversation_id="conv-1")
RUN = {"tenantId": 1, "agentKey": "sales-agent", "contactPhone": "+971501234567", "contactName": "Avery",
       "branchId": None, "messageRef": "msg-1"}


@pytest.fixture
def world(monkeypatch):
    state = {"reports": [], "runs": [], "history": [{"role": "user", "content": "hi"}], "outcome": None,
             "kept": 0, "run": dict(RUN)}

    async def fake_history(_job):
        if isinstance(state["history"], Exception):
            raise state["history"]
        return {"messages": state["history"], "welcome": {"available": state.get("welcome", False)}, "run": state["run"]}

    async def fake_run(run_input):
        state["runs"].append(run_input)
        if isinstance(state["outcome"], Exception):
            raise state["outcome"]
        return state["outcome"]

    async def fake_report(tenant_domain, conversation_id, payload):
        state["reports"].append((tenant_domain, conversation_id, payload))
        return True

    async def fake_flag(job, run):
        state.setdefault("flags", []).append((job.conversation_id, run.contact_phone))
        return state.get("flag_ok", True)

    monkeypatch.setattr(worker, "flag_give_up", fake_flag)
    monkeypatch.setattr(worker, "fetch_history", fake_history)
    monkeypatch.setattr(worker, "run_agent", fake_run)
    monkeypatch.setattr(whatsapp_callback, "report_agent_reply", fake_report)
    return state


def handle(state, attempt=1, max_attempts=3):
    async def keep_locked():
        state["kept"] += 1

    return asyncio.run(worker.handle_job(JOB, attempt, max_attempts, keep_locked))


def test_a_reply_is_sent_back_with_the_run_details_from_the_history(world):
    world["outcome"] = AgentRunResult(reply="Hi!", agent={"id": 1, "name": "Sage"})

    assert handle(world) is True
    run = world["runs"][0]
    assert (run.messages, run.contact_name, run.contact_phone, run.message_ref) == (world["history"], "Avery", "+971501234567", "msg-1")
    assert (run.tenant_id, run.agent_key, run.conversation_id, run.welcome_available) == (1, "sales-agent", "conv-1", False)
    assert world["reports"] == [("tutoringclub", "conv-1", {
        "message_ref": "msg-1", "reply": "Hi!", "agent": {"id": 1, "name": "Sage"},
        "handover_failed": False, "detail": None, "outcome": "replied",
    })]
    assert world["kept"] == 1


def test_the_welcome_flag_reaches_the_run(world):
    world["outcome"] = AgentRunResult(reply="Hi!", agent={"id": 1, "name": "Sage"})
    world["welcome"] = True

    handle(world)
    assert world["runs"][0].welcome_available is True


def test_a_switched_off_agent_is_reported_once(world):
    world["outcome"] = AgentSwitchedOff("Sage's WhatsApp is switched off.")

    assert handle(world) is True
    assert world["reports"][0][2]["outcome"] == "agent_off"


@pytest.mark.parametrize("failure", ["history", "run"])
def test_a_failure_before_the_reply_is_left_for_a_retry(world, failure):
    world["history" if failure == "history" else "outcome"] = EngineError("Couldn't reach the CRM")

    assert handle(world, attempt=2, max_attempts=3) is False
    assert world["reports"] == []


def test_the_last_try_flags_staff_and_reports_the_failure(world):
    world["outcome"] = EngineError("Couldn't reach the CRM")

    assert handle(world, attempt=3, max_attempts=3) is True
    assert world["flags"] == [("conv-1", "+971501234567")]
    payload = world["reports"][0][2]
    assert (payload["outcome"], payload["detail"], payload["message_ref"]) == ("failed", "Couldn't reach the CRM", "msg-1")
    assert payload["handover_failed"] is False


def test_a_refused_staff_flag_is_reported_as_a_failed_hand_over(world):
    world["outcome"] = EngineError("Couldn't reach the CRM")
    world["flag_ok"] = False

    handle(world, attempt=3, max_attempts=3)
    assert world["reports"][0][2]["handover_failed"] is True


def test_earlier_tries_dont_flag_staff(world):
    world["outcome"] = EngineError("Couldn't reach the CRM")

    handle(world, attempt=2, max_attempts=3)
    assert "flags" not in world


class FakeAgentApi:
    calls = []

    def __init__(self, tenant_domain, agent_key, contact_phone=None):
        self.args = (tenant_domain, agent_key, contact_phone)

    async def write(self, method, path, body, idempotency_key, dry_run):
        FakeAgentApi.calls.append((self.args, method, path, body["reason_code"], idempotency_key, dry_run))
        return type("Result", (), {"ok": True, "message": ""})()


def test_the_give_up_flag_goes_on_the_contact_as_agent_failed(monkeypatch):
    FakeAgentApi.calls = []
    monkeypatch.setattr(worker, "AgentApi", FakeAgentApi)

    assert asyncio.run(worker.flag_give_up(JOB, worker.RunDetails.model_validate(RUN))) is True
    assert FakeAgentApi.calls == [(("tutoringclub", "sales-agent", "+971501234567"), "POST", "/attention",
                                   "agent_failed", "msg-1:give-up", False)]
    assert asyncio.run(worker.flag_give_up(JOB, worker.RunDetails.model_validate({**RUN, "contactPhone": None}))) is False


def test_the_last_try_without_a_history_gives_up_quietly(world):
    world["history"] = EngineError("whatsapp-api down")

    assert handle(world, attempt=3, max_attempts=3) is True
    assert world["reports"] == []


def test_a_gone_conversation_is_dropped_without_a_reply(world):
    world["history"] = worker.ConversationGone("Conversation not found")

    assert handle(world) is True
    assert world["reports"] == [] and world["runs"] == []


@pytest.mark.parametrize("run", [{**RUN, "tenantId": None}, {**RUN, "messageRef": None}, None])
def test_missing_run_details_are_dropped_not_retried(world, run):
    world["run"] = run

    assert handle(world) is True
    assert world["reports"] == [] and world["runs"] == []


def test_the_retry_wait_doubles_up_to_two_minutes():
    assert [worker.retry_delay(n) for n in range(1, 6)] == [10, 20, 40, 80, 120]


def test_the_member_is_tenant_and_conversation():
    assert worker.parse_member("tutoringclub:conv-1") == JOB
    assert worker.parse_member("no-conversation") is None


class FakeQueue:
    def __init__(self):
        self.calls = []

    async def extend(self, claim, worker_id):
        self.calls.append(("extend", claim.member))

    async def finish(self, claim, worker_id):
        self.calls.append(("finish", claim.member))

    async def retry(self, claim, worker_id, delay):
        self.calls.append(("retry", claim.member, delay))
        return claim.attempts + 1


def test_a_done_chat_is_finished_and_its_lock_kept_for_the_reply(world):
    world["outcome"] = AgentRunResult(reply="Hi!", agent={"id": 1, "name": "Sage"})
    queue = FakeQueue()

    asyncio.run(worker.process_claim(queue, worker.Claim("tutoringclub:conv-1", "1000", 0), "w", 5))
    assert queue.calls == [("extend", "tutoringclub:conv-1"), ("finish", "tutoringclub:conv-1")]


def test_a_failed_chat_backs_off_by_its_try_number(world):
    world["outcome"] = EngineError("Too Many Attempts.")
    queue = FakeQueue()

    asyncio.run(worker.process_claim(queue, worker.Claim("tutoringclub:conv-1", "1000", 1), "w", 5))
    assert queue.calls == [("retry", "tutoringclub:conv-1", 20)]


def test_an_unreadable_chat_is_removed(world):
    queue = FakeQueue()

    asyncio.run(worker.process_claim(queue, worker.Claim("garbage", "1000", 0), "w", 5))
    assert queue.calls == [("finish", "garbage")] and world["runs"] == []


# The Lua scripts against a real Redis; db 15 keeps them away from whatsapp-api's data.
REDIS_URL = os.environ.get("AGENT_TEST_REDIS_URL", "redis://localhost:56379/15")


def redis_test(body):
    async def run():
        client = aioredis.from_url(REDIS_URL)
        try:
            await client.ping()
        except Exception:  # noqa: BLE001
            await client.aclose()
            pytest.skip(f"no Redis at {REDIS_URL}")
        await client.flushdb()
        try:
            await body(client, worker.AgentQueue(client))
        finally:
            await client.flushdb()
            await client.aclose()

    asyncio.run(run())


async def now_ms(client) -> int:
    seconds, micros = await client.time()
    return seconds * 1000 + micros // 1000


def test_only_chats_quiet_long_enough_are_claimed_and_locked(monkeypatch):
    monkeypatch.setattr(worker.settings, "agent_quiet_seconds", 20)

    async def body(client, queue):
        now = await now_ms(client)
        await client.zadd(worker.WAITING_KEY, {"t:quiet": now - 25_000, "t:typing": now - 5_000})

        claim = await queue.claim("w1")
        assert claim.member == "t:quiet" and claim.attempts == 0
        assert await client.get("{sage}:lock:t:quiet") == b"w1"
        assert 0 < await client.ttl("{sage}:lock:t:quiet") <= 90
        assert await queue.claim("w2") is None

    redis_test(body)


def test_with_no_quiet_window_a_new_message_is_claimed_at_once(monkeypatch):
    monkeypatch.setattr(worker.settings, "agent_quiet_seconds", 0)

    async def body(client, queue):
        await client.zadd(worker.WAITING_KEY, {"t:just-now": await now_ms(client)})
        assert (await queue.claim("w1")).member == "t:just-now"

    redis_test(body)


def test_finish_keeps_a_chat_that_got_a_new_message_and_only_frees_its_own_lock():
    async def body(client, queue):
        now = await now_ms(client)
        await client.zadd(worker.WAITING_KEY, {"t:a": now - 25_000, "t:b": now - 25_000})
        first, second = await queue.claim("w1"), await queue.claim("w1")

        await queue.finish(first, "w1")
        await client.zadd(worker.WAITING_KEY, {second.member: now}, gt=True)
        await client.set(f"{{sage}}:lock:{second.member}", "someone-else")
        await queue.finish(second, "w1")

        assert await client.zscore(worker.WAITING_KEY, first.member) is None
        assert await client.zscore(worker.WAITING_KEY, second.member) == now
        assert await client.get(f"{{sage}}:lock:{first.member}") is None
        assert await client.get(f"{{sage}}:lock:{second.member}") == b"someone-else"

    redis_test(body)


def test_retry_counts_the_try_and_hides_the_chat_until_the_backoff_ends():
    async def body(client, queue):
        now = await now_ms(client)
        await client.zadd(worker.WAITING_KEY, {"t:a": now - 25_000})
        claim = await queue.claim("w1")

        assert await queue.retry(claim, "w1", 10) == 1
        assert await client.get("{sage}:lock:t:a") is None
        assert 0 < await client.ttl("{sage}:backoff:t:a") <= 10
        assert await queue.claim("w1") is None

        await client.delete("{sage}:backoff:t:a")
        again = await queue.claim("w1")
        assert again.attempts == 1
        await queue.finish(again, "w1")
        assert await client.get("{sage}:attempts:t:a") is None

    redis_test(body)


def test_extend_renews_only_its_own_lock():
    async def body(client, queue):
        now = await now_ms(client)
        await client.zadd(worker.WAITING_KEY, {"t:a": now - 25_000})
        claim = await queue.claim("w1")
        await client.expire("{sage}:lock:t:a", 5)

        await queue.extend(claim, "w2")
        assert await client.ttl("{sage}:lock:t:a") <= 5
        await queue.extend(claim, "w1")
        assert await client.ttl("{sage}:lock:t:a") > 5

    redis_test(body)
