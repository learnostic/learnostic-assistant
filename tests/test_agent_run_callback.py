import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main, whatsapp_callback
from app.agent_engine import AgentRunResult, AgentSwitchedOff, EngineError
from app.config import settings

KEY = "test-internal-key"
BODY = {
    "tenant_domain": "tutoringclub", "tenant_id": 1, "agent_key": "sales-agent",
    "messages": [{"role": "user", "content": "hi"}], "contact_phone": "+971501234567",
    "message_ref": "msg-1", "conversation_id": "conv-1",
}


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setattr(settings, "laravel_internal_api_key", KEY)
    monkeypatch.setattr(settings, "whatsapp_api_url", "http://whatsapp-api")
    monkeypatch.setattr(settings, "whatsapp_internal_api_key", "wa-key")
    reports = []

    async def fake_report(tenant_domain, conversation_id, payload):
        reports.append((tenant_domain, conversation_id, payload))
        return True

    monkeypatch.setattr(whatsapp_callback, "report_agent_reply", fake_report)
    return reports


def post(body=BODY):
    return TestClient(main.app).post("/agent/run", json=body, headers={"x-internal-api-key": KEY})


def fake_run(outcome):
    async def run(_input):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return run


def test_run_is_accepted_at_once_and_the_reply_is_sent_back(configured, monkeypatch):
    monkeypatch.setattr(main, "run_agent", fake_run(AgentRunResult(reply="Hi!", agent={"id": 1, "name": "Sage"})))

    response = post()

    assert response.status_code == 202
    assert configured == [("tutoringclub", "conv-1", {
        "message_ref": "msg-1", "reply": "Hi!", "agent": {"id": 1, "name": "Sage"},
        "handover_failed": False, "detail": None, "outcome": "replied",
    })]


@pytest.mark.parametrize("error, outcome", [
    (AgentSwitchedOff("Sage is inactive, so it can't act."), "agent_off"),
    (EngineError("Couldn't reach the CRM"), "failed"),
    (RuntimeError("boom"), "failed"),
])
def test_switched_off_and_failed_runs_are_reported_too(configured, monkeypatch, error, outcome):
    monkeypatch.setattr(main, "run_agent", fake_run(error))

    assert post().status_code == 202
    payload = configured[0][2]
    assert (payload["outcome"], payload["reply"], payload["detail"]) == (outcome, "", str(error))


def test_a_run_without_a_conversation_is_refused(configured):
    assert post({**BODY, "conversation_id": None}).status_code == 422
    assert configured == []


class FakeHttp:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    async def post(self, url, json, headers, timeout=None):
        self.calls.append((url, json, headers))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return httpx.Response(outcome)


@pytest.fixture
def callback_http(monkeypatch):
    monkeypatch.setattr(settings, "whatsapp_api_url", "http://whatsapp-api/")
    monkeypatch.setattr(settings, "whatsapp_internal_api_key", "wa-key")

    async def no_wait(_seconds):
        return None

    monkeypatch.setattr(whatsapp_callback.asyncio, "sleep", no_wait)

    def install(outcomes):
        http = FakeHttp(outcomes)
        monkeypatch.setattr(whatsapp_callback, "shared_http", lambda: http)
        return http

    return install


def test_the_callback_retries_only_while_whatsapp_api_is_unreachable(callback_http):
    http = callback_http([httpx.ConnectError("down"), httpx.ConnectError("down"), 200])

    assert asyncio.run(whatsapp_callback.report_agent_reply("tutoringclub", "conv-1", {"outcome": "replied"})) is True
    assert len(http.calls) == 3
    url, _, headers = http.calls[0]
    assert url == "http://whatsapp-api/api/internal/agent/tenants/tutoringclub/conversations/conv-1/replies"
    assert headers["x-internal-api-key"] == "wa-key"


@pytest.mark.parametrize("outcome", [500, 404, httpx.ReadTimeout("slow")])
def test_a_callback_that_reached_whatsapp_api_is_never_retried(callback_http, outcome):
    # The reply may already be on its way to Meta, so a retry could send it twice.
    http = callback_http([outcome])
    assert asyncio.run(whatsapp_callback.report_agent_reply("t", "c", {})) is False
    assert len(http.calls) == 1


def test_a_dead_whatsapp_api_is_given_up_on(callback_http):
    http = callback_http([httpx.ConnectError("down")] * 4)
    assert asyncio.run(whatsapp_callback.report_agent_reply("t", "c", {})) is False
    assert len(http.calls) == 4
