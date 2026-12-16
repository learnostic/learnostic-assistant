import asyncio
import json

import pytest

from app import whatsapp_callback, worker
from app.agent_engine import AgentRunResult, AgentSwitchedOff, EngineError

JOB = worker.AgentJob(
    tenant_domain="tutoringclub", tenant_id=1, agent_key="sales-agent", conversation_id="conv-1",
    contact_phone="+971501234567", contact_name="Avery", branch_id=None, message_ref="msg-1",
)


@pytest.fixture
def world(monkeypatch):
    state = {"reports": [], "runs": [], "history": [{"role": "user", "content": "hi"}], "outcome": None, "hidden": 0}

    async def fake_history(_job):
        if isinstance(state["history"], Exception):
            raise state["history"]
        return state["history"]

    async def fake_run(run_input):
        state["runs"].append(run_input)
        if isinstance(state["outcome"], Exception):
            raise state["outcome"]
        return state["outcome"]

    async def fake_report(tenant_domain, conversation_id, payload):
        state["reports"].append((tenant_domain, conversation_id, payload))
        return True

    monkeypatch.setattr(worker, "fetch_history", fake_history)
    monkeypatch.setattr(worker, "run_agent", fake_run)
    monkeypatch.setattr(whatsapp_callback, "report_agent_reply", fake_report)
    return state


def handle(state, receive_count=1, max_receives=3):
    async def keep_hidden():
        state["hidden"] += 1

    return asyncio.run(worker.handle_job(JOB, receive_count, max_receives, keep_hidden))


def test_a_reply_is_sent_back_and_the_job_deleted(world):
    world["outcome"] = AgentRunResult(reply="Hi!", agent={"id": 1, "name": "Sage"})

    assert handle(world) is True
    run = world["runs"][0]
    assert (run.messages, run.contact_name, run.message_ref, run.test_mode) == (world["history"], "Avery", "msg-1", False)
    assert world["reports"] == [("tutoringclub", "conv-1", {
        "message_ref": "msg-1", "reply": "Hi!", "agent": {"id": 1, "name": "Sage"},
        "handover_failed": False, "detail": None, "outcome": "replied",
    })]
    assert world["hidden"] == 1


def test_a_switched_off_agent_is_reported_once(world):
    world["outcome"] = AgentSwitchedOff("Sage's WhatsApp is switched off.")

    assert handle(world) is True
    assert world["reports"][0][2]["outcome"] == "agent_off"


@pytest.mark.parametrize("failure", ["history", "run"])
def test_a_failure_before_the_reply_is_left_for_sqs_to_retry(world, failure):
    world["history" if failure == "history" else "outcome"] = EngineError("Couldn't reach the CRM")

    assert handle(world, receive_count=2, max_receives=3) is False
    assert world["reports"] == []


def test_the_last_try_reports_the_failure_so_staff_are_told(world):
    world["outcome"] = EngineError("Couldn't reach the CRM")

    assert handle(world, receive_count=3, max_receives=3) is True
    payload = world["reports"][0][2]
    assert (payload["outcome"], payload["detail"]) == ("failed", "Couldn't reach the CRM")


def test_a_gone_conversation_is_dropped_without_a_reply(world):
    world["history"] = worker.ConversationGone("Conversation not found")

    assert handle(world) is True
    assert world["reports"] == [] and world["runs"] == []


class FakeSqs:
    def __init__(self, attributes=None):
        self.attributes = attributes
        self.deleted = []

    def delete_message(self, QueueUrl, ReceiptHandle):
        self.deleted.append(ReceiptHandle)

    def change_message_visibility(self, **_kwargs):
        pass

    def get_queue_attributes(self, **_kwargs):
        if self.attributes is None:
            raise RuntimeError("AccessDenied")
        return {"Attributes": self.attributes}


def test_an_unreadable_job_is_dropped(world):
    sqs = FakeSqs()
    asyncio.run(worker.process_message(sqs, "q", {"MessageId": "m", "ReceiptHandle": "r", "Body": "{}"}, 3))
    assert sqs.deleted == ["r"] and world["runs"] == []


def test_the_receive_count_comes_from_sqs(world):
    world["outcome"] = EngineError("down")
    sqs = FakeSqs()
    message = {"MessageId": "m", "ReceiptHandle": "r", "Body": JOB.model_dump_json(),
               "Attributes": {"ApproximateReceiveCount": "3"}}

    asyncio.run(worker.process_message(sqs, "q", message, 3))
    assert sqs.deleted == ["r"] and world["reports"][0][2]["outcome"] == "failed"


def test_max_receives_comes_from_the_redrive_policy():
    policy = {"RedrivePolicy": json.dumps({"deadLetterTargetArn": "arn", "maxReceiveCount": 5})}
    assert worker.read_max_receives(FakeSqs(policy), "q") == 5
    assert worker.read_max_receives(FakeSqs(None), "q") == 3
