import asyncio
import time
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from app import agent_engine
from app.agent_engine import TOOLS_BY_NAME, AgentRunInput, AgentSwitchedOff, available_tools, run_agent, summarize_lookup, tool_definitions, trim_history
from app.ingestion import knowledge_base_filter, search_knowledge_base
from app.mpa_client import ApiResult, MpaClientError

CONFIG = {
    "agent": {"name": "Sage", "business_name": "Tutoring Club Dubai", "core_prompt": "You are Sage.", "core_guardrails": "Be kind."},
    "effective_tools": [
        "look_up_contact", "flag_attention_needed", "get_item_info", "search_knowledge_base",
        "create_or_update_item", "move_stage_or_pipeline", "add_comment",
    ],
    "knowledge_base_doc_ids": ["doc-1", "doc-2"],
    "fallback_pipeline": {"slug": "enquiries", "name": "Enquiries"},
    "routing": {"pipelines": [{"slug": "leads", "name": "Leads", "description": "New enquiries", "stages": [], "types": []}]},
    "modules": {"crm": True, "whatsapp": True, "knowledge_base": True},
}


PHONE = "+971501234567"
# The contact's records, shown to the model as item_1 (id 5), item_2 (id 41) and student_1 (id 3).
KNOWN = {
    "found": True,
    "students": [{"id": 3, "name": "Sam Lee"}],
    "parents": [],
    "items": [{"id": 5, "name": "Ann", "stage": {"open": True}}, {"id": 41, "name": "Sam", "stage": {"open": True}}],
}


class FakeApi:
    tenant_domain = "tutoring-club"
    agent_key = "sales-agent"

    def __init__(self, config=CONFIG, writes=None, lookup=None):
        self.config = config
        self.writes_responses = list(writes or [])
        self.lookup = lookup or {"found": False, "students": [], "parents": [], "items": []}
        self.calls = []

    async def read(self, path, params=None):
        self.calls.append(("read", path, params))
        if path == "/agent/config":
            return ApiResult(200, {"data": self.config})
        if path == "/contacts/lookup":
            return ApiResult(200, {"data": self.lookup})
        return ApiResult(200, {"data": {"id": 7}})

    async def write(self, method, path, body, idempotency_key, dry_run):
        self.calls.append(("write", method, path, body, idempotency_key, dry_run))
        if self.writes_responses:
            return self.writes_responses.pop(0)
        return ApiResult(200, {"dry_run": True, "would": {"action": "x", "pipeline": "leads", "stage": "New", "result": {"name": "Ann"}}})


def tool_use(name, args, block_id):
    return SimpleNamespace(type="tool_use", name=name, input=args, id=block_id)


def text(value):
    return SimpleNamespace(type="text", text=value)


class FakeLlm:
    """Plays back scripted responses and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self

    async def create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs, default=lambda o: o.__dict__)))
        return self.responses.pop(0)


def response(stop_reason, *blocks):
    return SimpleNamespace(stop_reason=stop_reason, content=list(blocks))


def kb_returning(chunks):
    async def kb_search(*_):
        return chunks

    return kb_search


def run(llm, api, **overrides):
    params = dict(
        tenant_domain="tutoring-club", tenant_id=1, agent_key="sales-agent",
        messages=[{"role": "user", "content": "Hi, do you have maths classes for my 8 year old?"}], test_mode=True,
    )
    params.update(overrides)
    return asyncio.run(run_agent(AgentRunInput(**params), api=api, llm=llm, kb_search=kb_returning(["Maths for ages 6-12."])))


def test_test_mode_writes_are_dry_runs_with_one_idempotency_key_each():
    api = FakeApi(lookup=KNOWN)
    llm = FakeLlm([
        response("tool_use", tool_use("create_item", {"pipeline": "leads", "name": "Ann", "stage": "new"}, "t1"),
                 tool_use("add_comment", {"item_id": "item_1", "body": "Asked about maths"}, "t2")),
        response("tool_use", tool_use("get_item_info", {"item_id": "item_1"}, "t3")),
        response("end_turn", text("Done.")),
    ])

    run(llm, api, contact_phone=PHONE)

    writes = [c for c in api.calls if c[0] == "write"]
    assert [w[5] for w in writes] == [True, True]
    keys = [w[4] for w in writes]
    batch = keys[0].split(":")[0]
    assert keys == [f"{batch}:1", f"{batch}:2"]
    assert all(c[0] != "write" for c in api.calls if c[1] == "/items/5")


def test_live_mode_writes_are_not_dry_runs():
    api = FakeApi(writes=[ApiResult(201, {"data": {"id": 9}})], lookup=KNOWN)
    llm = FakeLlm([response("tool_use", tool_use("add_comment", {"item_id": "item_1", "body": "x"}, "t1")), response("end_turn", text("ok"))])

    result = run(llm, api, test_mode=False, contact_phone=PHONE)

    assert [c[5] for c in api.calls if c[0] == "write"] == [False]
    assert result.steps[-1]["simulated"] is False


def test_tool_mapping_to_laravel_routes():
    api = FakeApi(lookup=KNOWN)
    llm = FakeLlm([
        response("tool_use",
                 tool_use("create_item", {"pipeline": "leads", "name": "Ann", "stage": "contacted", "type_id": 3, "source": "instagram"}, "a"),
                 tool_use("move_stage", {"pipeline": "leads", "item_id": "item_1", "stage": "won", "note": "Enrolled"}, "b"),
                 tool_use("update_item", {"pipeline": "leads", "item_id": "item_1", "type_id": 4}, "c"),
                 tool_use("flag_attention_needed", {"item_id": "item_1", "reason": "Upset parent"}, "d")),
        response("end_turn", text("ok")),
    ])

    run(llm, api, contact_phone="+971501234567", branch_id=2)

    writes = {c[2]: (c[1], c[3]) for c in api.calls if c[0] == "write"}
    # The source is always WhatsApp, whatever the model sends.
    assert writes["/pipelines/leads/items"] == (
        "POST",
        {"name": "Ann", "type_id": 3, "source": "whatsapp", "status": "contacted", "branch_id": 2},
    )
    patches = [c for c in api.calls if c[0] == "write" and c[1] == "PATCH"]
    assert [p[3] for p in patches] == [{"status": "won", "note": "Enrolled"}, {"type_id": 4}]
    assert writes["/items/5/attention"] == ("POST", {"reason": "Upset parent"})


def test_only_effective_tools_are_offered_and_kb_needs_documents():
    names = [t.name for t in available_tools(CONFIG)]
    assert "book_assessment" not in names and "create_student" not in names
    assert {"create_item", "update_item", "move_stage", "search_knowledge_base"} <= set(names)

    no_docs = {**CONFIG, "knowledge_base_doc_ids": []}
    assert "search_knowledge_base" not in [t.name for t in available_tools(no_docs)]

    llm = FakeLlm([response("end_turn", text("Hello"))])
    run(llm, FakeApi(config=no_docs))
    assert "search_knowledge_base" not in [t["name"] for t in llm.requests[0]["tools"]]


def test_unoffered_tool_call_is_refused_without_calling_laravel():
    api = FakeApi()
    llm = FakeLlm([response("tool_use", tool_use("book_assessment", {"student_id": 1}, "x")), response("end_turn", text("ok"))])

    run(llm, api)

    assert not [c for c in api.calls if c[0] == "write"]
    tool_result = llm.requests[1]["messages"][-1]["content"][0]
    assert tool_result["is_error"] is True


def test_knowledge_base_filter_is_tenant_and_documents():
    query_filter = knowledge_base_filter(1, ["doc-1", "doc-2"])
    conditions = {c.key: c.match for c in query_filter.must}
    assert conditions["tenant_id"].value == "1"
    assert conditions["doc_id"].any == ["doc-1", "doc-2"]
    assert asyncio.run(search_knowledge_base(1, "anything", [])) == []


def test_search_uses_the_agents_documents_and_reports_a_step():
    api = FakeApi()
    seen = []
    llm = FakeLlm([response("tool_use", tool_use("search_knowledge_base", {"query": "maths classes"}, "k")),
                   response("end_turn", text("Yes, we do."))])

    async def kb_search(tenant, q, docs):
        seen.append((tenant, q, docs))
        return ["Maths for ages 6-12."]

    result = asyncio.run(run_agent(
        AgentRunInput(tenant_domain="tutoring-club", tenant_id=1, agent_key="sales-agent",
                      messages=[{"role": "user", "content": "maths?"}], test_mode=True),
        api=api, llm=llm, kb_search=kb_search,
    ))

    assert seen == [(1, "maths classes", ["doc-1", "doc-2"])]
    assert result.steps == [{"type": "read", "tool": "search_knowledge_base", "label": "search knowledge base",
                             "simulated": False, "used_node": "knowledge_base", "detail": "maths classes"}]
    assert result.reply == "Yes, we do."


def test_steps_for_lookup_simulated_write_and_failed_write():
    api = FakeApi(writes=[
        ApiResult(200, {"dry_run": True, "would": {"action": "create_lead", "pipeline": "leads", "stage": "New", "result": {}}}),
        ApiResult(422, {"message": "This contact already has an open item in Leads (#41)."}),
    ], lookup={"found": True, "students": [], "parents": [], "items": [{"id": 41}]})
    llm = FakeLlm([
        response("tool_use", tool_use("create_item", {"pipeline": "leads", "name": "Ann"}, "a")),
        response("tool_use", tool_use("create_item", {"pipeline": "leads", "name": "Ann"}, "b")),
        response("end_turn", text("ok")),
    ])

    result = run(llm, api, contact_phone="+971501234567")

    assert result.steps[0] == {"type": "read", "tool": "look_up_contact", "label": "look up contact",
                               "simulated": False, "used_node": "tools", "detail": "Lead with 1 closed item"}
    assert result.steps[1] == {"type": "write", "tool": "create_or_update_item", "label": "create item",
                               "simulated": True, "used_node": "pipelines", "detail": "leads · New · Ann"}
    assert result.steps[2]["simulated"] is False
    assert result.steps[2]["detail"] == "Not done: This contact already has an open item in Leads (#41)."


def test_lookup_runs_in_code_before_the_model_and_sets_the_scenario():
    api = FakeApi(lookup={"found": True, "students": [{"id": 3, "name": "Sam"}], "parents": [], "items": []})
    llm = FakeLlm([response("end_turn", text("Hi Sam's family!"))])

    run(llm, api, contact_phone="+971501234567")

    assert api.calls[1][:2] == ("read", "/contacts/lookup")
    system = llm.requests[0]["system"]
    assert system[0]["cache_control"] == {"type": "ephemeral"}
    assert "You are Sage." in system[0]["text"] and "Be kind." in system[0]["text"]
    assert "Scenario: existing contact" in system[1]["text"]


def test_the_context_adds_a_business_name_only_when_one_is_sent():
    llm = FakeLlm([response("end_turn", text("Hi"))])
    run(llm, FakeApi())
    assert "Your name is Sage. You are the assistant of Tutoring Club Dubai." in llm.requests[0]["system"][1]["text"]

    nameless = {**CONFIG, "agent": {**CONFIG["agent"], "business_name": None}}
    llm = FakeLlm([response("end_turn", text("Hi"))])
    run(llm, FakeApi(config=nameless))
    context = llm.requests[0]["system"][1]["text"]
    assert "Your name is Sage.\n" in context and "assistant of" not in context and "isn't known" not in context


def test_the_centers_preferences_come_after_the_locked_rules():
    instructions = {"style": "Be warm.\nReply in 2-4 sentences.", "never_discuss": ["Competitors", " Staff salaries "], "additional": "Mention the summer camp."}
    config = {**CONFIG, "agent": {**CONFIG["agent"], "tenant_instructions": instructions}}
    llm = FakeLlm([response("end_turn", text("Hi"))])
    run(llm, FakeApi(config=config))
    stable = llm.requests[0]["system"][0]["text"]

    assert stable.index("# How your tools work") < stable.index("# The center's preferences")
    assert "follow the rules above" in stable
    assert "## How to write\nBe warm.\nReply in 2-4 sentences." in stable
    assert "## Never discuss\nCompetitors; Staff salaries." in stable
    assert "## Additional instructions\nMention the summer camp." in stable
    assert "briefly" not in stable


def test_empty_preferences_are_left_out():
    empty = {**CONFIG, "agent": {**CONFIG["agent"], "tenant_instructions": {"style": "Be warm.", "never_discuss": [], "additional": "  "}}}
    llm = FakeLlm([response("end_turn", text("Hi"))])
    run(llm, FakeApi(config=empty))
    stable = llm.requests[0]["system"][0]["text"]
    assert "## How to write" in stable and "## Never discuss" not in stable and "## Additional instructions" not in stable

    for missing in (None, {"style": "", "never_discuss": [], "additional": ""}):
        config = {**CONFIG, "agent": {**CONFIG["agent"], "tenant_instructions": missing}}
        llm = FakeLlm([response("end_turn", text("Hi"))])
        run(llm, FakeApi(config=config))
        assert "The center's preferences" not in llm.requests[0]["system"][0]["text"]


def test_the_context_carries_the_contacts_whatsapp_name():
    llm = FakeLlm([response("end_turn", text("Hi"))])
    run(llm, FakeApi(), contact_name="  Avery Novak ")
    assert '"whatsapp_name": "Avery Novak"' in llm.requests[0]["system"][1]["text"]

    llm = FakeLlm([response("end_turn", text("Hi"))])
    run(llm, FakeApi())
    assert "whatsapp_name" not in llm.requests[0]["system"][1]["text"]


def test_no_phone_means_new_contact_and_no_lookup():
    api = FakeApi()
    llm = FakeLlm([response("end_turn", text("Hello"))])

    result = run(llm, api)

    assert not [c for c in api.calls if c[1] == "/contacts/lookup"]
    assert "Scenario: new contact" in llm.requests[0]["system"][1]["text"]
    assert result.steps == []


@pytest.mark.parametrize("modules", [{"crm": True, "whatsapp": False, "knowledge_base": True}, None])
def test_a_switched_off_whatsapp_declines_live_runs_before_the_model(modules):
    api = FakeApi(config={**CONFIG, "modules": modules})
    llm = FakeLlm([])

    with pytest.raises(AgentSwitchedOff, match="Sage's WhatsApp is switched off."):
        run(llm, api, test_mode=False, contact_phone="+971501234567")

    assert [c[1] for c in api.calls] == ["/agent/config"]
    assert llm.requests == []


def test_an_inactive_agent_is_declined_like_a_switched_off_one():
    class InactiveApi(FakeApi):
        async def read(self, path, params=None):
            self.calls.append(("read", path, params))
            return ApiResult(403, {"message": "Sage is inactive, so it can't act.", "code": "agent_inactive"})

    with pytest.raises(AgentSwitchedOff, match="Sage is inactive"):
        run(FakeLlm([]), InactiveApi())


def test_other_config_failures_stay_engine_errors():
    class DownApi(FakeApi):
        async def read(self, path, params=None):
            return ApiResult(500, {"message": "Server error"})

    with pytest.raises(agent_engine.EngineError):
        run(FakeLlm([]), DownApi())


def test_the_result_names_the_agent_that_replied():
    config = {**CONFIG, "agent": {**CONFIG["agent"], "id": 1}}
    result = run(FakeLlm([response("end_turn", text("Hello"))]), FakeApi(config=config))

    assert result.agent == {"id": 1, "name": "Sage"}


def test_the_test_chat_still_runs_with_whatsapp_switched_off():
    llm = FakeLlm([response("end_turn", text("Hello"))])

    result = run(llm, FakeApi(config={**CONFIG, "modules": {"crm": True, "whatsapp": False, "knowledge_base": True}}))

    assert result.reply == "Hello"


def test_no_contact_lookup_without_the_lookup_tool():
    crm_off = {**CONFIG, "effective_tools": ["search_knowledge_base"], "modules": {"crm": False, "whatsapp": True, "knowledge_base": True}}
    api = FakeApi(config=crm_off)
    llm = FakeLlm([response("end_turn", text("Hello"))])

    result = run(llm, api, contact_phone="+971501234567")

    assert not [c for c in api.calls if c[1] == "/contacts/lookup"]
    assert result.steps == []
    assert "Scenario: unknown contact (you have no access to contact records)" in llm.requests[0]["system"][1]["text"]


def test_a_hand_over_with_the_crm_off_skips_the_flag_and_reports_it_failed():
    crm_off = {**CONFIG, "effective_tools": ["search_knowledge_base"], "modules": {"crm": False, "whatsapp": True, "knowledge_base": True}}
    api = FakeApi(config=crm_off)
    llm = FakeLlm([response("end_turn"), response("end_turn")])

    result = run(llm, api, contact_phone="+971501234567")

    assert not [c for c in api.calls if c[0] == "write"]
    assert result.reply == agent_engine.SAFE_REPLY
    assert result.handover_failed is True


def test_dry_run_result_reaches_the_model_as_a_real_result():
    api = FakeApi()
    llm = FakeLlm([response("tool_use", tool_use("create_item", {"pipeline": "leads", "name": "Ann"}, "a")),
                   response("end_turn", text("ok"))])

    run(llm, api)

    content = json.loads(llm.requests[1]["messages"][-1]["content"][0]["content"])
    assert content == {"data": {"name": "Ann", "id": "item_1"}}


def test_the_whole_history_is_kept_and_starts_with_a_user_message():
    history = [{"role": "assistant", "content": "Welcome!"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(600)
    ]
    trimmed = trim_history(history)
    assert len(trimmed) == 599
    assert trimmed[0] == {"role": "user", "content": "m0"}
    assert trimmed[-1] == {"role": "user", "content": "m598\n\n[Sent to the contact after this message: m599]"}


def test_our_messages_after_the_contacts_last_one_become_a_note_on_it():
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "[Automatic message sent to the contact: Please complete the form]"},
        {"role": "assistant", "content": "A second note"},
    ]
    assert trim_history(history) == [{
        "role": "user",
        "content": "hi\n\n[Sent to the contact after this message: [Automatic message sent to the contact: Please complete the form]]"
                   "\n[Sent to the contact after this message: A second note]",
    }]


def test_refusal_hands_over():
    llm = FakeLlm([response("refusal")])
    result = run(llm, FakeApi())
    assert result.reply == agent_engine.HANDOVER_REPLY


def test_test_mode_simulates_follow_up_writes_on_a_dry_run_item():
    api = FakeApi()
    llm = FakeLlm([
        response("tool_use", tool_use("create_item", {"pipeline": "leads", "name": "Ann"}, "a")),
        response("tool_use", tool_use("flag_attention_needed", {"item_id": "item_1", "reason": "No KB answer"}, "b")),
        response("end_turn", text("ok")),
    ])

    result = run(llm, api)

    created = json.loads(llm.requests[1]["messages"][-1]["content"][0]["content"])
    assert created["data"]["id"] == "item_1"
    assert [c[2] for c in api.calls if c[0] == "write"] == ["/pipelines/leads/items"]
    assert result.steps[-1] == {"type": "write", "tool": "flag_attention_needed", "label": "flag for attention",
                                "simulated": True, "used_node": "tools", "detail": "No KB answer"}



class Clock:
    """Fake monotonic clock; each call can advance it."""

    def __init__(self, start=1000.0, step=0.0):
        self.now = start
        self.step = step

    def __call__(self):
        value = self.now
        self.now += self.step
        return value


def test_deadline_returns_the_safe_reply_and_timed_out():
    api = FakeApi()
    llm = FakeLlm([])
    clock = Clock(step=50.0)

    result = asyncio.run(run_agent(AgentRunInput(tenant_domain="tutoring-club", tenant_id=1, agent_key="sales-agent",
                                     messages=[{"role": "user", "content": "Hi"}], test_mode=True),
                       api=api, llm=llm, kb_search=kb_returning([]), clock=clock))

    assert result.reply == agent_engine.SAFE_REPLY
    assert result.timed_out is True
    assert result.steps[-1] == {"type": "read", "tool": "deadline", "label": "Timed out, handed to the team",
                                "simulated": False, "used_node": "tools"}
    assert llm.requests == []


def test_model_error_returns_the_safe_reply():
    class BrokenLlm:
        def __init__(self):
            self.messages = self

        async def create(self, **kwargs):
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://bedrock.test"))

    result = run(BrokenLlm(), FakeApi())

    assert result.reply == agent_engine.SAFE_REPLY
    assert result.timed_out is False
    assert result.steps[-1]["tool"] == "model_error"


def test_hand_over_flags_the_known_item():
    api = FakeApi(lookup={"found": True, "students": [], "parents": [],
                          "items": [{"id": 41, "stage": {"open": True}, "in_scope": True}]})

    class SlowLlm:
        def __init__(self):
            self.messages = self

        async def create(self, **kwargs):
            raise anthropic.APITimeoutError(request=httpx.Request("POST", "https://bedrock.test"))

    result = run(SlowLlm(), api, contact_phone="+971501234567")

    flags = [c for c in api.calls if c[0] == "write" and c[2] == "/items/41/attention"]
    assert len(flags) == 1 and flags[0][5] is True
    assert result.timed_out is True
    assert [s["tool"] for s in result.steps] == ["look_up_contact", "flag_attention_needed", "deadline"]


def test_each_model_call_gets_a_timeout_inside_the_deadline():
    llm = FakeLlm([response("end_turn", text("Hi"))])

    asyncio.run(run_agent(AgentRunInput(tenant_domain="tutoring-club", tenant_id=1, agent_key="sales-agent",
                            messages=[{"role": "user", "content": "Hi"}]),
              api=FakeApi(), llm=llm, kb_search=kb_returning([]), clock=Clock()))

    assert 0 < llm.requests[0]["timeout"] <= 40.0


def test_laravel_calls_send_the_internal_key_and_contact_headers_and_fit_the_deadline(monkeypatch):
    from app import mpa_client

    sent = []

    class Http:
        async def request(self, method, url, **kwargs):
            sent.append(kwargs)
            return httpx.Response(200, json={"data": {}})

    monkeypatch.setattr(mpa_client.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(mpa_client.settings, "laravel_internal_api_key", "internal-test-key")
    api = mpa_client.AgentApi("tutoring-club", "sales-agent", http=Http(), contact_phone="+971501234567", deadline=103.0)

    asyncio.run(api.read("/branches"))
    asyncio.run(api.write("POST", "/items/5/comments", {"body": "x"}, idempotency_key="b:1", dry_run=True))

    assert [kw["headers"]["X-Agent-Contact-Phone"] for kw in sent] == ["+971501234567", "+971501234567"]
    assert [(kw["headers"]["x-internal-api-key"], kw["headers"]["X-Service-Agent-Key"]) for kw in sent] == [("internal-test-key", "sales-agent")] * 2
    assert all("Authorization" not in kw["headers"] for kw in sent)
    assert [kw["timeout"] for kw in sent] == [3.0, 3.0]
    assert sent[1]["headers"]["X-Dry-Run"] == "1"

    api.deadline = 99.0
    with pytest.raises(mpa_client.DeadlineExceeded):
        asyncio.run(api.read("/branches"))


def test_tools_never_take_a_phone_from_the_model():
    for spec in agent_engine.TOOL_SPECS:
        if spec.name in ("look_up_contact", "create_item", "update_item"):
            assert "phone_number" not in spec.properties


def _item(pipeline: str, open_: bool) -> dict:
    return {"id": 9, "name": "Lead", "pipeline": {"slug": pipeline.lower(), "name": pipeline}, "stage": {"name": "S", "open": open_}}


@pytest.mark.parametrize("lookup, expected", [
    (None, "new contact"),
    ({"found": False, "students": [], "parents": [], "items": []}, "new contact"),
    ({"error": "boom"}, "lookup failed"),
    ({"found": True, "parents": [{"id": 1, "name": "Mona", "students": [{"id": 2, "name": "Ahmed"}, {"id": 3, "name": "Sara"}]}],
      "students": [], "items": [_item("Support", True), _item("Leads", False)]},
     "Parent of Ahmed and Sara · 1 open item in Support"),
    ({"found": True, "parents": [], "students": [{"id": 2, "name": "Ahmed", "status": "active"}], "items": []},
     "Student Ahmed (active) · no open items"),
    ({"found": True, "parents": [], "students": [], "items": [_item("Enquiries", False)]},
     "Lead with 1 closed item in Enquiries"),
    ({"found": True, "parents": [{"id": 1, "name": "Mona", "students": [{"name": n} for n in ["A", "B", "C", "D"]]}],
      "students": [], "items": [_item(p, True) for p in ["Leads", "Support", "Renewals"]]},
     "Parent of A, B +2 more · 3 open items in Leads, Support +1 more"),
])
def test_lookup_summary_is_one_short_names_only_line(lookup, expected):
    summary = summarize_lookup(lookup)
    assert summary == expected
    assert "\n" not in summary and "+971" not in summary and "@" not in summary



class FailingLookupApi(FakeApi):
    def __init__(self, failure):
        super().__init__()
        self.failure = failure

    async def read(self, path, params=None):
        if path != "/contacts/lookup":
            return await super().read(path, params)
        if isinstance(self.failure, Exception):
            raise self.failure
        return self.failure


@pytest.mark.parametrize("failure", [ApiResult(500, {"message": "Server Error"}), MpaClientError("timed out")])
def test_failed_lookup_is_reported_but_treated_as_a_new_contact(failure):
    llm = FakeLlm([response("end_turn", text("Hello"))])

    result = run(llm, FailingLookupApi(failure), contact_phone="+971501234567")

    assert result.steps[0]["tool"] == "look_up_contact" and result.steps[0]["detail"] == "lookup failed"
    assert "Scenario: new contact" in llm.requests[0]["system"][1]["text"]


def test_flag_without_an_item_is_contact_level():
    api = FakeApi()
    llm = FakeLlm([
        response("tool_use", tool_use("flag_attention_needed", {"reason": "Unclear which item"}, "a")),
        response("end_turn", text("A team member will help.")),
    ])

    run(llm, api, contact_phone="+971501234567")

    writes = [c for c in api.calls if c[0] == "write"]
    assert writes[0][1:4] == ("POST", "/attention", {"reason": "Unclear which item"})
    assert "item_id" not in TOOLS_BY_NAME["flag_attention_needed"].definition()["input_schema"]["required"]


def _timing_out_llm():
    class SlowLlm:
        def __init__(self):
            self.messages = self

        async def create(self, **kwargs):
            raise anthropic.APITimeoutError(request=httpx.Request("POST", "https://bedrock.test"))

    return SlowLlm()


@pytest.mark.parametrize("items", [
    [],
    [{"id": 41, "stage": {"open": True}, "in_scope": True}, {"id": 42, "stage": {"open": True}, "in_scope": True}],
])
def test_hand_over_without_one_clear_item_flags_the_contact(items):
    api = FakeApi(lookup={"found": bool(items), "students": [], "parents": [], "items": items})

    run(_timing_out_llm(), api, contact_phone="+971501234567")

    flags = [c for c in api.calls if c[0] == "write" and "attention" in c[2]]
    assert [f[2] for f in flags] == ["/attention"]


def test_hand_over_without_a_phone_flags_nothing():
    api = FakeApi()

    result = run(_timing_out_llm(), api)

    assert not [c for c in api.calls if c[0] == "write"]
    assert result.timed_out is True


def test_a_live_run_writes_only_its_tools_and_sends_no_conversation_headers():
    api = FakeApi(writes=[ApiResult(201, {"data": {"id": 77}})])
    llm = FakeLlm([
        response("tool_use", tool_use("create_item", {"pipeline": "leads", "name": "Ann"}, "b")),
        response("end_turn", text("Done!")),
    ])

    result = run(llm, api, contact_phone="+971501234567", test_mode=False, message_ref="msg-3")

    assert result.reply == "Done!"
    assert [c[2] for c in api.calls if c[0] == "write"] == ["/pipelines/leads/items"]
    assert not hasattr(api, "conversation_ref") and not hasattr(api, "session_id")


def test_model_gets_the_tenants_reason_codes():
    config = {**CONFIG, "attention_reasons": [
        {"code": "complaint", "name": "Complaint", "description": "Unhappy contact."},
        {"code": "other", "name": "Other", "description": "Anything else."},
    ]}
    flag = next(d for d in tool_definitions(available_tools(config), config) if d["name"] == "flag_attention_needed")

    assert flag["input_schema"]["properties"]["reason_code"] == {"type": "string", "enum": ["complaint", "other"]}
    assert "complaint: Unhappy contact." in flag["description"]
    assert flag["input_schema"]["required"] == ["reason_code", "reason"]


def test_engine_hand_over_uses_agent_failed():
    api = FakeApi(lookup={"found": True, "students": [], "parents": [], "items": [{"id": 41, "stage": {"open": True}, "in_scope": True}]})

    run(_timing_out_llm(), api, contact_phone="+971501234567", test_mode=False, message_ref="msg-9")

    flag = next(c for c in api.calls if c[0] == "write" and c[2] == "/items/41/attention")
    assert flag[3]["reason_code"] == "agent_failed"


@pytest.mark.parametrize("tool", ["create_student", "create_parent", "book_assessment"])
def test_booking_and_profile_tools_require_an_item(tool):
    assert "item_id" in TOOLS_BY_NAME[tool].required


def test_item_first_action_passes_the_item():
    config = {**CONFIG, "effective_tools": [*CONFIG["effective_tools"], "create_or_update_profile"]}
    api = FakeApi(config=config, writes=[ApiResult(201, {"data": {"id": 5}}), ApiResult(201, {"data": {}})], lookup=KNOWN)
    args = {"item_id": "item_2", "first_name": "Sam", "last_name": "Lee", "status": "prospective", "branch_id": 2}
    llm = FakeLlm([response("tool_use", tool_use("create_student", args, "a")), response("end_turn", text("Done"))])

    run(llm, api, contact_phone="+971501234567", test_mode=False, message_ref="m")

    create = next(c for c in api.calls if c[0] == "write" and c[2] == "/students")
    assert create[3]["item_id"] == 41



def _flags(api):
    return [c for c in api.calls if c[0] == "write" and "attention" in c[2]]


def test_empty_answer_asks_once_more_for_the_reply():
    llm = FakeLlm([response("end_turn"), response("end_turn", text("Here you go!"))])

    result = run(llm, FakeApi())

    assert result.reply == "Here you go!"
    last_turn = llm.requests[1]["messages"][-1]
    assert last_turn["role"] == "user" and last_turn["content"][-1]["text"] == agent_engine._REPLY_NUDGE


def test_cut_off_answer_is_never_sent():
    llm = FakeLlm([response("max_tokens", text("Our fees are")), response("end_turn", text("Our fees are monthly."))])

    assert run(llm, FakeApi()).reply == "Our fees are monthly."


def test_empty_answer_twice_hands_over_as_agent_failed():
    api = FakeApi()

    result = run(FakeLlm([response("end_turn"), response("end_turn")]), api, contact_phone=PHONE)

    assert result.reply == agent_engine.SAFE_REPLY
    assert [(f[2], f[3]["reason_code"]) for f in _flags(api)] == [("/attention", "agent_failed")]
    assert result.steps[-1]["tool"] == "no_reply"


def test_running_out_of_rounds_hands_over_as_agent_failed(monkeypatch):
    monkeypatch.setattr(agent_engine.settings, "agent_max_tool_rounds", 2)
    api = FakeApi(lookup=KNOWN)
    llm = FakeLlm([response("tool_use", tool_use("get_item_info", {"item_id": "item_1"}, f"r{i}")) for i in range(2)])

    result = run(llm, api, contact_phone=PHONE)

    assert result.reply == agent_engine.SAFE_REPLY
    assert [f[2] for f in _flags(api)] == ["/items/5/attention"]
    assert result.steps[-1]["tool"] == "max_rounds"


def test_refusal_flags_staff():
    api = FakeApi()

    result = run(FakeLlm([response("refusal")]), api, contact_phone=PHONE)

    assert result.reply == agent_engine.SAFE_REPLY
    assert [f[3]["reason_code"] for f in _flags(api)] == ["agent_failed"]


class RefusingApi(FakeApi):
    """Refuses reads of other families' items and, optionally, every attention flag."""

    def __init__(self, refuse_flags=(), **kwargs):
        super().__init__(**kwargs)
        self.refuse_flags = refuse_flags

    async def read(self, path, params=None):
        if path == "/items/99":
            self.calls.append(("read", path, params))
            return ApiResult(404, {"message": "Not found."})
        return await super().read(path, params)

    async def write(self, method, path, body, idempotency_key, dry_run):
        if path in self.refuse_flags:
            self.calls.append(("write", method, path, body, idempotency_key, dry_run))
            return ApiResult(500, {"message": "Server Error"})
        return await super().write(method, path, body, idempotency_key, dry_run)


def test_a_refused_item_is_never_the_hand_over_target():
    api = RefusingApi()
    llm = FakeLlm([response("tool_use", tool_use("get_item_info", {"item_id": 99}, "a"))])
    llm.responses.append(anthropic.APITimeoutError(request=httpx.Request("POST", "https://bedrock.test")))

    async def create(**kwargs):
        outcome = llm.responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    llm.create = create
    run(llm, api, contact_phone=PHONE)

    assert [f[2] for f in _flags(api)] == ["/attention"]


def test_a_refused_item_flag_falls_back_to_the_contact():
    api = RefusingApi(refuse_flags=("/items/41/attention",),
                      lookup={"found": True, "students": [], "parents": [], "items": [{"id": 41, "stage": {"open": True}}]})

    result = run(_timing_out_llm(), api, contact_phone=PHONE)

    assert [f[2] for f in _flags(api)] == ["/items/41/attention", "/attention"]
    assert result.handover_failed is False


def test_hand_over_reports_when_no_flag_could_be_made():
    api = RefusingApi(refuse_flags=("/attention",))

    result = run(_timing_out_llm(), api, contact_phone=PHONE)

    assert result.reply == agent_engine.SAFE_REPLY
    assert result.handover_failed is True


def _live_keys(llm_script):
    api = FakeApi(lookup=KNOWN)
    run(FakeLlm(llm_script), api, contact_phone=PHONE, test_mode=False, message_ref="wamid.7")
    return [c[4] for c in api.calls if c[0] == "write"]


def test_a_retried_run_reuses_the_same_idempotency_keys():
    def script(comment):
        return [
            response("tool_use", tool_use("create_item", {"pipeline": "leads", "name": "Ann"}, "a"),
                     tool_use("add_comment", {"item_id": "item_1", "body": comment}, "b"),
                     tool_use("add_comment", {"item_id": "item_1", "body": "second note"}, "c")),
            response("end_turn", text("Done")),
        ]

    first, retry = _live_keys(script("Asked about maths")), _live_keys(script("Wants maths classes"))

    assert first == retry
    assert first == ["wamid.7:create_item:leads:1", "wamid.7:add_comment:5:1", "wamid.7:add_comment:5:2"]


NOW_UTC = datetime(2026, 11, 23, 21, 30, tzinfo=timezone.utc)
ZONES = {**CONFIG, "timezone": "Asia/Dubai", "branch_timezones": {"2": "Europe/London"}}


def test_local_time_uses_the_numbers_branch_then_the_academy_zone():
    assert agent_engine.local_now(ZONES, 2, NOW_UTC)[1] == "Europe/London"
    local, zone = agent_engine.local_now(ZONES, 9, NOW_UTC)
    assert (zone, local.strftime("%A %Y-%m-%d %H:%M")) == ("Asia/Dubai", "Tuesday 2026-11-24 01:30")
    assert agent_engine.local_now(CONFIG, None, NOW_UTC)[1] == "UTC"
    assert agent_engine.local_now({**CONFIG, "timezone": "(GMT+04:00) Abu Dhabi"}, None, NOW_UTC)[1] == "UTC"


def test_prompt_gives_the_local_date_time_and_weekday():
    run_input = AgentRunInput(tenant_domain="t", tenant_id=1, agent_key="k", messages=[], branch_id=9)

    dynamic = agent_engine.build_system(ZONES, None, run_input, now=NOW_UTC)[1]["text"]

    assert '"local_time": "Tuesday 2026-11-24 01:30"' in dynamic and '"timezone": "Asia/Dubai"' in dynamic


def test_waiting_runs_overlap_instead_of_queueing():
    class SlowLlm:
        def __init__(self):
            self.messages = self

        async def create(self, **kwargs):
            await asyncio.sleep(0.3)
            return response("end_turn", text("Hi"))

    def one_run():
        return run_agent(AgentRunInput(tenant_domain="tutoring-club", tenant_id=1, agent_key="sales-agent",
                                       messages=[{"role": "user", "content": "Hi"}], test_mode=True),
                         api=FakeApi(), llm=SlowLlm(), kb_search=kb_returning([]))

    async def both():
        started = time.monotonic()
        results = await asyncio.gather(one_run(), one_run())
        return results, time.monotonic() - started

    results, elapsed = asyncio.run(both())

    assert [r.reply for r in results] == ["Hi", "Hi"]
    assert elapsed < 0.5


def test_agent_api_shares_one_http_client_and_shutdown_closes_it():
    from app import mpa_client

    async def scenario():
        first = mpa_client.AgentApi("tutoring-club", "sales-agent")
        second = mpa_client.AgentApi("tutoring-club", "other-agent")
        shared = first._http
        same = shared is second._http
        await mpa_client.close_shared_http()
        return same, shared.is_closed, mpa_client.AgentApi("tutoring-club", "sales-agent")._http is not shared

    same, closed, fresh = asyncio.run(scenario())

    assert same and closed and fresh


WELCOME_CONFIG = {**CONFIG, "agent": {**CONFIG["agent"], "id": 4}, "effective_tools": [*CONFIG["effective_tools"], "send_welcome_template"]}


def offered_tools(llm):
    return [tool["name"] for tool in llm.requests[0]["tools"]]


def test_the_welcome_tool_is_offered_only_when_the_number_can_still_send_it():
    for available, offered in [(False, False), (True, True)]:
        llm = FakeLlm([response("end_turn", text("Hi"))])
        run(llm, FakeApi(config=WELCOME_CONFIG), test_mode=False, welcome_available=available, conversation_id="conv-1")
        assert ("send_welcome_template" in offered_tools(llm)) is offered

    llm = FakeLlm([response("end_turn", text("Hi"))])
    run(llm, FakeApi(config=CONFIG), test_mode=False, welcome_available=True, conversation_id="conv-1")
    assert "send_welcome_template" not in offered_tools(llm)


@pytest.mark.parametrize("sent", [True, False])
def test_the_welcome_is_sent_by_whatsapp_api_and_logged_in_laravel(monkeypatch, sent):
    calls = []

    async def fake_send_welcome(tenant_domain, conversation_id, agent_id, agent_name):
        calls.append((tenant_domain, conversation_id, agent_id, agent_name))
        return (True, "Welcome to Tutoring Club!", None) if sent else (False, None, "This number has no welcome template")

    monkeypatch.setattr(agent_engine.whatsapp_callback, "send_welcome", fake_send_welcome)
    api = FakeApi(config=WELCOME_CONFIG, writes=[ApiResult(201 if sent else 422, {})])
    llm = FakeLlm([response("tool_use", tool_use("send_welcome_template", {}, "w1")), response("end_turn", text("How can I help?"))])

    run(llm, api, test_mode=False, welcome_available=True, conversation_id="conv-1", message_ref="msg-1")

    assert calls == [("tutoring-club", "conv-1", 4, "Sage")]
    log = [c for c in api.calls if c[0] == "write"]
    assert log == [("write", "POST", "/welcome",
                    {"sent": sent, "detail": None if sent else "This number has no welcome template"},
                    "msg-1:send_welcome_template", False)]
    tool_result = llm.requests[1]["messages"][-1]["content"][0]
    assert ("Welcome to Tutoring Club!" in tool_result["content"]) is sent
    assert tool_result.get("is_error", False) is (not sent)


def test_the_test_chat_only_simulates_the_welcome(monkeypatch):
    async def must_not_send(*_):
        raise AssertionError("the test chat must not send")

    monkeypatch.setattr(agent_engine.whatsapp_callback, "send_welcome", must_not_send)
    api = FakeApi(config=WELCOME_CONFIG)
    llm = FakeLlm([response("tool_use", tool_use("send_welcome_template", {}, "w1")), response("end_turn", text("Hi"))])

    result = run(llm, api)

    assert [c for c in api.calls if c[0] == "write"] == []
    assert result.steps[-1]["simulated"] is True


def test_each_round_marks_the_end_of_the_chat_for_the_model_cache():
    llm = FakeLlm([response("tool_use", tool_use("get_item_info", {"item_id": 5}, "t1")), response("end_turn", text("Done"))])

    run(llm, FakeApi())

    first, second = (request["messages"] for request in llm.requests)
    assert first[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert second[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    # Only the latest block is marked; earlier turns go back unmarked, so the markers never pile up.
    assert all("cache_control" not in block for message in second[:-1] for block in message["content"] if isinstance(block, dict))


def test_usage_is_logged_per_model_call(capsys):
    usage = SimpleNamespace(cache_read_input_tokens=9800, cache_creation_input_tokens=300, input_tokens=120, output_tokens=40)
    llm = FakeLlm([SimpleNamespace(stop_reason="end_turn", content=[text("Hi")], usage=usage)])

    run(llm, FakeApi())

    assert "round 1 · cache read 9800 · cache write 300 · input 120 · output 40" in capsys.readouterr().out


def test_the_load_test_model_creates_the_lead_then_replies(monkeypatch):
    from app import fake_model

    monkeypatch.setattr(agent_engine.settings, "agent_fake_model", True)
    monkeypatch.setattr(fake_model.settings, "agent_fake_model_delay_seconds", 0)
    api = FakeApi(writes=[ApiResult(201, {"data": {"id": 9}})])

    result = asyncio.run(run_agent(AgentRunInput(
        tenant_domain="tutoring-club", tenant_id=1, agent_key="sales-agent", contact_name="Avery",
        messages=[{"role": "user", "content": "hi"}], contact_phone="+971501234567",
    ), api=api, kb_search=kb_returning([])))

    write = next(c for c in api.calls if c[0] == "write")
    assert (write[2], write[3]["name"]) == ("/pipelines/enquiries/items", "Avery")
    assert "load test reply" in result.reply


def test_the_intro_example_carries_the_agents_real_name():
    config = {"agent": {"name": "Sage", "core_prompt": 'Say "Hi, I\'m <your name> from Tutoring Club".', "core_guardrails": "x"}}
    run = AgentRunInput(tenant_domain="t", tenant_id=1, agent_key="k", messages=[])
    stable = agent_engine.build_system(config, None, run)[0]["text"]
    assert "Hi, I'm Sage from Tutoring Club" in stable and "<your name>" not in stable


def test_a_reply_written_next_to_a_tool_call_is_kept():
    llm = FakeLlm([
        response("tool_use", text("Hi Sarah, I'm Sage."), tool_use("get_item_info", {"item_id": 5}, "r1")),
        response("end_turn", text("Anything else?")),
    ])

    assert run(llm, FakeApi()).reply == "Hi Sarah, I'm Sage.\n\nAnything else?"


def test_an_empty_last_turn_sends_the_earlier_reply_without_asking_again():
    llm = FakeLlm([
        response("tool_use", text("Hi Sarah, I'm Sage."), tool_use("get_item_info", {"item_id": 5}, "r1")),
        response("end_turn"),
    ])

    assert run(llm, FakeApi()).reply == "Hi Sarah, I'm Sage."
    assert len(llm.requests) == 2


def test_the_model_sees_labels_never_record_ids():
    lookup = {
        "found": True,
        "students": [{"id": 3, "name": "Sam Lee", "branches": [{"id": 2, "name": "Marina"}]}],
        "parents": [{"id": 8, "name": "Ann Lee", "students": [{"id": 3, "name": "Sam Lee"}]}],
        "items": [{"id": 5, "name": "Sam", "profile_id": 3, "stage": {"open": True}}],
    }
    llm = FakeLlm([response("end_turn", text("Hi"))])

    run(llm, FakeApi(lookup=lookup), contact_phone=PHONE)

    context = json.loads(llm.requests[0]["system"][1]["text"].split("```json\n")[1].split("\n```")[0])
    assert context["contact"]["lookup"] == {
        "found": True,
        "students": [{"id": "student_1", "name": "Sam Lee", "branches": [{"id": 2, "name": "Marina"}]}],
        "parents": [{"id": "parent_1", "name": "Ann Lee", "students": [{"id": "student_1", "name": "Sam Lee"}]}],
        "items": [{"id": "item_1", "name": "Sam", "profile_id": "student_1", "stage": {"open": True}}],
    }


def test_a_label_becomes_the_real_id_and_an_unknown_one_never_reaches_the_crm():
    config = {**CONFIG, "effective_tools": [*CONFIG["effective_tools"], "book_assessment"]}
    api = FakeApi(config=config, lookup=KNOWN, writes=[ApiResult(201, {"data": {"id": 77}})])
    booking = {"item_id": "item_1", "student_id": "student_1", "branch_id": 2, "start_time": "2027-01-04 16:00:00"}
    llm = FakeLlm([
        response("tool_use", tool_use("book_assessment", {**booking, "student_id": 512}, "a"),
                 tool_use("book_assessment", {**booking, "student_id": "student_9"}, "b"),
                 tool_use("book_assessment", booking, "c")),
        response("end_turn", text("Booked")),
    ])

    run(llm, api, contact_phone=PHONE, test_mode=False, message_ref="m")

    writes = [c for c in api.calls if c[0] == "write"]
    assert [(w[2], w[3]["item_id"], w[3]["student_id"]) for w in writes] == [("/assessment-events", 5, 3)]
    results = llm.requests[1]["messages"][-1]["content"]
    assert [r["is_error"] for r in results] == [True, True, False]
    assert "Unknown student" in results[0]["content"]


def test_results_keep_shared_ids_and_drop_internal_ones():
    labels = agent_engine.RecordLabels()
    student = {"data": {
        "id": 3, "name": "Sam", "branches": [{"id": 2, "name": "Marina"}],
        "upcoming_lessons": [{"id": 900, "title": "Maths"}], "lesson_teachers": [{"id": 14, "name": "Mr K"}],
    }}

    assert labels.mask(student, "student") == {"data": {
        "id": "student_1", "name": "Sam", "branches": [{"id": 2, "name": "Marina"}],
        "upcoming_lessons": [{"title": "Maths"}], "lesson_teachers": [{"name": "Mr K"}],
    }}
    assert labels.mask({"data": {"id": 31, "item_id": 5, "assigned_to_id": 4, "type_id": 6}}) == {
        "data": {"item_id": "item_1", "type_id": 6},
    }


def test_an_item_named_in_a_crm_error_reaches_the_model_as_its_label():
    message = "This contact already has an open item in Leads (#5). Open items aren't allowed to repeat in this pipeline."
    api = FakeApi(lookup=KNOWN, writes=[ApiResult(422, {"message": message})])
    llm = FakeLlm([response("tool_use", tool_use("create_item", {"pipeline": "leads", "name": "Ann"}, "a")),
                   response("end_turn", text("ok"))])

    run(llm, api, contact_phone=PHONE, test_mode=False)

    error = json.loads(llm.requests[1]["messages"][-1]["content"][0]["content"])["error"]
    assert "(item_1)" in error and "#5" not in error


def test_test_mode_can_book_for_a_student_the_dry_run_created():
    config = {**CONFIG, "effective_tools": [*CONFIG["effective_tools"], "create_or_update_profile", "book_assessment"]}
    student = ApiResult(200, {"dry_run": True, "would": {"action": "create_student", "result": {"first_name": "Sam"}}})
    api = FakeApi(config=config, lookup=KNOWN, writes=[student])
    llm = FakeLlm([
        response("tool_use", tool_use("create_student", {"item_id": "item_1", "first_name": "Sam", "last_name": "Lee",
                                                         "status": "prospective", "branch_id": 2}, "a")),
        response("tool_use", tool_use("book_assessment", {"item_id": "item_1", "student_id": "student_2", "branch_id": 2,
                                                          "start_time": "2027-01-04 16:00:00"}, "b")),
        response("end_turn", text("Booked")),
    ])

    result = run(llm, api, contact_phone=PHONE)

    created = json.loads(llm.requests[1]["messages"][-1]["content"][0]["content"])
    assert created == {"data": {"first_name": "Sam", "id": "student_2"}}
    assert [c[2] for c in api.calls if c[0] == "write"] == ["/students"]
    assert result.steps[-1]["tool"] == "book_assessment" and result.steps[-1]["simulated"] is True


def test_update_assessment_uses_the_label_from_the_lookup():
    config = {**CONFIG, "effective_tools": [*CONFIG["effective_tools"], "update_assessment"],
              "subjects": [{"id": 4, "name": "Maths"}]}
    lookup = {**KNOWN, "upcoming_assessments": [
        {"id": 77, "student_id": 3, "student_name": "Sam Lee", "start": "2027-01-04 16:00", "branch": {"id": 2, "name": "Marina"}},
    ]}
    api = FakeApi(config=config, lookup=lookup, writes=[ApiResult(200, {"data": {"id": 77, "start": "2027-01-05 17:00"}})])
    move = {"item_id": "item_1", "assessment_id": "assessment_1", "start_time": "2027-01-05 17:00:00", "subject_ids": [4]}
    llm = FakeLlm([
        response("tool_use", tool_use("update_assessment", {**move, "assessment_id": "assessment_2"}, "a"),
                 tool_use("update_assessment", move, "b")),
        response("end_turn", text("Moved")),
    ])

    result = run(llm, api, contact_phone=PHONE, test_mode=False, message_ref="m")

    context = llm.requests[0]["system"][1]["text"]
    assert '"id": "assessment_1"' in context and '"student_id": "student_1"' in context and '"id": 77' not in context
    assert '"subjects": [{"id": 4, "name": "Maths"}]' in context
    writes = [c for c in api.calls if c[0] == "write"]
    assert [(w[1], w[2], w[3]) for w in writes] == [
        ("PATCH", "/assessment-events/77", {"item_id": 5, "start_time": "2027-01-05 17:00:00", "subject_id": [4]}),
    ]
    results = llm.requests[1]["messages"][-1]["content"]
    assert [r["is_error"] for r in results] == [True, False]
    assert json.loads(results[1]["content"])["data"]["id"] == "assessment_1"
    assert result.steps[-1]["detail"] == "Assessment #77 → 2027-01-05 17:00:00, subjects"


def test_one_tenants_reason_codes_never_reach_another_tenants_tools():
    spec = [TOOLS_BY_NAME["flag_attention_needed"]]

    tool_definitions(spec, {"attention_reasons": [{"code": "tenant_a_reason", "name": "A"}]})
    other = tool_definitions(spec, {"attention_reasons": []})

    assert "enum" not in other[0]["input_schema"]["properties"]["reason_code"]
    assert TOOLS_BY_NAME["flag_attention_needed"].properties["reason_code"] == {"type": "string"}
