import json
from datetime import datetime, timezone
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from app import agent_engine
from app.agent_engine import TOOLS_BY_NAME, AgentRunInput, available_tools, run_agent, summarize_lookup, tool_definitions, trim_history
from app.ingestion import knowledge_base_filter, search_knowledge_base
from app.mpa_client import ApiResult, MpaClientError

CONFIG = {
    "agent": {"name": "Sage", "core_prompt": "You are Sage.", "core_guardrails": "Be kind."},
    "effective_tools": [
        "look_up_contact", "flag_attention_needed", "get_item_info", "search_knowledge_base",
        "create_or_update_item", "move_stage_or_pipeline", "set_item_type", "add_comment",
    ],
    "knowledge_base_doc_ids": ["doc-1", "doc-2"],
    "fallback_pipeline": {"slug": "enquiries", "name": "Enquiries"},
    "routing": {"pipelines": [{"slug": "leads", "name": "Leads", "description": "New enquiries", "stages": [], "types": []}]},
}


class FakeApi:
    tenant_domain = "tutoring-club"
    agent_key = "sales-agent"

    def __init__(self, config=CONFIG, writes=None, lookup=None):
        self.config = config
        self.writes_responses = list(writes or [])
        self.lookup = lookup or {"found": False, "students": [], "parents": [], "items": []}
        self.calls = []

    def read(self, path, scope, params=None):
        self.calls.append(("read", path, scope, params))
        if path == "/agent/config":
            return ApiResult(200, {"data": self.config})
        if path == "/contacts/lookup":
            return ApiResult(200, {"data": self.lookup})
        return ApiResult(200, {"data": {"id": 7}})

    def write(self, method, path, scope, body, idempotency_key, dry_run):
        self.calls.append(("write", method, path, scope, body, idempotency_key, dry_run))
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

    def create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs, default=lambda o: o.__dict__)))
        return self.responses.pop(0)


def response(stop_reason, *blocks):
    return SimpleNamespace(stop_reason=stop_reason, content=list(blocks))


@pytest.fixture(autouse=True)
def fresh_config_cache():
    agent_engine.clear_config_cache()
    yield
    agent_engine.clear_config_cache()


def run(llm, api, **overrides):
    params = dict(
        tenant_domain="tutoring-club", tenant_id=1, agent_key="sales-agent",
        messages=[{"role": "user", "content": "Hi, do you have maths classes for my 8 year old?"}], test_mode=True,
    )
    params.update(overrides)
    return run_agent(AgentRunInput(**params), api=api, llm=llm, kb_search=lambda *a: ["Maths for ages 6-12."])


def test_test_mode_writes_are_dry_runs_with_one_idempotency_key_each():
    api = FakeApi()
    llm = FakeLlm([
        response("tool_use", tool_use("create_item", {"pipeline": "leads", "name": "Ann", "stage": "new"}, "t1"),
                 tool_use("add_comment", {"item_id": 5, "body": "Asked about maths"}, "t2")),
        response("tool_use", tool_use("get_item_info", {"item_id": 5}, "t3")),
        response("end_turn", text("Done.")),
    ])

    run(llm, api)

    writes = [c for c in api.calls if c[0] == "write"]
    assert [w[6] for w in writes] == [True, True]
    keys = [w[5] for w in writes]
    batch = keys[0].split(":")[0]
    assert keys == [f"{batch}:1", f"{batch}:2"]
    assert all(c[0] != "write" for c in api.calls if c[1] == "/items/5")


def test_live_mode_writes_are_not_dry_runs():
    api = FakeApi(writes=[ApiResult(201, {"data": {"id": 9}})])
    llm = FakeLlm([response("tool_use", tool_use("add_comment", {"item_id": 5, "body": "x"}, "t1")), response("end_turn", text("ok"))])

    result = run(llm, api, test_mode=False)

    assert [c[6] for c in api.calls if c[0] == "write"] == [False]
    assert result.steps[-1]["simulated"] is False


def test_tool_mapping_to_laravel_routes():
    api = FakeApi()
    llm = FakeLlm([
        response("tool_use",
                 tool_use("create_item", {"pipeline": "leads", "name": "Ann", "stage": "contacted", "type_id": 3}, "a"),
                 tool_use("move_stage", {"pipeline": "leads", "item_id": 5, "stage": "won", "note": "Enrolled"}, "b"),
                 tool_use("set_item_type", {"pipeline": "leads", "item_id": 5, "type_id": 4}, "c"),
                 tool_use("flag_attention_needed", {"item_id": 5, "reason": "Upset parent"}, "d")),
        response("end_turn", text("ok")),
    ])

    run(llm, api, contact_phone="+971501234567", branch_id=2)

    writes = {c[2]: (c[1], c[3], c[4]) for c in api.calls if c[0] == "write"}
    assert writes["/pipelines/leads/items"] == (
        "POST", "leads:write",
        {"name": "Ann", "type_id": 3, "status": "contacted", "branch_id": 2},
    )
    patches = [c for c in api.calls if c[0] == "write" and c[1] == "PATCH"]
    assert [p[4] for p in patches] == [{"status": "won", "note": "Enrolled"}, {"type_id": 4}]
    assert writes["/items/5/attention"] == ("POST", "leads:write", {"reason": "Upset parent"})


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
    assert search_knowledge_base(1, "anything", []) == []


def test_search_uses_the_agents_documents_and_reports_a_step():
    api = FakeApi()
    seen = []
    llm = FakeLlm([response("tool_use", tool_use("search_knowledge_base", {"query": "maths classes"}, "k")),
                   response("end_turn", text("Yes, we do."))])

    result = run_agent(
        AgentRunInput(tenant_domain="tutoring-club", tenant_id=1, agent_key="sales-agent",
                      messages=[{"role": "user", "content": "maths?"}], test_mode=True),
        api=api, llm=llm, kb_search=lambda tenant, q, docs: seen.append((tenant, q, docs)) or ["Maths for ages 6-12."],
    )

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


def test_no_phone_means_new_contact_and_no_lookup():
    api = FakeApi()
    llm = FakeLlm([response("end_turn", text("Hello"))])

    result = run(llm, api)

    assert not [c for c in api.calls if c[1] == "/contacts/lookup"]
    assert "Scenario: new contact" in llm.requests[0]["system"][1]["text"]
    assert result.steps == []


def test_dry_run_result_reaches_the_model_as_a_real_result():
    api = FakeApi()
    llm = FakeLlm([response("tool_use", tool_use("create_item", {"pipeline": "leads", "name": "Ann"}, "a")),
                   response("end_turn", text("ok"))])

    run(llm, api)

    content = json.loads(llm.requests[1]["messages"][-1]["content"][0]["content"])
    assert content == {"data": {"name": "Ann", "id": -1}}


def test_history_is_capped_and_starts_with_a_user_message():
    history = [{"role": "assistant", "content": "Welcome!"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(60)
    ]
    trimmed = trim_history(history)
    assert len(trimmed) <= 50
    assert trimmed[0]["role"] == "user"
    assert trimmed[-1]["content"] == "m59"


def test_refusal_hands_over():
    llm = FakeLlm([response("refusal")])
    result = run(llm, FakeApi())
    assert result.reply == agent_engine.HANDOVER_REPLY


def test_test_mode_simulates_follow_up_writes_on_a_dry_run_item():
    api = FakeApi()
    llm = FakeLlm([
        response("tool_use", tool_use("create_item", {"pipeline": "leads", "name": "Ann"}, "a")),
        response("tool_use", tool_use("flag_attention_needed", {"item_id": -1, "reason": "No KB answer"}, "b")),
        response("end_turn", text("ok")),
    ])

    result = run(llm, api)

    created = json.loads(llm.requests[1]["messages"][-1]["content"][0]["content"])
    assert created["data"]["id"] == -1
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

    result = run_agent(AgentRunInput(tenant_domain="tutoring-club", tenant_id=1, agent_key="sales-agent",
                                     messages=[{"role": "user", "content": "Hi"}], test_mode=True),
                       api=api, llm=llm, kb_search=lambda *a: [], clock=clock)

    assert result.reply == agent_engine.SAFE_REPLY
    assert result.timed_out is True
    assert result.steps[-1] == {"type": "read", "tool": "deadline", "label": "Timed out, handed to the team",
                                "simulated": False, "used_node": "tools"}
    assert llm.requests == []


def test_model_error_returns_the_safe_reply():
    class BrokenLlm:
        def __init__(self):
            self.messages = self

        def create(self, **kwargs):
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

        def create(self, **kwargs):
            raise anthropic.APITimeoutError(request=httpx.Request("POST", "https://bedrock.test"))

    result = run(SlowLlm(), api, contact_phone="+971501234567")

    flags = [c for c in api.calls if c[0] == "write" and c[2] == "/items/41/attention"]
    assert len(flags) == 1 and flags[0][6] is True
    assert result.timed_out is True
    assert [s["tool"] for s in result.steps] == ["look_up_contact", "flag_attention_needed", "deadline"]


def test_each_model_call_gets_a_timeout_inside_the_deadline():
    llm = FakeLlm([response("end_turn", text("Hi"))])

    run_agent(AgentRunInput(tenant_domain="tutoring-club", tenant_id=1, agent_key="sales-agent",
                            messages=[{"role": "user", "content": "Hi"}]),
              api=FakeApi(), llm=llm, kb_search=lambda *a: [], clock=Clock())

    assert 0 < llm.requests[0]["timeout"] <= 40.0


def test_laravel_calls_send_the_contact_header_and_fit_the_deadline(monkeypatch):
    from app import mpa_client

    sent = []

    class Http:
        def request(self, method, url, **kwargs):
            sent.append(kwargs)
            return httpx.Response(200, json={"data": {}})

    monkeypatch.setattr(mpa_client.time, "monotonic", lambda: 100.0)
    api = mpa_client.AgentApi("tutoring-club", "sales-agent", http=Http(), contact_phone="+971501234567", deadline=103.0)

    api.read("/branches", "branches:read")
    api.write("POST", "/items/5/comments", "leads:write", {"body": "x"}, idempotency_key="b:1", dry_run=True)

    assert [kw["headers"]["X-Agent-Contact-Phone"] for kw in sent] == ["+971501234567", "+971501234567"]
    assert [kw["timeout"] for kw in sent] == [3.0, 3.0]
    assert sent[1]["headers"]["X-Dry-Run"] == "1"

    api.deadline = 99.0
    with pytest.raises(mpa_client.DeadlineExceeded):
        api.read("/branches", "branches:read")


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

    def read(self, path, scope, params=None):
        if path != "/contacts/lookup":
            return super().read(path, scope, params)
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
    assert writes[0][1:5] == ("POST", "/attention", "leads:write", {"reason": "Unclear which item"})
    assert "item_id" not in TOOLS_BY_NAME["flag_attention_needed"].definition()["input_schema"]["required"]


def _timing_out_llm():
    class SlowLlm:
        def __init__(self):
            self.messages = self

        def create(self, **kwargs):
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


def test_live_run_records_its_conversation_and_only_real_actions():
    api = FakeApi(writes=[ApiResult(201, {"data": {"id": 77}}), ApiResult(201, {"data": {}}), ApiResult(201, {"data": {}}), ApiResult(201, {"data": {}})])
    llm = FakeLlm([
        response("tool_use", tool_use("search_knowledge_base", {"query": "class times"}, "a")),
        response("tool_use", tool_use("create_item", {"pipeline": "leads", "name": "Ann"}, "b")),
        response("tool_use", tool_use("flag_attention_needed", {"reason_code": "callback_requested", "reason": "Call me"}, "c")),
        response("end_turn", text("Done!")),
    ])

    run(llm, api, contact_phone="+971501234567", test_mode=False, conversation_ref="conv-9", session_id="sess-1", message_ref="msg-3")

    record = [c for c in api.calls if c[0] == "write" and c[2] == "/contact-events"]
    assert len(record) == 1
    body, dry_run = record[0][4], record[0][6]
    assert body == {
        "session_id": "sess-1", "conversation_ref": "conv-9", "message_ref": "msg-3",
        "actions": [{"summary": "Created item in Leads", "item_id": 77, "message_ref": "msg-3"}],
    }
    assert dry_run is False
    assert (api.conversation_ref, api.message_ref, api.session_id) == ("conv-9", "msg-3", "sess-1")
    assert not [c for c in api.calls if c[2] == "/agent/runs"]


def test_answers_only_run_still_records_its_conversation():
    api = FakeApi()

    run(FakeLlm([response("end_turn", text("Hi"))]), api, contact_phone="+971501234567", test_mode=False, session_id="sess-2")

    record = [c for c in api.calls if c[0] == "write" and c[2] == "/contact-events"]
    assert [r[4] for r in record] == [{"session_id": "sess-2", "actions": []}]


@pytest.mark.parametrize("overrides", [
    {"test_mode": True, "contact_phone": "+971501234567", "session_id": "s"},
    {"test_mode": False, "session_id": "s"},
    {"test_mode": False, "contact_phone": "+971501234567"},
])
def test_nothing_is_recorded_in_test_mode_without_a_phone_or_without_a_session(overrides):
    api = FakeApi()

    run(FakeLlm([response("end_turn", text("Hi"))]), api, **overrides)

    assert not [c for c in api.calls if c[0] == "write" and c[2] == "/contact-events"]


def test_model_gets_the_tenants_reason_codes():
    config = {**CONFIG, "attention_reasons": [
        {"code": "complaint", "name": "Complaint", "description": "Unhappy contact."},
        {"code": "other", "name": "Other", "description": "Anything else."},
    ]}
    flag = next(d for d in tool_definitions(available_tools(config), config) if d["name"] == "flag_attention_needed")

    assert flag["input_schema"]["properties"]["reason_code"] == {"type": "string", "enum": ["complaint", "other"]}
    assert "complaint: Unhappy contact." in flag["description"]
    assert flag["input_schema"]["required"] == ["reason_code", "reason"]


def test_engine_hand_over_uses_agent_failed_and_the_runs_message_refs():
    api = FakeApi(lookup={"found": True, "students": [], "parents": [], "items": [{"id": 41, "stage": {"open": True}, "in_scope": True}]})

    run(_timing_out_llm(), api, contact_phone="+971501234567", test_mode=False, conversation_ref="conv-1", message_ref="msg-9", session_id="s")

    flag = next(c for c in api.calls if c[0] == "write" and c[2] == "/items/41/attention")
    assert flag[4]["reason_code"] == "agent_failed"
    assert (api.conversation_ref, api.message_ref) == ("conv-1", "msg-9")


@pytest.mark.parametrize("tool", ["create_student", "create_parent", "book_assessment"])
def test_booking_and_profile_tools_require_an_item(tool):
    assert "item_id" in TOOLS_BY_NAME[tool].required


def test_item_first_action_passes_the_item_and_records_it():
    config = {**CONFIG, "effective_tools": [*CONFIG["effective_tools"], "create_or_update_profile"]}
    api = FakeApi(config=config, writes=[ApiResult(201, {"data": {"id": 5}}), ApiResult(201, {"data": {}})])
    args = {"item_id": 41, "first_name": "Sam", "last_name": "Lee", "status": "prospective", "branch_id": 2}
    llm = FakeLlm([response("tool_use", tool_use("create_student", args, "a")), response("end_turn", text("Done"))])

    run(llm, api, contact_phone="+971501234567", test_mode=False, session_id="s", message_ref="m")

    create = next(c for c in api.calls if c[0] == "write" and c[2] == "/students")
    assert create[4]["item_id"] == 41
    record = next(c for c in api.calls if c[0] == "write" and c[2] == "/contact-events")
    assert record[4]["actions"] == [{"summary": "Created student profile Sam Lee", "item_id": 41, "message_ref": "m"}]


PHONE = "+971501234567"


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
    assert [(f[2], f[4]["reason_code"]) for f in _flags(api)] == [("/attention", "agent_failed")]
    assert result.steps[-1]["tool"] == "no_reply"


def test_running_out_of_rounds_hands_over_as_agent_failed(monkeypatch):
    monkeypatch.setattr(agent_engine.settings, "agent_max_tool_rounds", 2)
    api = FakeApi()
    llm = FakeLlm([response("tool_use", tool_use("get_item_info", {"item_id": 5}, f"r{i}")) for i in range(2)])

    result = run(llm, api, contact_phone=PHONE)

    assert result.reply == agent_engine.SAFE_REPLY
    assert [f[2] for f in _flags(api)] == ["/items/5/attention"]
    assert result.steps[-1]["tool"] == "max_rounds"


def test_refusal_flags_staff():
    api = FakeApi()

    result = run(FakeLlm([response("refusal")]), api, contact_phone=PHONE)

    assert result.reply == agent_engine.SAFE_REPLY
    assert [f[4]["reason_code"] for f in _flags(api)] == ["agent_failed"]


class RefusingApi(FakeApi):
    """Refuses reads of other families' items and, optionally, every attention flag."""

    def __init__(self, refuse_flags=(), **kwargs):
        super().__init__(**kwargs)
        self.refuse_flags = refuse_flags

    def read(self, path, scope, params=None):
        if path == "/items/99":
            self.calls.append(("read", path, scope, params))
            return ApiResult(404, {"message": "Not found."})
        return super().read(path, scope, params)

    def write(self, method, path, scope, body, idempotency_key, dry_run):
        if path in self.refuse_flags:
            self.calls.append(("write", method, path, scope, body, idempotency_key, dry_run))
            return ApiResult(500, {"message": "Server Error"})
        return super().write(method, path, scope, body, idempotency_key, dry_run)


def test_a_refused_item_is_never_the_hand_over_target():
    api = RefusingApi()
    llm = FakeLlm([response("tool_use", tool_use("get_item_info", {"item_id": 99}, "a"))])
    llm.responses.append(anthropic.APITimeoutError(request=httpx.Request("POST", "https://bedrock.test")))

    def create(**kwargs):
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
    api = FakeApi()
    run(FakeLlm(llm_script), api, contact_phone=PHONE, test_mode=False, session_id="s", message_ref="wamid.7")
    return [c[5] for c in api.calls if c[0] == "write"]


def test_a_retried_run_reuses_the_same_idempotency_keys():
    def script(comment):
        return [
            response("tool_use", tool_use("create_item", {"pipeline": "leads", "name": "Ann"}, "a"),
                     tool_use("add_comment", {"item_id": 5, "body": comment}, "b"),
                     tool_use("add_comment", {"item_id": 5, "body": "second note"}, "c")),
            response("end_turn", text("Done")),
        ]

    first, retry = _live_keys(script("Asked about maths")), _live_keys(script("Wants maths classes"))

    assert first == retry
    assert first[:3] == ["wamid.7:create_item:leads:1", "wamid.7:add_comment:5:1", "wamid.7:add_comment:5:2"]
    assert first[-1] == "wamid.7:contact_events"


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
