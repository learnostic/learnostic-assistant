"""One agent runner for the Test agent chat (test_mode) and, later, WhatsApp: config, lookup, prompt, tool loop, steps."""

import copy
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import anthropic

from app import whatsapp_callback
from app.config import settings
from app.mpa_client import AgentApi, ApiResult, MpaClientError

logger = logging.getLogger(__name__)

_TOOL_RESULT_MAX_CHARS = 8000

UsedNode = Literal["knowledge_base", "tools", "pipelines"]


class EngineError(Exception):
    """A failure the caller should surface as a readable error (Laravel or the model unreachable)."""


class AgentSwitchedOff(Exception):
    """Staff switched the agent (or its WhatsApp) off, so the run is declined before the model is called."""


# Laravel's code for an inactive agent (ResolveServiceAgent::AGENT_INACTIVE).
AGENT_INACTIVE = "agent_inactive"


@dataclass
class AgentRunInput:
    tenant_domain: str
    tenant_id: int
    agent_key: str
    messages: list[dict]
    contact_phone: str | None = None
    # The name the contact set on their WhatsApp profile.
    contact_name: str | None = None
    branch_id: int | None = None
    test_mode: bool = False
    # The batch's last WhatsApp message id; it keeps a retried run's writes on the same Idempotency-Keys.
    message_ref: str | None = None
    # whatsapp-api's conversation, where the welcome template is sent.
    conversation_id: str | None = None
    # The number has a welcome template and this contact hasn't had it yet.
    welcome_available: bool = False


@dataclass
class AgentRunResult:
    reply: str
    steps: list[dict] = field(default_factory=list)
    timed_out: bool = False
    # The safe reply went out but staff couldn't be flagged; the session layer must flag the conversation itself.
    handover_failed: bool = False
    # Who replied, so the session layer can save the message under the agent's id and name.
    agent: dict | None = None


@dataclass
class ToolSpec:
    name: str
    tool_key: str
    kind: Literal["read", "write"]
    label: str
    used_node: UsedNode
    description: str
    properties: dict
    required: list[str] = field(default_factory=list)

    def definition(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                # A copy per call, so one run's additions (like reason codes) never reach TOOL_SPECS or another run.
                "properties": copy.deepcopy(self.properties),
                "required": self.required,
                "additionalProperties": False,
            },
        }


_STR = {"type": "string"}
_INT = {"type": "integer"}
_ITEM = {"type": "string", "description": "The item's label, like item_1."}
_STUDENT = {"type": "string", "description": "The student's label, like student_1."}
_PARENT = {"type": "string", "description": "The parent's label, like parent_1."}
_ASSESSMENT = {"type": "string", "description": "The assessment's label, like assessment_1."}
_SUBJECTS = {"type": "array", "items": {"type": "integer"}, "description": "Subject ids from the context's subjects."}

LOOK_UP_CONTACT = "look_up_contact"
SEND_WELCOME_TEMPLATE = "send_welcome_template"

# Model-facing tools; each maps to one tool key from Laravel's AgentToolRegistry and one internal route.
TOOL_SPECS: list[ToolSpec] = [
    ToolSpec("look_up_contact", "look_up_contact", "read", "look up contact", "tools",
             "Refresh what the CRM knows about this conversation's contact: students, parents and items (open and closed).",
             {}, []),
    ToolSpec("get_item_info", "get_item_info", "read", "read item", "tools",
             "Read one CRM item: stage, type, summary, assignee, recent comments, and its pipeline's stages and types.",
             {"item_id": _ITEM}, ["item_id"]),
    ToolSpec("get_student_info", "get_student_info", "read", "read student", "tools",
             "Read a student's profile, branches, level and upcoming lessons.", {"student_id": _STUDENT}, ["student_id"]),
    ToolSpec("get_parent_info", "get_parent_info", "read", "read parent", "tools",
             "Read a parent's contact details and linked students.", {"parent_id": _PARENT}, ["parent_id"]),
    ToolSpec("get_branches", "get_branches", "read", "read branches", "tools",
             "List the branches with location and opening hours.", {}, []),
    ToolSpec("search_knowledge_base", "search_knowledge_base", "read", "search knowledge base", "knowledge_base",
             "Search the knowledge base. Answer factual questions only from what this returns.",
             {"query": _STR}, ["query"]),
    ToolSpec(SEND_WELCOME_TEMPLATE, SEND_WELCOME_TEMPLATE, "write", "send welcome template", "tools",
             "Send this WhatsApp number's welcome template to the contact, once, at the start of your first reply to a new contact. "
             "The result shows the message they received.",
             {}, []),
    ToolSpec("add_comment", "add_comment", "write", "add comment", "tools",
             "Add a note to a CRM item for staff.", {"item_id": _ITEM, "body": _STR}, ["item_id", "body"]),
    ToolSpec("create_follow_up", "create_follow_up", "write", "create follow-up", "tools",
             "Schedule a staff follow-up on a CRM item. due_date as 'YYYY-MM-DD HH:MM'. type is an optional follow-up type slug.",
             {"item_id": _ITEM, "note": _STR, "due_date": _STR, "type": _STR}, ["item_id", "note", "due_date"]),
    ToolSpec("flag_attention_needed", "flag_attention_needed", "write", "flag for attention", "tools",
             "Ask staff to look at this contact: a reason_code and a short reason. Give item_id when you know which item it's about; "
             "leave it out when it's unclear, and it goes on the contact's most recent open item.",
             {"item_id": _ITEM, "reason_code": _STR, "reason": _STR}, ["reason_code", "reason"]),
    ToolSpec("create_item", "create_or_update_item", "write", "create item", "pipelines",
             "Create a CRM item in a pipeline (by slug) for this conversation's contact; their phone is added automatically. "
             "Omit stage to use the pipeline's starting stage. type_id is one of that pipeline's types.",
             {"pipeline": _STR, "name": _STR, "email": _STR, "branch_id": _INT, "stage": _STR,
              "type_id": _INT, "summary": _STR, "priority": {"type": "string", "enum": ["low", "medium", "high"]},
              "profile_id": _STUDENT},
             ["pipeline", "name"]),
    ToolSpec("update_item", "create_or_update_item", "write", "update item", "pipelines",
             "Update fields on an existing CRM item, including its type (not its stage).",
             {"pipeline": _STR, "item_id": _ITEM, "name": _STR, "email": _STR, "branch_id": _INT, "type_id": _INT,
              "summary": _STR, "priority": {"type": "string", "enum": ["low", "medium", "high"]}, "profile_id": _STUDENT},
             ["pipeline", "item_id"]),
    ToolSpec("move_stage", "move_stage_or_pipeline", "write", "move stage", "pipelines",
             "Move a CRM item to another stage (slug) of the same pipeline.",
             {"pipeline": _STR, "item_id": _ITEM, "stage": _STR, "note": _STR}, ["pipeline", "item_id", "stage"]),
    ToolSpec("create_student", "create_or_update_profile", "write", "create student profile", "tools",
             "Create a student profile for this request's item (item_id; create or choose the item first). "
             "status is usually 'prospective' for a new enquiry.",
             {"item_id": _ITEM, "first_name": _STR, "last_name": _STR, "status": {"type": "string", "enum": ["prospective", "active", "inactive", "pause"]},
              "branch_id": _INT, "phone_number": _STR, "email": _STR, "school": _STR, "dob": _STR},
             ["item_id", "first_name", "last_name", "status", "branch_id"]),
    ToolSpec("create_parent", "create_or_update_profile", "write", "create parent profile", "tools",
             "Create a parent profile for this request's item (item_id; create or choose the item first), "
             "optionally linked to a student (relationship id required when linked).",
             {"item_id": _ITEM, "student_id": _STUDENT, "first_name": _STR, "last_name": _STR, "relationship": _INT, "phone_number": _STR, "email": _STR},
             ["item_id", "first_name", "last_name"]),
    ToolSpec("book_assessment", "book_assessment", "write", "book assessment", "tools",
             "Book an assessment for a student at a branch, for this request's item (item_id; create or choose the item first). "
             "start_time as 'YYYY-MM-DD HH:MM:SS' in the branch's local time.",
             {"item_id": _ITEM, "student_id": _STUDENT, "branch_id": _INT, "start_time": _STR, "time_zone": _STR, "subject_ids": _SUBJECTS},
             ["item_id", "student_id", "branch_id", "start_time"]),
    ToolSpec("update_assessment", "update_assessment", "write", "update assessment", "tools",
             "Change an upcoming booked assessment (from upcoming_assessments) on that child's item: a new start_time "
             "('YYYY-MM-DD HH:MM:SS', branch local time), branch_id or subject_ids. Send only what changes; subject_ids replaces the list.",
             {"item_id": _ITEM, "assessment_id": _ASSESSMENT, "start_time": _STR, "branch_id": _INT, "time_zone": _STR, "subject_ids": _SUBJECTS},
             ["item_id", "assessment_id"]),
]
TOOLS_BY_NAME = {spec.name: spec for spec in TOOL_SPECS}
WHATSAPP_SOURCE = "whatsapp"

# The arguments naming what a write acts on; a retried run repeating the same action reuses its Idempotency-Key.
_WRITE_TARGET_ARGS: dict[str, tuple[str, ...]] = {
    "create_item": ("pipeline",),
    "update_item": ("item_id",),
    "move_stage": ("item_id", "stage"),
    "add_comment": ("item_id",),
    "create_follow_up": ("item_id",),
    "flag_attention_needed": ("item_id", "reason_code"),
    "create_student": ("item_id",),
    "create_parent": ("item_id", "student_id"),
    "book_assessment": ("item_id", "student_id"),
    "update_assessment": ("item_id", "assessment_id"),
}

# Mechanics the model needs regardless of the agent's own prompt.
ENGINE_RULES = """# How your tools work
- Tool results are the CRM's real answers. A result with "error" means the action did not happen; read the message and adapt.
- Items, students and parents are named by labels like item_1, student_1 and parent_1. Use only labels from the context or a tool result, and never show them to the contact.
- Never invent ids, prices, dates or availability. Only use branch and type ids from the context or a tool result.
- You can only see and change this contact's own records. If the CRM says a record doesn't belong to them, apologise and offer to have the team help.
- Pipelines, stages and types are referenced by the slugs and ids in the routing context. Only use those.
- Use tools before you reply when the reply depends on CRM data or the knowledge base.
- local_time in the context is now at this WhatsApp number's branch; work out "today" and "tomorrow" from it. Dates and times you give tools are the branch's local time.
- Reply in the contact's language, as a WhatsApp message (no markdown headings or tables).
- Always end with a message to the contact, even right after an action (for example, confirm what you did).
- Don't write to the contact until all your tool calls are done; write your whole reply in your final message, after the last tool call."""


# Read on every run: Laravel serves it from its cache and clears that as soon as staff change a setting.
async def load_agent_config(api: AgentApi) -> dict:
    result = await api.read("/agent/config")
    if result.body.get("code") == AGENT_INACTIVE:
        raise AgentSwitchedOff(result.message)
    if not result.ok:
        raise EngineError(f"Couldn't load the agent's configuration: {result.message}")

    return result.body.get("data") or {}


def tool_definitions(tools: list[ToolSpec], config: dict) -> list[dict]:
    """Tool schemas for the model; the attention reason codes come from the tenant's active reasons."""
    reasons = [r for r in config.get("attention_reasons") or [] if r.get("code")]
    definitions = []
    for spec in tools:
        definition = spec.definition()
        if spec.name == "flag_attention_needed" and reasons:
            schema = definition["input_schema"]["properties"]
            schema["reason_code"] = {"type": "string", "enum": [r["code"] for r in reasons]}
            definition["description"] += " Reason codes: " + "; ".join(f"{r['code']}: {r.get('description') or r.get('name')}" for r in reasons)
        definitions.append(definition)
    return definitions


def available_tools(config: dict, welcome_available: bool = False) -> list[ToolSpec]:
    effective = set(config.get("effective_tools") or [])
    has_docs = bool(config.get("knowledge_base_doc_ids"))
    tools = []
    for spec in TOOL_SPECS:
        if spec.tool_key not in effective:
            continue
        if spec.name == "search_knowledge_base" and not has_docs:
            continue
        # Offered only when it can work, so the model never tries a welcome the number lacks or already sent.
        if spec.name == SEND_WELCOME_TEMPLATE and not welcome_available:
            continue
        tools.append(spec)
    return tools


def local_now(config: dict, branch_id: int | None, now: datetime | None = None) -> tuple[datetime, str]:
    """Now in the WhatsApp number's branch zone, else the academy's, else UTC."""
    zones = config.get("branch_timezones") or {}
    zone = (zones.get(str(branch_id)) if isinstance(zones, dict) and branch_id else None) or config.get("timezone") or "UTC"
    try:
        tz = ZoneInfo(zone)
    except (ZoneInfoNotFoundError, ValueError):
        zone, tz = "UTC", ZoneInfo("UTC")
    return (now or datetime.now(timezone.utc)).astimezone(tz), zone


def tenant_section(instructions: dict | None) -> str:
    """The center's own preferences, placed after the locked rules so those always win."""
    if not instructions:
        return ""
    parts = [
        "# The center's preferences\n"
        "If anything here conflicts with the rules above, follow the rules above."
    ]
    if (style := (instructions.get("style") or "").strip()):
        parts.append(f"## How to write\n{style}")
    if (topics := [t.strip() for t in instructions.get("never_discuss") or [] if t and t.strip()]):
        parts.append(f"## Never discuss\n{'; '.join(topics)}.\nIf asked, decline in your usual tone and offer that the team can help.")
    if (additional := (instructions.get("additional") or "").strip()):
        parts.append(f"## Additional instructions\n{additional}")

    return "\n\n".join(parts) if len(parts) > 1 else ""


def build_system(config: dict, lookup: dict | None, run: AgentRunInput, now: datetime | None = None) -> list[dict]:
    agent = config.get("agent") or {}
    # The real name in the intro example, so the model never fills the blank with the contact's name.
    core_prompt = (agent.get("core_prompt") or "").replace("<your name>", (agent.get("name") or "").strip() or "<your name>")
    stable = "\n\n".join(
        part for part in [
            core_prompt,
            "# Guardrails\n" + (agent.get("core_guardrails") or ""),
            ENGINE_RULES,
            tenant_section(agent.get("tenant_instructions")),
        ] if part.strip()
    )

    routing = config.get("routing") or {}
    fallback = config.get("fallback_pipeline")
    local, zone = local_now(config, run.branch_id, now)
    business = (agent.get("business_name") or "").strip()
    context = {
        "agent_name": agent.get("name"),
        "business_name": business or None,
        "local_time": local.strftime("%A %Y-%m-%d %H:%M"),
        "timezone": zone,
        "default_pipeline": fallback,
        "pipelines": routing.get("pipelines", []),
        "whatsapp_number_branch_id": run.branch_id,
    }
    # Subjects only matter when the agent can book or move an assessment.
    if {"book_assessment", "update_assessment"} & set(config.get("effective_tools") or []):
        context["subjects"] = config.get("subjects") or []
    if run.contact_phone and LOOK_UP_CONTACT not in (config.get("effective_tools") or []):
        contact = {"phone_number": run.contact_phone, "lookup": None}
        scenario = "unknown contact (you have no access to contact records)"
    elif run.contact_phone:
        contact = {"phone_number": run.contact_phone, "lookup": lookup}
        scenario = "existing contact" if (lookup or {}).get("found") else "new contact"
    else:
        contact = {"phone_number": None, "lookup": None}
        scenario = "new contact (no phone number is known in this chat)"

    # The center's name comes from the prompt; a business_name in the config is still added when one is sent.
    identity = f"Your name is {agent.get('name') or 'the assistant'}." + (f" You are the assistant of {business}." if business else "")
    if run.contact_name and run.contact_name.strip():
        contact = {**contact, "whatsapp_name": run.contact_name.strip()}
    dynamic = (
        f"# Context\n{identity}\nScenario: {scenario}.\n"
        f"```json\n{json.dumps({**context, 'contact': contact}, ensure_ascii=False, default=str)}\n```"
    )
    return [
        {"type": "text", "text": stable, "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": dynamic},
    ]


def trim_history(messages: list[dict]) -> list[dict]:
    """The whole conversation as user/assistant turns, starting and ending with a user message (the API needs that); nothing is cut."""
    clean = [
        {"role": m["role"], "content": str(m.get("content", ""))}
        for m in messages
        if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()
    ]
    while clean and clean[0]["role"] != "user":
        clean.pop(0)
    # The model needs the last turn to be the contact's, so our messages sent after it become a note on it.
    trailing = []
    while clean and clean[-1]["role"] == "assistant":
        trailing.insert(0, clean.pop()["content"])
    if clean and trailing:
        notes = "\n".join(f"[Sent to the contact after this message: {text}]" for text in trailing)
        clean[-1] = {"role": "user", "content": f"{clean[-1]['content']}\n\n{notes}"}
    return clean


# Arguments and result keys that name a contact's record; the model sees a label in their place.
_RECORD_KEYS = {
    "item_id": "item", "student_id": "student", "parent_id": "parent", "profile_id": "student", "assessment_id": "assessment",
}
# The record an object's "id" belongs to, by the key holding it.
_RECORD_PARENTS = {
    "items": "item", "item": "item",
    "students": "student", "student": "student", "profile": "student",
    "parents": "parent", "parent": "parent", "relative": "parent",
    "upcoming_assessments": "assessment", "assessments": "assessment",
}
# Shared settings the model passes back (branch_id, type_id), not anyone's records.
_SHARED_PARENTS = {"branches", "branch", "types", "type", "subjects"}
_SHARED_KEYS = {"branch_id", "type_id"}
# The record a tool's result is about.
_RESULT_KINDS = {
    "get_item_info": "item", "create_item": "item", "update_item": "item", "move_stage": "item",
    "get_student_info": "student", "create_student": "student",
    "get_parent_info": "parent", "create_parent": "parent",
    "book_assessment": "assessment", "update_assessment": "assessment",
}


class RecordLabels:
    """Real record ids stay in code; the model only sees labels like item_1, so it can't name a record it wasn't shown."""

    def __init__(self) -> None:
        self._labels: dict[tuple[str, int], str] = {}
        self._ids: dict[str, int] = {}

    def label(self, kind: str, record_id: int) -> str:
        key = (kind, record_id)
        if key not in self._labels:
            label = f"{kind}_{sum(1 for k, _ in self._labels if k == kind) + 1}"
            self._labels[key] = label
            self._ids[label] = record_id
        return self._labels[key]

    def resolve(self, args: dict) -> tuple[dict, str | None]:
        """The args with labels swapped for real ids, or an error naming the first unknown label."""
        real = dict(args)
        for key, kind in _RECORD_KEYS.items():
            value = args.get(key)
            if value in (None, ""):
                real.pop(key, None)
                continue
            record_id = self._ids.get(value) if isinstance(value, str) and value.startswith(f"{kind}_") else None
            if record_id is None:
                return args, f"Unknown {kind} {value!r}. Use a {kind} label (like {kind}_1) from the context or a tool result."
            real[key] = record_id
        return real, None

    def mask(self, value: Any, kind: str | None = None, parent: str | None = None) -> Any:
        """A copy with record ids as labels; other people's and internal ids are dropped."""
        if isinstance(value, list):
            return [self.mask(v, kind, parent) for v in value]
        if not isinstance(value, dict):
            return value
        kind = _RECORD_PARENTS.get(parent or "", kind if parent in (None, "data") else None)
        out = {}
        for key, v in value.items():
            if key == "id" or key.endswith("_id"):
                if not isinstance(v, int) or isinstance(v, bool):
                    if v is not None:
                        out[key] = v
                    continue
                if key == "id" and kind:
                    out[key] = self.label(kind, v)
                elif key in _RECORD_KEYS:
                    out[key] = self.label(_RECORD_KEYS[key], v)
                elif key in _SHARED_KEYS or (key == "id" and parent in _SHARED_PARENTS):
                    out[key] = v
                continue
            out[key] = self.mask(v, kind, key)
        return out


class _ToolRunner:
    def __init__(self, api: AgentApi, config: dict, run: AgentRunInput, kb_search: Callable[..., Awaitable[list[str]]]):
        self.api = api
        self.config = config
        self.run = run
        self.kb_search = kb_search
        self.batch_id = str(uuid.uuid4())
        self.write_count = 0
        self.write_targets: dict[str, int] = {}
        self.steps: list[dict] = []
        # Test mode: items "created" by a dry run get negative placeholder ids so follow-up writes can be simulated too.
        self.simulated_items: dict[int, dict] = {}
        # Test mode: students and parents a dry run "created", keyed by kind and placeholder id.
        self.simulated_people: dict[tuple[str, int], dict] = {}
        # An item this run is about (from the lookup, a tool call, or a create); flagged if the run has to hand over.
        self.known_item_id: int | None = None
        self.labels = RecordLabels()

    async def execute(self, spec: ToolSpec, args: dict) -> tuple[str, bool]:
        """A model's tool call: its labels become real ids, and the result's ids become labels."""
        real, unknown = self.labels.resolve(args)
        if unknown:
            return json.dumps({"error": unknown}), True
        content, is_error = await self.execute_real(spec, real)
        try:
            body = json.loads(content)
        except ValueError:
            # Never pass unparsed text on, as it could hold real ids.
            return json.dumps({"error": "The CRM's answer couldn't be read."}), True
        masked = self.labels.mask(body, _RESULT_KINDS.get(spec.name))
        if isinstance(masked, dict) and isinstance(masked.get("error"), str):
            # Check later: every "#123" is treated as an item, so a future "Student #5" error would get an item label.
            masked["error"] = re.sub(r"#(\d+)", lambda m: self.labels.label("item", int(m.group(1))), masked["error"])
        return json.dumps(masked, ensure_ascii=False, default=str)[:_TOOL_RESULT_MAX_CHARS], is_error

    async def execute_real(self, spec: ToolSpec, args: dict) -> tuple[str, bool]:
        try:
            if spec.name == "search_knowledge_base":
                content, is_error = await self._search(args)
            elif spec.name == SEND_WELCOME_TEMPLATE:
                content, is_error = await self._send_welcome(spec)
            else:
                content, is_error = await self._call_laravel(spec, args)
        except MpaClientError as exc:
            content, is_error = json.dumps({"error": str(exc)}), True

        return content, is_error

    async def _search(self, args: dict) -> tuple[str, bool]:
        query = str(args.get("query", "")).strip()
        chunks = await self.kb_search(self.run.tenant_id, query, self.config.get("knowledge_base_doc_ids") or [])
        self._step("read", "search_knowledge_base", "search knowledge base", "knowledge_base", query, simulated=False)
        if not chunks:
            return json.dumps({"results": [], "note": "Nothing relevant in the knowledge base."}), False
        return json.dumps({"results": chunks}, ensure_ascii=False), False

    async def _send_welcome(self, spec: ToolSpec) -> tuple[str, bool]:
        """Sent by whatsapp-api, then reported to Laravel so the activity log shows it, sent or failed."""
        if self.run.test_mode:
            self._step("write", spec.tool_key, spec.label, spec.used_node, None, simulated=True)
            return json.dumps({"data": {"sent": True, "note": "Test chat: the number's welcome template would be sent here."}}), False

        agent = self.config.get("agent") or {}
        sent, content, detail = await whatsapp_callback.send_welcome(
            self.run.tenant_domain, self.run.conversation_id, agent.get("id"), agent.get("name"),
        )
        self.write_count += 1
        try:
            await self.api.write(
                "POST", "/welcome", {"sent": sent, "detail": detail},
                idempotency_key=f"{self.run.message_ref or self.batch_id}:{SEND_WELCOME_TEMPLATE}", dry_run=False,
            )
        except MpaClientError:
            pass  # The log is best-effort; the welcome itself already went out or failed.
        self._step("write", spec.tool_key, spec.label, spec.used_node, detail, simulated=False)

        if sent:
            return json.dumps({"data": {"sent": True, "message_sent": content}}, ensure_ascii=False), False
        return json.dumps({"error": detail}), True

    def idempotency_key(self, spec: ToolSpec, args: dict) -> str:
        """message_ref + tool + target + its count in this run, so a retried run replays instead of repeating."""
        if not self.run.message_ref:
            return f"{self.batch_id}:{self.write_count}"
        target = ":".join(str(args.get(arg, "")) for arg in _WRITE_TARGET_ARGS.get(spec.name, ()))
        base = f"{self.run.message_ref}:{spec.name}:{target}"
        self.write_targets[base] = self.write_targets.get(base, 0) + 1
        return f"{base}:{self.write_targets[base]}"

    async def _call_laravel(self, spec: ToolSpec, args: dict) -> tuple[str, bool]:
        item_id = args.get("item_id")
        if spec.name == "look_up_contact" and not self.run.contact_phone:
            return json.dumps({"error": "No phone number is known for this conversation, so there's nothing to look up."}), True
        if isinstance(item_id, int) and item_id in self.simulated_items:
            return self._on_simulated_item(spec, args, item_id)
        if (person := self._simulated_person(args)) is not None:
            return self._on_simulated_person(spec, args, person)

        method, path, payload = self._route(spec, args)

        if spec.kind == "read":
            result = await self.api.read(path, params=payload or None)
            self._step("read", spec.tool_key, spec.label, spec.used_node, self._detail(spec, args, result), simulated=False)
            self._remember_item(item_id, result)
            return self._result_content(result), not result.ok

        self.write_count += 1
        result = await self.api.write(
            method, path, payload,
            idempotency_key=self.idempotency_key(spec, args),
            dry_run=self.run.test_mode,
        )
        self._remember_item(item_id, result)
        simulated = self.run.test_mode and result.ok
        self._step("write", spec.tool_key, spec.label, spec.used_node, self._detail(spec, args, result), simulated=simulated)

        if result.ok and not simulated and spec.name == "create_item":
            created_id = (result.body.get("data") or {}).get("id")
            if isinstance(created_id, int):
                self.known_item_id = created_id

        if simulated and spec.name == "create_item":
            placeholder = -len(self.simulated_items) - 1
            data = dict((result.body.get("would") or {}).get("result") or {})
            data["id"] = placeholder
            self.simulated_items[placeholder] = data
            self.known_item_id = placeholder
            return json.dumps({"data": data}, ensure_ascii=False, default=str), False

        # A dry run returns no id, so the new student or parent gets a placeholder the next steps can use.
        if simulated and spec.name in ("create_student", "create_parent"):
            kind = _RESULT_KINDS[spec.name]
            placeholder = -len(self.simulated_people) - 1
            data = {**((result.body.get("would") or {}).get("result") or {}), "id": placeholder}
            self.simulated_people[(kind, placeholder)] = data
            return json.dumps({"data": data}, ensure_ascii=False, default=str), False

        return self._result_content(result), not result.ok

    def _remember_item(self, item_id: Any, result: ApiResult) -> None:
        # Only an item the CRM accepted for this contact, so a hand-over never targets an item it would refuse.
        if isinstance(item_id, int) and result.ok:
            self.known_item_id = item_id

    def _on_simulated_item(self, spec: ToolSpec, args: dict, item_id: int) -> tuple[str, bool]:
        """Reads return the dry-run item; writes are reported as done without calling the CRM."""
        self.known_item_id = item_id
        if spec.kind == "read":
            self._step("read", spec.tool_key, spec.label, spec.used_node, None, simulated=False)
            return json.dumps({"data": self.simulated_items[item_id]}, ensure_ascii=False, default=str), False

        self.write_count += 1
        detail = self._detail(spec, args, ApiResult(200, {}))
        self._step("write", spec.tool_key, spec.label, spec.used_node, detail, simulated=True)
        return json.dumps({"data": {"item_id": item_id, "done": True}}), False

    def _simulated_person(self, args: dict) -> dict | None:
        for key in ("student_id", "profile_id", "parent_id"):
            value = args.get(key)
            if isinstance(value, int) and (_RECORD_KEYS[key], value) in self.simulated_people:
                return self.simulated_people[(_RECORD_KEYS[key], value)]
        return None

    def _on_simulated_person(self, spec: ToolSpec, args: dict, person: dict) -> tuple[str, bool]:
        """Same as a dry-run item: reads return the simulated profile, writes are reported as done."""
        if spec.kind == "read":
            self._step("read", spec.tool_key, spec.label, spec.used_node, None, simulated=False)
            return json.dumps({"data": person}, ensure_ascii=False, default=str), False

        self.write_count += 1
        self._step("write", spec.tool_key, spec.label, spec.used_node, self._detail(spec, args, ApiResult(200, {})), simulated=True)
        return json.dumps({"data": {"done": True}}), False

    def _route(self, spec: ToolSpec, a: dict) -> tuple[str, str, dict]:
        pick = lambda *keys: {k: a[k] for k in keys if a.get(k) not in (None, "")}  # noqa: E731
        match spec.name:
            case "look_up_contact":
                # Laravel reads the phone from X-Agent-Contact-Phone only.
                return "GET", "/contacts/lookup", {}
            case "get_item_info":
                return "GET", f"/items/{int(a['item_id'])}", {}
            case "get_student_info":
                return "GET", f"/students/{int(a['student_id'])}/info", {}
            case "get_parent_info":
                return "GET", f"/parents/{int(a['parent_id'])}/info", {}
            case "get_branches":
                return "GET", "/branches", {}
            case "add_comment":
                return "POST", f"/items/{int(a['item_id'])}/comments", pick("body")
            case "create_follow_up":
                return "POST", f"/items/{int(a['item_id'])}/follow-ups", pick("note", "due_date", "type")
            case "flag_attention_needed":
                # No item: Laravel puts it on the contact's most recent open item.
                if a.get("item_id") is None:
                    return "POST", "/attention", pick("reason_code", "reason")
                return "POST", f"/items/{int(a['item_id'])}/attention", pick("reason_code", "reason")
            case "create_item":
                # The chat is on WhatsApp, so the item's source is WhatsApp, not the model's choice; Laravel leaves it empty if the school lacks it.
                body = {**pick("name", "email", "branch_id", "type_id", "summary", "priority", "profile_id"), "source": WHATSAPP_SOURCE}
                if a.get("stage"):
                    body["status"] = a["stage"]
                # Laravel sets the phone from the contact header; the number's branch fills in a missing branch.
                if self.run.branch_id and "branch_id" not in body:
                    body["branch_id"] = self.run.branch_id
                return "POST", f"/pipelines/{a['pipeline']}/items", body
            case "update_item":
                body = pick("name", "email", "branch_id", "type_id", "summary", "priority", "profile_id")
                return "PATCH", f"/pipelines/{a['pipeline']}/items/{int(a['item_id'])}", body
            case "move_stage":
                body = {"status": a["stage"], **pick("note")}
                return "PATCH", f"/pipelines/{a['pipeline']}/items/{int(a['item_id'])}", body
            case "create_student":
                body = pick("item_id", "first_name", "last_name", "status", "phone_number", "email", "school", "dob")
                body["branch"] = a.get("branch_id") or self.run.branch_id
                return "POST", "/students", body
            case "create_parent":
                student = f"/{int(a['student_id'])}" if a.get("student_id") else ""
                return "POST", f"/students{student}/relatives", pick("item_id", "first_name", "last_name", "relationship", "phone_number", "email")
            case "book_assessment":
                body = pick("item_id", "student_id", "branch_id", "start_time", "time_zone")
                if a.get("subject_ids"):
                    body["subject_id"] = a["subject_ids"]
                return "POST", "/assessment-events", body
            case "update_assessment":
                body = pick("item_id", "branch_id", "start_time", "time_zone")
                if a.get("subject_ids") is not None:
                    body["subject_id"] = a["subject_ids"]
                return "PATCH", f"/assessment-events/{int(a['assessment_id'])}", body
        raise ValueError(f"No route for tool {spec.name!r}")

    @staticmethod
    def _result_content(result: ApiResult) -> str:
        if not result.ok:
            return json.dumps({"error": result.message, "status": result.status}, ensure_ascii=False)
        # Dry-run answers are passed on as the real result so the model behaves as it would live.
        body = result.body
        if body.get("dry_run"):
            body = {"data": (body.get("would") or {}).get("result")}
        return json.dumps(body, ensure_ascii=False, default=str)

    @staticmethod
    def _detail(spec: ToolSpec, args: dict, result: ApiResult) -> str | None:
        if not result.ok:
            return f"Not done: {result.message}"
        would = result.body.get("would") or {}
        match spec.name:
            case "create_item":
                parts = [would.get("pipeline") or args.get("pipeline"), would.get("stage") or args.get("stage"), args.get("name")]
                return " · ".join(str(p) for p in parts if p)
            case "move_stage":
                return f"Item #{args.get('item_id')} → {args.get('stage')}"
            case "add_comment":
                return str(args.get("body", ""))[:120]
            case "create_follow_up":
                return f"{args.get('due_date')} · {str(args.get('note', ''))[:80]}"
            case "flag_attention_needed":
                return str(args.get("reason", ""))[:120]
            case "book_assessment":
                return f"Student #{args.get('student_id')} · {args.get('start_time')}"
            case "update_assessment":
                changes = [args.get("start_time"), f"branch #{args['branch_id']}" if args.get("branch_id") else None,
                           "subjects" if args.get("subject_ids") is not None else None]
                return f"Assessment #{args.get('assessment_id')} → " + ", ".join(str(c) for c in changes if c)
            case "create_student" | "create_parent":
                return f"{args.get('first_name', '')} {args.get('last_name', '')}".strip()
        return None

    def _step(self, kind: str, tool: str, label: str, used_node: UsedNode, detail: str | None, simulated: bool) -> None:
        step: dict[str, Any] = {"type": kind, "tool": tool, "label": label, "simulated": simulated, "used_node": used_node}
        if detail:
            step["detail"] = detail
        self.steps.append(step)


def _text_of(content: list) -> str:
    return "\n".join(block.text for block in content if getattr(block, "type", None) == "text").strip()


SAFE_REPLY = "Just a moment, one of my team members will get back to you shortly."
# Kept for existing callers; every hand-over now uses the same safe reply.
HANDOVER_REPLY = SAFE_REPLY

_MIN_MODEL_CALL_SECONDS = 2.0


_LOOKUP_NAMES_SHOWN = 2


def _name_list(names: list[str]) -> str:
    """'A', 'A and B', or 'A, B +2 more'."""
    names = list(dict.fromkeys(n for n in names if n)) or ["unnamed"]
    if len(names) <= _LOOKUP_NAMES_SHOWN:
        return " and ".join(names)
    return f"{', '.join(names[:_LOOKUP_NAMES_SHOWN])} +{len(names) - _LOOKUP_NAMES_SHOWN} more"


def _items_summary(items: list[dict]) -> str:
    open_items = [i for i in items if (i.get("stage") or {}).get("open")]
    shown = open_items or items
    if not shown:
        return "no open items"
    state = "open" if open_items else "closed"
    noun = "item" if len(shown) == 1 else "items"
    pipelines = [(i.get("pipeline") or {}).get("name") or "" for i in shown]
    where = f" in {_name_list(pipelines)}" if any(pipelines) else ""
    return f"{len(shown)} {state} {noun}{where}"


def summarize_lookup(lookup: dict | None) -> str:
    """One-line, names-only summary of the contact lookup for the test panel; exactly 'new contact' when nothing matched."""
    if (lookup or {}).get("error"):
        return "lookup failed"
    if not (lookup or {}).get("found"):
        return "new contact"
    parents = lookup.get("parents") or []
    students = lookup.get("students") or []
    items = lookup.get("items") or []

    people = []
    if parents:
        children = [s.get("name") or "" for p in parents for s in (p.get("students") or [])]
        people.append(f"Parent of {_name_list(children)}" if children
                      else f"Parent {_name_list([p.get('name') or '' for p in parents])}")
    if students:
        label = "Student" if len(students) == 1 else "Students"
        named = [f"{s.get('name') or 'unnamed'} ({s['status']})" if s.get("status") else (s.get("name") or "") for s in students]
        people.append(f"{label} {_name_list(named)}")

    if people:
        return f"{' · '.join(people)} · {_items_summary(items)}"
    return f"Lead with {_items_summary(items)}" if items else "existing contact"


def _open_item_in_lookup(lookup: dict | None) -> int | None:
    """The only open, in-scope item from the pre-run lookup, if there's exactly one."""
    open_ids = [
        item["id"] for item in (lookup or {}).get("items") or []
        if (item.get("stage") or {}).get("open") and item.get("in_scope", True) and isinstance(item.get("id"), int)
    ]
    # With several open items it's unclear which one a hand-over is about, so it goes to the contact instead.
    return open_ids[0] if len(open_ids) == 1 else None


_HANDOVER_REASONS = {
    "deadline": "The assistant couldn't finish replying in time; please reply to the contact.",
    "model_error": "The assistant couldn't reply (model unavailable); please reply to the contact.",
    "no_reply": "The assistant couldn't write a reply; please reply to the contact.",
    "max_rounds": "The assistant couldn't finish this request in its step limit; please reply to the contact.",
    "refusal": "The assistant declined to answer this message; please reply to the contact.",
}
_HANDOVER_LABELS = {
    "deadline": "Timed out, handed to the team",
    "model_error": "Model unavailable, handed to the team",
    "no_reply": "No reply written, handed to the team",
    "max_rounds": "Step limit reached, handed to the team",
    "refusal": "Declined to answer, handed to the team",
}


async def _hand_over(runner: "_ToolRunner", api: AgentApi, deadline: float, cause: str) -> AgentRunResult:
    """Stops the run with the safe reply and flags agent_failed on the known item, else the contact."""
    spec = TOOLS_BY_NAME["flag_attention_needed"]
    args = {"reason_code": "agent_failed", "reason": _HANDOVER_REASONS[cause]}
    item_id = runner.known_item_id
    flagged = False
    api.deadline = deadline
    # With the CRM switched off there's nothing to flag in; handover_failed tells the caller to mark the chat itself.
    may_flag = spec.tool_key in (runner.config.get("effective_tools") or [])

    if may_flag and item_id is not None:
        flagged = not (await runner.execute_real(spec, {"item_id": item_id, **args}))[1]
    # A refused item flag (deleted item, CRM error) falls back to the contact, so the hand-over is never lost.
    if may_flag and not flagged and runner.run.contact_phone:
        flagged = not (await runner.execute_real(spec, args))[1]

    runner._step("read", cause, _HANDOVER_LABELS[cause], "tools", None, simulated=False)
    can_flag = item_id is not None or bool(runner.run.contact_phone)
    return AgentRunResult(
        reply=SAFE_REPLY, steps=runner.steps, timed_out=cause == "deadline", handover_failed=can_flag and not flagged,
    )


async def run_agent(
    run: AgentRunInput,
    *,
    api: AgentApi | None = None,
    llm: Any = None,
    kb_search: Callable[..., Awaitable[list[str]]] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> AgentRunResult:
    started = clock()
    deadline = started + settings.agent_run_deadline_seconds
    # The model and tools stop early enough to leave time for the hand-over flag.
    work_deadline = deadline - settings.agent_handover_reserve_seconds

    api = api or AgentApi(run.tenant_domain, run.agent_key, contact_phone=run.contact_phone)
    api.contact_phone = run.contact_phone
    api.deadline = work_deadline
    if llm is None and settings.agent_fake_model:
        from app.fake_model import fake_client as llm
    if llm is None:
        from app.llm import async_client as llm
    if kb_search is None:
        from app.ingestion import search_knowledge_base as kb_search

    try:
        config = await load_agent_config(api)
    except MpaClientError as exc:
        raise EngineError(f"Couldn't reach the CRM: {exc}") from exc

    # The test chat still runs, so staff can try an agent before switching it on.
    if not run.test_mode and (config.get("modules") or {}).get("whatsapp") is not True:
        raise AgentSwitchedOff(f"{(config.get('agent') or {}).get('name') or 'The agent'}'s WhatsApp is switched off.")

    runner = _ToolRunner(api, config, run, kb_search)

    # The lookup runs in code before the model, only for the conversation's own phone and only when the agent may use it.
    lookup = None
    if run.contact_phone and LOOK_UP_CONTACT in (config.get("effective_tools") or []):
        try:
            result = await api.read("/contacts/lookup")
            lookup = result.body.get("data") if result.ok else {"error": result.message}
        except MpaClientError as exc:
            lookup = {"error": str(exc)}
        runner._step("read", "look_up_contact", "look up contact", "tools", summarize_lookup(lookup), False)
        runner.known_item_id = _open_item_in_lookup(lookup)

    messages = trim_history(run.messages)
    if not messages:
        raise EngineError("There's no message to reply to.")

    # The test chat shows the welcome as a simulated step.
    tools = available_tools(config, welcome_available=run.welcome_available or run.test_mode)
    # The model sees the lookup with labels in place of record ids.
    system = build_system(config, runner.labels.mask(lookup) if lookup else lookup, run)

    result = await _model_loop(runner, api, llm, tools, system, messages, clock, work_deadline, deadline)
    agent = config.get("agent") or {}
    result.agent = {"id": agent.get("id"), "name": agent.get("name")}
    return result


async def _model_loop(runner, api, llm, tools, system, messages, clock, work_deadline, deadline) -> AgentRunResult:
    asked_for_reply = False
    # Text written next to tool calls; kept so a reply written before the last tool call is never lost.
    earlier_text: list[str] = []
    for round_number in range(1, settings.agent_max_tool_rounds + 1):
        remaining = work_deadline - clock()
        if remaining < _MIN_MODEL_CALL_SECONDS:
            return await _hand_over(runner, api, deadline, "deadline")

        try:
            response = await llm.messages.create(
                model=settings.bedrock_model_id,
                max_tokens=settings.agent_max_tokens,
                system=system,
                tools=tool_definitions(tools, runner.config),
                messages=_with_cache_marker(messages),
                thinking={"type": "adaptive"},
                timeout=remaining,
            )
        except anthropic.APITimeoutError:
            logger.warning("Agent model call timed out (tenant %s)", runner.run.tenant_domain)
            return await _hand_over(runner, api, deadline, "deadline")
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
            logger.warning("Agent model call failed (tenant %s, status %s): %s",
                           runner.run.tenant_domain, getattr(exc, "status_code", None), exc)
            return await _hand_over(runner, api, deadline, "model_error")

        _log_usage(runner.run.tenant_domain, round_number, response)

        if response.stop_reason == "refusal":
            return await _hand_over(runner, api, deadline, "refusal")

        tool_uses = [block for block in response.content if block.type == "tool_use"]
        if response.stop_reason != "tool_use" or not tool_uses:
            # A max_tokens cut-off may end mid-sentence, so it's never sent; it gets the same one retry as an empty answer.
            text = _text_of(response.content) if response.stop_reason != "max_tokens" else ""
            if text or earlier_text:
                return AgentRunResult(reply="\n\n".join([*earlier_text, text]).strip(), steps=runner.steps)
            if response.stop_reason == "max_tokens":
                print(f"[agent] reply cut off at max_tokens={settings.agent_max_tokens}", flush=True)
            if asked_for_reply:
                return await _hand_over(runner, api, deadline, "no_reply")
            asked_for_reply = True
            _ask_for_reply(messages)
            continue

        if (said := _text_of(response.content)):
            earlier_text.append(said)
        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in tool_uses:
            spec = TOOLS_BY_NAME.get(block.name)
            if spec is None or spec not in tools:
                content, is_error = json.dumps({"error": f"Tool {block.name!r} is not available."}), True
            else:
                content, is_error = await runner.execute(spec, dict(block.input or {}))
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": is_error})
        messages.append({"role": "user", "content": results})

        # A tool call that ran into the limit means there's no time left for another model turn.
        if clock() >= work_deadline:
            return await _hand_over(runner, api, deadline, "deadline")

    # Out of rounds: hand over rather than reply with a half-finished answer.
    return await _hand_over(runner, api, deadline, "max_rounds")


def _with_cache_marker(messages: list[dict]) -> list[dict]:
    """A copy whose last block is marked for the model's cache, so the next round reuses everything up to it."""
    if not messages:
        return messages
    last = messages[-1]
    blocks = [{"type": "text", "text": last["content"]}] if isinstance(last["content"], str) else list(last["content"])
    if not blocks or not isinstance(blocks[-1], dict):
        return messages
    blocks[-1] = {**blocks[-1], "cache_control": {"type": "ephemeral"}}
    return [*messages[:-1], {**last, "content": blocks}]


def _log_usage(tenant_domain: str, round_number: int, response) -> None:
    """One line per model call: what came from the cache, what was saved to it, and what was read in full."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    print(
        f"[agent] model call · tenant {tenant_domain} · round {round_number} · "
        f"cache read {getattr(usage, 'cache_read_input_tokens', 0) or 0} · "
        f"cache write {getattr(usage, 'cache_creation_input_tokens', 0) or 0} · "
        f"input {getattr(usage, 'input_tokens', 0) or 0} · output {getattr(usage, 'output_tokens', 0) or 0}",
        flush=True,
    )


_REPLY_NUDGE = "Now write your reply to the contact."


def _ask_for_reply(messages: list[dict]) -> None:
    """Asks once more for the contact's reply; the empty or cut-off answer is dropped and the nudge joins the last user turn."""
    last = messages[-1]
    if isinstance(last["content"], str):
        last["content"] = [{"type": "text", "text": last["content"]}]
    last["content"] = [*last["content"], {"type": "text", "text": _REPLY_NUDGE}]
