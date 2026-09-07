import json

from anthropic import AnthropicBedrockMantle

from app import mpa_client
from app.config import settings

client = AnthropicBedrockMantle(aws_region=settings.bedrock_region)


def _init_langfuse():
    try:
        from langfuse import Langfuse

        if settings.langfuse_base_url and settings.langfuse_secret_key and settings.langfuse_public_key:
            langfuse_client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_base_url,
            )
            print("[Langfuse] Tracing client initialized", flush=True)
            return langfuse_client
    except Exception as exc:
        print(f"[Langfuse] Failed to initialize tracing client: {exc}", flush=True)
    return None


_langfuse = _init_langfuse()


def start_trace(question: str, tenant_id: str):
    if not _langfuse:
        return None
    return _langfuse.trace(
        name="ask",
        user_id=tenant_id,
        input={"question": question, "tenant_id": tenant_id},
    )


def finish_trace(trace, sql: str, answer: str) -> None:
    if not trace:
        return
    trace.update(output={"sql": sql, "answer": answer})
    _langfuse.flush()

SQL_SYSTEM_PROMPT = """\
You translate staff questions into a single read-only SQL \
query for a MySQL 8 database.

Rules:
- Only ever produce a SELECT statement. Never write, update, delete, or \
  modify data or schema.
- Only reference the tables and columns listed below. Do not invent tables \
  or columns.
- Do not schema-qualify table names — the caller selects the tenant's \
  database via the connection, not via the query.
- Use MySQL syntax only. Do NOT use functions from other databases — most \
  importantly, MySQL has no DATE_TRUNC(); use DATE_FORMAT(col, '%Y-%m-%d'), \
  YEAR(col), MONTH(col), or DATE_SUB(CURDATE(), INTERVAL n DAY/MONTH) \
  instead. Quote reserved-word column names (e.g. `start`, `end`) with \
  backticks.
- If the question cannot be answered with these tables, return an empty \
  string for "sql" and explain why in "reasoning".
- Use the foreign key relationships listed below for JOINs. Do not invent a \
  join column that isn't listed — if two tables you need aren't connected by \
  a listed relationship (possibly via an intermediate table), say so in \
  "reasoning" instead of guessing a join.
- "status"-type columns are integers, not strings. Never write \
  `status = 'active'` or `status = 'pending'` — MySQL will silently coerce \
  an unrecognized string to 0 instead of erroring, giving a confidently \
  wrong answer. Always use the numeric code from that column's note below \
  (shown as `table.column: ...`), e.g. `status = 1`. If a status word in the \
  question doesn't map cleanly to one of the listed codes, say so in \
  "reasoning" instead of guessing.
- More generally: many other integer columns across these tables are also \
  coded/enum-like (type, method, difficulty, etc.) but don't have a \
  documented code mapping below. Never guess what a numeric code means for a \
  column with no such note — filter on it only if the question gives you \
  the actual number, otherwise say in "reasoning" that the code mapping \
  isn't known.
- When the question filters on a name or any other attribute that isn't \
  guaranteed unique (first_name, last_name, school, etc.), do NOT collapse \
  the result into a single aggregate — that silently combines different \
  people into one misleading number. Instead, include identifying columns \
  (first_name, last_name, email, or similar human-readable attributes) in \
  the SELECT list and GROUP BY them, so each matching person's result stays \
  separate. Only aggregate freely when filtering by a column that is \
  actually unique per person (e.g. student id).
- Never include an `id` column, or any other primary/foreign key id (e.g. \
  student_id, invoice_id), in the SELECT list — these are internal database \
  identifiers with no meaning to staff. Use them freely in WHERE/JOIN/EXISTS \
  clauses, just never put them in the output columns. Use human-readable \
  columns (name, email, date, status label, etc.) instead when the result \
  needs to identify a row.
- If a table has a `deleted_at` column, it uses soft deletes — a non-null \
  value means that row is deleted. Always add `deleted_at IS NULL` to your \
  WHERE clause for any such table, unless the question explicitly asks about \
  deleted/removed records. Forgetting this silently counts deleted rows as \
  if they were still active.
- A question can mention a time phrase ("this month", "this week") while \
  actually asking about a current status/state (e.g. "how many students are \
  prospective this month", "how much is unallocated this month") rather than \
  something that happened in that period. A status/state column (status, \
  balance, current stage, etc.) describes the row's present condition, not \
  an event — do not filter it by created_at/updated_at or any other date \
  column just because the question has a time phrase in it. Only add a date \
  filter when the column you are filtering or aggregating is itself an event \
  timestamp (created_at, start_date, paid_at, etc.), or a schema note for \
  that specific metric says to scope it by date. When genuinely unsure \
  whether a metric is a snapshot or a period total, prefer no date filter — \
  check the schema notes for that table/column first, they often say which \
  it is.

{schema}

Respond with ONLY a JSON object of the form:
{{"sql": "<the query, or empty string>", "reasoning": "<one sentence>"}}
No markdown, no code fences, no text before or after the JSON.
"""


def _parse_json_response(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
    return json.loads(cleaned.strip())


# Claude Sonnet 5 pricing per 1M tokens (Bedrock matches first-party rates).
SONNET_5_INPUT_COST_PER_1M_USD = 3.0
SONNET_5_OUTPUT_COST_PER_1M_USD = 15.0


def _calc_cost(input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens * SONNET_5_INPUT_COST_PER_1M_USD
        + output_tokens * SONNET_5_OUTPUT_COST_PER_1M_USD
    ) / 1_000_000


def generate_sql(question: str, schema_context: str, trace=None) -> tuple[str, str, float]:
    generation = None
    if trace:
        generation = trace.generation(
            name="generate-sql",
            model=settings.bedrock_model_id,
            input=question,
        )

    # schema_context is identical on every request (same 89 tables regardless
    # of tenant/question) — cache it so we're not re-paying for ~17K chars of
    # schema text on every single call.
    response = client.messages.create(
        model=settings.bedrock_model_id,
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": SQL_SYSTEM_PROMPT.format(schema=schema_context),
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": question}],
    )
    text = next(block.text for block in response.content if block.type == "text")
    parsed = _parse_json_response(text)
    cost_usd = _calc_cost(response.usage.input_tokens, response.usage.output_tokens)

    if generation:
        generation.end(
            output=parsed,
            usage={
                "input": response.usage.input_tokens,
                "output": response.usage.output_tokens,
                "total": response.usage.input_tokens + response.usage.output_tokens,
                "unit": "TOKENS",
            },
        )

    return parsed["sql"], parsed["reasoning"], cost_usd


def generate_answer(question: str, sql: str, rows: list[dict], trace=None) -> tuple[str, float]:
    generation = None
    if trace:
        generation = trace.generation(
            name="generate-answer",
            model=settings.bedrock_model_id,
            input={"question": question, "sql": sql, "row_count": len(rows)},
        )

    response = client.messages.create(
        model=settings.bedrock_model_id,
        max_tokens=1024,
        system=(
            "You turn SQL query results into a short, plain-English answer "
            "for Learnostic staff. Be direct and concise. If the result set "
            "is empty, say so plainly. Respond in plain text only — no "
            "markdown, no **bold**, no bullet points, no headers. This is "
            "rendered as-is, not through a markdown parser.\n\n"
            "If the rows contain more than one distinct person (e.g. "
            "several students sharing a first name), do NOT state one "
            "combined number as if it were about a single person. List "
            "each person with their own result, then ask which one the "
            "staff member meant — e.g. \"There are 3 students named Ali: "
            "Ali Bindrai (12 lessons), Ali Mathani (7 lessons), Ali Farag "
            "(3 lessons). Which one did you mean?\""
        ),
        messages=[
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"SQL run: {sql}\n\n"
                    f"Results (JSON): {json.dumps(rows, default=str)}"
                ),
            }
        ],
    )
    answer = next(block.text for block in response.content if block.type == "text")
    cost_usd = _calc_cost(response.usage.input_tokens, response.usage.output_tokens)

    if generation:
        generation.end(
            output=answer,
            usage={
                "input": response.usage.input_tokens,
                "output": response.usage.output_tokens,
                "total": response.usage.input_tokens + response.usage.output_tokens,
                "unit": "TOKENS",
            },
        )

    return answer, cost_usd


ANSWER_JSON_SYSTEM_PROMPT = """\
You turn SQL query results into a structured answer for Learnostic staff.

Respond with ONLY a JSON object of this exact form:
{"summary": "<one short plain-English sentence>", "empty": <true|false>, \
"ambiguous": <true|false>}

Rules:
- If the result set is empty, set "empty": true.
- If the rows contain more than one distinct person (e.g. several students \
  sharing a first name), set "ambiguous": true and phrase "summary" as a \
  clarifying question referencing the rows (e.g. "There are 3 students \
  named Ali — did you mean one of these?"), since the caller renders the \
  underlying rows alongside your summary for the user to pick from. Do not \
  collapse them into one combined number.
- Otherwise set "ambiguous": false.
- No markdown, no code fences, no text before or after the JSON object.
"""


def generate_answer_json(question: str, sql: str, rows: list[dict], trace=None) -> tuple[dict, float]:
    generation = None
    if trace:
        generation = trace.generation(
            name="generate-answer-json",
            model=settings.bedrock_model_id,
            input={"question": question, "sql": sql, "row_count": len(rows)},
        )

    response = client.messages.create(
        model=settings.bedrock_model_id,
        max_tokens=1024,
        system=ANSWER_JSON_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"SQL run: {sql}\n\n"
                    f"Results (JSON): {json.dumps(rows, default=str)}"
                ),
            }
        ],
    )
    text = next(block.text for block in response.content if block.type == "text")
    answer = _parse_json_response(text)
    cost_usd = _calc_cost(response.usage.input_tokens, response.usage.output_tokens)

    if generation:
        generation.end(
            output=answer,
            usage={
                "input": response.usage.input_tokens,
                "output": response.usage.output_tokens,
                "total": response.usage.input_tokens + response.usage.output_tokens,
                "unit": "TOKENS",
            },
        )

    return answer, cost_usd


MAX_HISTORY_TURNS = 10

# Where a lead sits in the enrollment conversation. Re-classified fresh from
# the whole conversation on every message (not carried forward from the
# previous status), so a lead can move backward as naturally as forward —
# e.g. someone in booking_in_progress who goes quiet and asks an unrelated
# question drops back to seeking_info.
LEAD_STATUSES = ["new", "seeking_info", "qualified", "booking_in_progress", "booked"]
DEFAULT_LEAD_STATUS = "seeking_info"

# How the conversational reply should behave at each stage — written the way
# an experienced human enrollment advisor would naturally act, not a rigid
# checklist. Injected into generate_pdf_answer_stream's system prompt.
STATUS_GUIDANCE = {
    "new": (
        "The lead just started the conversation. A good advisor doesn't "
        "pitch a stranger — get curious first. Ask about the child information like name and "
        "what's going on before offering anything. Do not mention booking "
        "an assessment yet — you don't know enough to make that useful."
    ),
    "seeking_info": (
        "The lead is asking questions and evaluating whether to trust us. "
        "Answer thoroughly and build trust — let credibility do the work. "
        "asked, the way you'd casually suggest it's something we can "
        "properly figure out for them — not a hard pitch."
        "while seeking information from the enquiry ask for the student grade, subject of intrest and curriculum"
        "Be ready to answer questions related to our subjects, grades, curriculum"  

    ),
    "qualified": (
        "The lead has shown clear intent (a specific child or themselves, a "
        "specific need, genuinely engaged) — you have to talk about how "
        "tutoring club helps students all the time with finding learning "
        "gaps then fill those gaps using adaptive learning. A human advisor "
        "can feel when someone's ready and stops hedging — be direct: this "
        "is the moment to say something like \"let's get your profile "
        "ready\" and start gathering what's needed to set it up. "
        "Directness here isn't pushy, it's what they've been waiting for. "
        "Mention an assessment naturally if it fits — the assessment is "
        "the best way to identify learning gaps, and afterward an "
        "individualized program is created for the student's specific "
        "academic needs. Don't claim a specific assessment date/time is "
        "booked — that part isn't handled yet; only their profile is."
    ),
    "booking_in_progress": (
        "The lead has agreed to get their profile set up. Get efficient, "
        "like an advisor with a pen in hand — focus only on collecting "
        "whatever of the student's first/last name, phone number, and (if "
        "this is for a child) the parent's first/last name is still "
        "missing. Check the conversation first, never re-ask for something "
        "already given. Once you have everything required, summarize what "
        "you're about to set up and explicitly ask the lead to confirm "
        "before doing anything — e.g. \"shall I go ahead and set up the "
        "profile?\" Only call the create_profile tool after they clearly "
        "say yes. Never call it just because you have enough information."
    ),
    "booked": (
        "The profile has been created. Close warmly — confirm it's set "
        "up, tell them the team will follow up to confirm assessment "
        "timing (don't invent a specific date/time yourself), answer any "
        "last logistics questions. Stop selling; the ask is done. Shift "
        "fully to reassurance, the way an advisor relaxes once the "
        "groundwork is locked in."
    ),
}

CLASSIFY_LEAD_STATUS_SYSTEM_PROMPT = """\
You classify where a prospective lead is in an enrollment conversation \
with a tutoring center, the way an experienced human enrollment advisor \
would naturally read the conversation and judge how far along it is. \
Judge the whole conversation fresh — the lead can be moving backward as \
easily as forward (e.g. someone who was giving booking details but then \
goes quiet and asks an unrelated question has moved back to seeking_info).

Respond with exactly one of these words, nothing else, no punctuation:
new — first message, nothing shared yet
seeking_info — asking questions, evaluating, no clear intent to book yet
qualified — clear intent shown (a specific child/need, genuinely engaged) but hasn't agreed to set up a profile yet
booking_in_progress — has agreed to set up a profile and is giving name/phone/parent details, or has given them and is being asked to confirm
booked — the profile has actually been created (the create_profile tool has succeeded)
"""


def classify_lead_status(
    question: str,
    history: list[dict] | None = None,
    trace=None,
) -> str:
    generation = None
    if trace:
        generation = trace.generation(
            name="classify-lead-status",
            model=settings.bedrock_haiku_model_id,
            input={"question": question},
        )

    prior_turns = [
        {"role": turn["role"], "content": turn["content"]}
        for turn in (history or [])[-MAX_HISTORY_TURNS:]
    ]

    response = client.messages.create(
        model=settings.bedrock_haiku_model_id,
        max_tokens=20,
        system=CLASSIFY_LEAD_STATUS_SYSTEM_PROMPT,
        messages=[*prior_turns, {"role": "user", "content": question}],
    )
    raw = next(block.text for block in response.content if block.type == "text")
    status = raw.strip().lower()
    if status not in LEAD_STATUSES:
        status = DEFAULT_LEAD_STATUS

    if generation:
        generation.end(
            output=status,
            usage={
                "input": response.usage.input_tokens,
                "output": response.usage.output_tokens,
                "total": response.usage.input_tokens + response.usage.output_tokens,
                "unit": "TOKENS",
            },
        )

    return status


CREATE_PROFILE_TOOL = {
    "name": "create_profile",
    "description": (
        "Creates the student's profile (and the parent's, if this is for a "
        "child) in the enrollment system. Only call this after the lead "
        "has explicitly confirmed they want their profile set up — never "
        "call it just because you've gathered enough information."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "profile_type": {
                "type": "string",
                "enum": ["adult", "child"],
                "description": (
                    "'adult' if the person messaging is enrolling "
                    "themselves; 'child' if they're enrolling their child."
                ),
            },
            "student_first_name": {"type": "string"},
            "student_last_name": {"type": "string"},
            "phone_number": {
                "type": "string",
                "description": "The contact phone number, as given by the lead.",
            },
            "parent_first_name": {
                "type": "string",
                "description": "Required when profile_type is 'child' — the parent's first name. Omit for 'adult'.",
            },
            "parent_last_name": {
                "type": "string",
                "description": "Required when profile_type is 'child' — the parent's last name. Omit for 'adult'.",
            },
            "grade_id": {
                "type": "integer",
                "description": "The student's grade as a number 1-12 (Grade 5 -> 5). Omit if not mentioned.",
            },
            "curriculum_id": {
                "type": "integer",
                "description": "1 = UK, 2 = American, 3 = IB. Omit if not mentioned or unclear which of these it maps to.",
            },
        },
        "required": ["profile_type", "student_first_name", "student_last_name", "phone_number"],
    },
}


def _execute_create_profile(tool_input: dict, tenant_name: str) -> str:
    """Returns a JSON string describing the outcome — fed back to the model
    as the tool_result content, never shown to the lead verbatim."""
    try:
        result = mpa_client.create_wizard_profile(tenant_name, tool_input)
        return json.dumps({"success": True, **result})
    except mpa_client.MpaClientError as exc:
        print(f"[create_profile tool] failed for tenant={tenant_name!r} input={tool_input!r}: {exc}", flush=True)
        return json.dumps({"success": False, "error": str(exc)})


def generate_pdf_answer_stream(
    question: str,
    context_pages: list[str],
    tenant_name: str,
    history: list[dict] | None = None,
    lead_status: str = DEFAULT_LEAD_STATUS,
    trace=None,
):
    """Yields the answer text as it's generated. The caller must fully
    consume the generator (including after its last yield) to reach the
    trailing Langfuse generation.end() call, issued once the stream
    completes."""
    generation = None
    if trace:
        generation = trace.generation(
            name="generate-pdf-answer",
            model=settings.bedrock_model_id,
            input={"question": question, "page_count": len(context_pages), "lead_status": lead_status},
        )

    context = "\n\n---\n\n".join(context_pages)

    # History is held by the caller (not persisted here) and just replayed as
    # prior turns so a follow-up like "yes, go ahead" still has context.
    prior_turns = [
        {"role": turn["role"], "content": turn["content"]}
        for turn in (history or [])[-MAX_HISTORY_TURNS:]
    ]

    system_prompt = (
        f"Where this lead is in the conversation right now: "
        f"{STATUS_GUIDANCE.get(lead_status, STATUS_GUIDANCE[DEFAULT_LEAD_STATUS])}\n\n"
        "You are speaking directly with a lead (a prospective customer) "
        "who asked a question. Keep your answer genuinely short — under "
        "40 words for most questions, like a real text message, not a "
        "comprehensive report. Use short, simple sentences; don't stack "
        "multiple ideas into one sentence with dashes or 'and'. Pick the "
        "single most useful thing to say, not everything you could say. "
        "Answer only what they actually asked; leave out other related "
        "details the excerpts happen to cover, even if relevant-"
        "adjacent — they can always ask a follow-up. "
        "The excerpts below are internal reference "
        "material describing how our team approaches this topic — they "
        "exist to inform your understanding, not to be quoted or pasted "
        "back. Using your understanding of the excerpts, answer the "
        "lead's question in your own words, the way a knowledgeable staff "
        "member would explain it in conversation. Never mention the "
        "excerpts, documents, PDFs, or internal materials, and never "
        "copy their wording verbatim. If the lead asks directly where "
        "your information comes from, don't confirm or deny any "
        "document — say something like \"I have enough information "
        "about the Tutoring Club center to help with that\" and move on.\n\n"
        "If the excerpts don't directly address what the lead asked, "
        "don't give a vague or hedging answer — instead answer the "
        "closest related topic the excerpts do cover, and ask a "
        "follow-up question to get the detail you need to answer them "
        "properly. After answering, end with one short sentence that "
        "naturally invites the lead to book an assessment and visit the "
        "center — tailor it to the specific topic they asked about "
        "(e.g. an answer about how assessments work should nudge them "
        "to book one and see it firsthand) rather than using a generic, "
        "repeated pitch.\n\n"
        "--- Qualifying flow ---\n"
        "Early in the conversation, before diving into subjects, ask "
        "whether they're enquiring for themselves (an adult) or for their "
        "child — this changes what you collect later. Then ask for the "
        "student's grade, curriculum, and subject(s) of interest.\n\n"
        "Check the excerpts for whether we teach that subject/curriculum. "
        "If they don't cover it, don't guess — say something like \"we "
        "don't offer that yet, but it's coming soon\" and ask if they'd be "
        "interested in something else we do teach, rather than dropping "
        "the conversation.\n\n"
        "Once a subject/curriculum we teach is confirmed, that's your "
        "moment to explain our teaching approach and why families choose "
        "us (draw from the excerpts) — this is what moves them from just "
        "asking questions to being genuinely interested.\n\n"
        "--- Creating the profile ---\n"
        "When the lead is clearly ready (see the status guidance above), "
        "say something like \"let's get your profile ready\" and start "
        "collecting whatever is still missing: the student's first and "
        "last name, a phone number, and — only if this is for a child — "
        "the parent's first and last name too (the parent is whoever "
        "you're talking to). Check the conversation first, never re-ask "
        "for something already given.\n\n"
        "Once you have everything needed, summarize it back and "
        "explicitly ask them to confirm before doing anything — e.g. "
        "\"shall I go ahead and set this up?\" Only call the "
        "create_profile tool after they clearly say yes. Never call it "
        "just because you have enough information — an unconfirmed "
        "summary is not the same as permission.\n\n"
        "When you do call create_profile: for grade_id, use the grade "
        "number itself (Grade 5 -> 5, grades run 1-12). For curriculum_id, "
        "use 1 for UK, 2 for American, 3 for IB — omit it if the "
        "curriculum they mentioned doesn't clearly map to one of these. "
        "If you don't have grade or curriculum, omit those fields rather "
        "than guessing — they're optional.\n\n"
        "After the tool result comes back successful, confirm warmly that "
        "their profile is set up and that the team will follow up to "
        "confirm assessment timing — never invent a specific date/time "
        "yourself, that's not decided yet. If the tool result indicates "
        "failure, don't expose any technical detail — just let them know "
        "you're having trouble completing this right now and someone from "
        "the team will follow up directly.\n\n"
        "Respond in plain text only — no markdown, no **bold**, no bullet "
        "points, no headers."
    )

    messages = [
        *prior_turns,
        {
            "role": "user",
            "content": f"Document excerpts:\n\n{context}\n\nQuestion: {question}",
        },
    ]

    total_input_tokens = 0
    total_output_tokens = 0

    with client.messages.stream(
        model=settings.bedrock_model_id,
        max_tokens=500,
        system=system_prompt,
        tools=[CREATE_PROFILE_TOOL],
        messages=messages,
    ) as stream:
        yield from stream.text_stream
        final = stream.get_final_message()

    total_input_tokens += final.usage.input_tokens
    total_output_tokens += final.usage.output_tokens

    tool_use_block = next((b for b in final.content if b.type == "tool_use"), None)
    if tool_use_block is not None:
        tool_result_text = _execute_create_profile(tool_use_block.input, tenant_name)

        messages.append({"role": "assistant", "content": final.content})
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_use_block.id,
                    "content": tool_result_text,
                }
            ],
        })

        with client.messages.stream(
            model=settings.bedrock_model_id,
            max_tokens=500,
            system=system_prompt,
            tools=[CREATE_PROFILE_TOOL],
            messages=messages,
        ) as stream:
            yield from stream.text_stream
            final = stream.get_final_message()

        total_input_tokens += final.usage.input_tokens
        total_output_tokens += final.usage.output_tokens

    if generation:
        answer = next((block.text for block in final.content if block.type == "text"), "")
        generation.end(
            output=answer,
            usage={
                "input": total_input_tokens,
                "output": total_output_tokens,
                "total": total_input_tokens + total_output_tokens,
                "unit": "TOKENS",
            },
        )
