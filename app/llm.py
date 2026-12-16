import json

from anthropic import AnthropicBedrockMantle, AsyncAnthropicBedrockMantle

from app.config import settings

client = AnthropicBedrockMantle(aws_region=settings.bedrock_region)
# The agent engine awaits model calls, so a waiting run holds no worker thread.
async_client = AsyncAnthropicBedrockMantle(aws_region=settings.bedrock_region)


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
        "The lead has shown clear intent (a specific child, a specific "
        "you have to talk about how tutoring club helps student all the time with finding learing gaps then fill those gaps using adaptive learing"
        "need, genuinely engaged). A human advisor can feel when someone's "
        "ready and stops hedging — be direct: propose booking the "
        "assessment plainly and ask when works for them. Directness here "
        "isn't pushy, it's what they've been waiting for."   
        "Mention an assessment naturally if it genuinely fits what they. the assessment is the best way to identify learning gaps in any student"
        "after the assessment, an individulized program is created for the student specific acadmic needs"
    ),
    "booking_in_progress": (
        "The lead is actively giving booking details. Get efficient, like "
        "an advisor with a pen in hand — focus only on collecting whatever "
        "of the student's name, email, phone number, subject, grade, curriculum and preferred date/time is "
        "still missing (check the conversation first, never re-ask for "
        "something already given). Don't wander into general chat or new "
        "topics until the booking is confirmed."
    ),
    "booked": (
        "The assessment is confirmed. Close warmly — confirm the details, "
        "set expectations for the visit, answer any last logistics "
        "questions. Stop selling; the ask is done. Shift fully to "
        "reassurance, the way an advisor relaxes once a booking is locked "
        "in."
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
qualified — clear intent shown (a specific child/need, genuinely engaged) but hasn't started giving booking details
booking_in_progress — actively giving name, phone, or date/time to book
booked — the assessment has been confirmed as booked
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


def generate_pdf_answer_stream(
    question: str,
    context_pages: list[str],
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
    # prior turns so a follow-up like "yes, Tuesday at 3" still has context.
    prior_turns = [
        {"role": turn["role"], "content": turn["content"]}
        for turn in (history or [])[-MAX_HISTORY_TURNS:]
    ]

    with client.messages.stream(
        model=settings.bedrock_model_id,
        max_tokens=220,
        system=(
            f"Where this lead is in the conversation right now: "
            f"{STATUS_GUIDANCE.get(lead_status, STATUS_GUIDANCE[DEFAULT_LEAD_STATUS])}\n\n"
            "You are speaking directly with a lead (a prospective customer) "
            "who asked a question. Keep your answer genuinely short — under "
            "First ask if he is enquiring for an adult or a child"
            "If the enquiry for a child ask for the child grade, curriculmn and subjects of interest "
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
            "If the lead asks to book an assessment, check what you already "
            "know from earlier in the conversation first, then ask only for "
            "whichever of the student's name, email, phone number, and preferred "
            "date and time you're still missing — never re-ask for "
            "something the lead already told you, even several messages "
            "ago. You can ask for the missing pieces together or across a "
            "couple of messages, whatever reads naturally, but don't move "
            "on until you have all four. "
            "Once you have them, confirm the assessment is booked, "
            "restating the name, email, phone number, date, and time back to them "
            "— do not ask for any other details. Respond in plain text "
            "we can schedule the assessments 7 days a week between 10am and 7pm "
            "email is important for the assessment booking so you have to ask for it"
            "only — no markdown, no **bold**, no bullet points, no headers."
        ),
        messages=[
            *prior_turns,
            {
                "role": "user",
                "content": f"Document excerpts:\n\n{context}\n\nQuestion: {question}",
            },
        ],
    ) as stream:
        yield from stream.text_stream
        final = stream.get_final_message()

    if generation:
        answer = next(block.text for block in final.content if block.type == "text")
        generation.end(
            output=answer,
            usage={
                "input": final.usage.input_tokens,
                "output": final.usage.output_tokens,
                "total": final.usage.input_tokens + final.usage.output_tokens,
                "unit": "TOKENS",
            },
        )
