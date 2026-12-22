import hmac
import json
from contextlib import asynccontextmanager
from typing import Literal

import pymysql
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from botocore.exceptions import ClientError

from app.agent_engine import AgentRunInput, AgentSwitchedOff, EngineError, run_agent
from app.config import settings
from app.db import run_query
from app.knowledge_base_pipeline import process_deletion, process_resource
from app.mpa_client import close_shared_http
from app import whatsapp_callback
from app.llm import classify_lead_status, finish_trace, generate_answer, generate_answer_json, generate_pdf_answer_stream, generate_sql, start_trace
from app.pdf_qa import get_index
from app.schema_context import render_schema_context
from app.sql_guardrails import SqlValidationError, validate_and_prepare, validate_tenant_id
from app.webhooks import report_ai_credit_usage

@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    # Closes the agent runs' shared connection pool to mpa-app.
    await close_shared_http()


app = FastAPI(title="Learnostic Assistant", lifespan=lifespan)


# Laravel -> assistant calls (knowledge base, agent engine) share mpa-app's x-internal-api-key secret.
def _verify_internal_api_key(x_internal_api_key: str = Header(default="")) -> None:
    expected = settings.laravel_internal_api_key
    if not expected or not hmac.compare_digest(x_internal_api_key, expected):
        raise HTTPException(status_code=401, detail="Unauthorized")


class AskRequest(BaseModel):
    question: str
    tenant_id: int
    tenant_name: str


class Table(BaseModel):
    columns: list[str]
    rows: list[list[str]]


class AskResponse(BaseModel):
    answer: str
    sql: str
    table: Table | None = None


class AskJsonResponse(BaseModel):
    answer: dict
    sql: str
    table: Table | None = None


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class PdfAskRequest(BaseModel):
    question: str
    tenant_id: int
    tenant_name: str
    history: list[HistoryMessage] = []


def _build_table(rows: list[dict]) -> Table | None:
    # A single scalar (one row, one column) reads better as a sentence than
    # a table — only tabulate when there's an actual grid of data.
    if not rows or (len(rows) == 1 and len(rows[0]) == 1):
        return None
    columns = list(rows[0].keys())
    return Table(columns=columns, rows=[[str(row[col]) for col in columns] for row in rows])


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _run_pipeline(request: AskRequest):
    """Shared question -> SQL -> rows pipeline used by both /ask/text and /ask/json.

    Returns (trace, sql, rows, reasoning, cost_usd). sql=="" and rows==[] mean
    no query could be generated — reasoning explains why and the caller
    should return early. Raises HTTPException on validation/db errors.
    """
    trace = start_trace(request.question, str(request.tenant_id))

    try:
        # Each tenant is a separate MySQL database named customer_<tenant_id>
        # (schema-per-tenant) — this builds and validates that schema name.
        tenant_schema = validate_tenant_id(request.tenant_id)
    except SqlValidationError as exc:
        finish_trace(trace, sql="", answer=f"[rejected tenant_id] {exc}")
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    schema_context = render_schema_context()
    generated_sql, reasoning, sql_cost_usd = generate_sql(request.question, schema_context, trace=trace)
    total_cost_usd = sql_cost_usd

    if not generated_sql:
        finish_trace(trace, sql="", answer=reasoning)
        report_ai_credit_usage(request.tenant_id, request.tenant_name, total_cost_usd)
        return trace, "", [], reasoning, total_cost_usd

    try:
        validated_sql = validate_and_prepare(generated_sql)
    except SqlValidationError as exc:
        finish_trace(trace, sql=generated_sql, answer=f"[rejected sql] {exc}")
        report_ai_credit_usage(request.tenant_id, request.tenant_name, total_cost_usd)
        raise HTTPException(status_code=422, detail=f"Generated query rejected: {exc}") from exc

    try:
        rows = run_query(tenant_schema, validated_sql)
    except (pymysql.err.OperationalError, OSError) as exc:
        # TODO: this leaks driver/connection internals in the response body —
        # fine while debugging locally, but switch to the generic message
        # before this is reachable from anywhere but localhost.
        finish_trace(trace, sql=validated_sql, answer=f"[db error] {exc}")
        report_ai_credit_usage(request.tenant_id, request.tenant_name, total_cost_usd)
        raise HTTPException(
            status_code=503,
            detail=f"Could not reach the database replica: {exc}",
        ) from exc

    return trace, validated_sql, rows, reasoning, total_cost_usd


@app.post("/ask/text", response_model=AskResponse)
def ask_text(request: AskRequest) -> AskResponse:
    trace, sql, rows, reasoning, total_cost_usd = _run_pipeline(request)

    if not sql:
        return AskResponse(answer=reasoning, sql="")

    answer, answer_cost_usd = generate_answer(request.question, sql, rows, trace=trace)
    total_cost_usd += answer_cost_usd
    finish_trace(trace, sql=sql, answer=answer)
    report_ai_credit_usage(request.tenant_id, request.tenant_name, total_cost_usd)

    return AskResponse(answer=answer, sql=sql, table=_build_table(rows))


@app.post("/ask/json", response_model=AskJsonResponse)
def ask_json(request: AskRequest) -> AskJsonResponse:
    trace, sql, rows, reasoning, total_cost_usd = _run_pipeline(request)

    if not sql:
        answer = {"summary": reasoning, "empty": True, "ambiguous": False}
        return AskJsonResponse(answer=answer, sql="")

    answer, answer_cost_usd = generate_answer_json(request.question, sql, rows, trace=trace)
    total_cost_usd += answer_cost_usd
    finish_trace(trace, sql=sql, answer=json.dumps(answer))
    report_ai_credit_usage(request.tenant_id, request.tenant_name, total_cost_usd)

    return AskJsonResponse(answer=answer, sql=sql, table=_build_table(rows))


@app.post("/ask/learnostic-documents")
def ask_pdf(request: PdfAskRequest) -> StreamingResponse:
    trace = start_trace(request.question, str(request.tenant_id))

    try:
        index = get_index()
    except ClientError as exc:
        finish_trace(trace, sql="", answer=f"[pdf index error] {exc}")
        raise HTTPException(status_code=503, detail=f"Could not load the reference document: {exc}") from exc

    relevant_pages = index.retrieve(request.question)
    history = [turn.model_dump() for turn in request.history]

    # Classified before the streamed reply starts, since the reply's tone
    # (see STATUS_GUIDANCE) depends on it — this is a real added delay
    # (a full extra model round trip) before the first token, traded for a
    # reply that actually behaves differently at each stage of the lead's
    # conversation rather than just a fixed persona.
    lead_status = classify_lead_status(request.question, history=history, trace=trace)

    def stream_answer():
        # No cost webhook for this endpoint (unlike /ask/text and
        # /ask/json) — accumulate only for the trailing Langfuse trace.
        chunks = []
        try:
            for chunk in generate_pdf_answer_stream(
                request.question,
                relevant_pages,
                history=history,
                lead_status=lead_status,
                trace=trace,
            ):
                chunks.append(chunk)
                yield chunk
        finally:
            finish_trace(trace, sql="", answer="".join(chunks))

    return StreamingResponse(stream_answer(), media_type="text/plain")


class IngestRequest(BaseModel):
    doc_id: str
    tenant_id: int
    tenant_name: str
    type: Literal["pdf", "link"]
    title: str
    source_url: str | None = None
    s3_path: str | None = None


@app.post("/knowledge-base/ingest", status_code=202, dependencies=[Depends(_verify_internal_api_key)])
def ingest_knowledge_base_resource(request: IngestRequest, background_tasks: BackgroundTasks) -> dict[str, str]:
    # Accepted now; the result is reported back to Laravel's status callback when the pipeline finishes.
    background_tasks.add_task(
        process_resource,
        doc_id=request.doc_id,
        tenant_id=request.tenant_id,
        tenant_name=request.tenant_name,
        resource_type=request.type,
        title=request.title,
        source_url=request.source_url,
        s3_path=request.s3_path,
    )
    return {"status": "accepted"}


@app.delete("/knowledge-base/{doc_id}", dependencies=[Depends(_verify_internal_api_key)])
def delete_knowledge_base_resource(doc_id: str) -> dict[str, str]:
    process_deletion(doc_id)
    return {"status": "deleted"}


class AgentMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AgentRunRequest(BaseModel):
    tenant_domain: str
    tenant_id: int
    agent_key: str
    messages: list[AgentMessage]
    contact_phone: str | None = None
    contact_name: str | None = None
    branch_id: int | None = None
    message_ref: str | None = None
    # whatsapp-api's conversation; /agent/run sends the reply back for it.
    conversation_id: str | None = None


class AgentRunResponse(BaseModel):
    reply: str
    steps: list[dict]
    timed_out: bool = False
    handover_failed: bool = False
    agent: dict | None = None


def _run_input(request: AgentRunRequest, test_mode: bool) -> AgentRunInput:
    return AgentRunInput(
        tenant_domain=request.tenant_domain,
        tenant_id=request.tenant_id,
        agent_key=request.agent_key,
        messages=[m.model_dump() for m in request.messages],
        contact_phone=request.contact_phone,
        contact_name=request.contact_name,
        branch_id=request.branch_id,
        test_mode=test_mode,
        message_ref=request.message_ref,
        conversation_id=request.conversation_id,
    )


async def _run(request: AgentRunRequest, test_mode: bool) -> AgentRunResponse:
    try:
        result = await run_agent(_run_input(request, test_mode))
    except AgentSwitchedOff as exc:
        # Not a failure: the caller leaves the conversation to staff without flagging it (an inactive agent or WhatsApp off).
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except EngineError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return AgentRunResponse(
        reply=result.reply, steps=result.steps, timed_out=result.timed_out, handover_failed=result.handover_failed,
        agent=result.agent,
    )


@app.post("/agent/test", response_model=AgentRunResponse, dependencies=[Depends(_verify_internal_api_key)])
async def agent_test(request: AgentRunRequest) -> AgentRunResponse:
    # Always a dry run: writes are simulated by Laravel and nothing is sent to WhatsApp.
    return await _run(request, test_mode=True)


@app.post("/agent/run", status_code=202, dependencies=[Depends(_verify_internal_api_key)])
async def agent_run(request: AgentRunRequest, background_tasks: BackgroundTasks) -> dict[str, str]:
    # Always live; accepted at once, and the outcome is sent back to whatsapp-api for the conversation.
    if not request.conversation_id:
        raise HTTPException(status_code=422, detail="conversation_id is required")
    if not whatsapp_callback.configured():
        raise HTTPException(status_code=503, detail="The WhatsApp callback isn't configured on this server.")
    background_tasks.add_task(_run_and_report, request)
    return {"status": "accepted"}


async def _run_and_report(request: AgentRunRequest) -> None:
    payload: dict = {"message_ref": request.message_ref, "reply": "", "agent": None, "handover_failed": False, "detail": None}
    try:
        result = await run_agent(_run_input(request, test_mode=False))
        payload.update(outcome="replied", reply=result.reply, agent=result.agent, handover_failed=result.handover_failed)
    except AgentSwitchedOff as exc:
        payload.update(outcome="agent_off", detail=str(exc))
    except Exception as exc:  # noqa: BLE001 - any failure still has to reach whatsapp-api
        print(f"[agent run] failed for {request.conversation_id}: {exc!r}", flush=True)
        payload.update(outcome="failed", detail=str(exc))

    await whatsapp_callback.report_agent_reply(request.tenant_domain, request.conversation_id, payload)
