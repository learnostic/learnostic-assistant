"""Agent runs from whatsapp-api's FIFO queue: read the history, run the agent, send the reply back, delete the job."""

import asyncio
import json
import signal
from collections.abc import Awaitable, Callable

import boto3
from pydantic import BaseModel, ValidationError

from app import whatsapp_callback
from app.agent_engine import AgentRunInput, AgentSwitchedOff, run_agent
from app.config import settings
from app.mpa_client import close_shared_http, shared_http

_WAIT_SECONDS = 20
_HISTORY_TIMEOUT_SECONDS = 15.0
# Covers the reply callback (60 s), so the job can't come back while its reply is being sent.
_CALLBACK_VISIBILITY_SECONDS = 90
# Used when the queue's redrive policy can't be read.
_DEFAULT_MAX_RECEIVES = 3
_POLL_ERROR_PAUSE_SECONDS = 5


class AgentJob(BaseModel):
    tenant_domain: str
    tenant_id: int
    agent_key: str
    conversation_id: str
    contact_phone: str | None = None
    contact_name: str | None = None
    branch_id: int | None = None
    message_ref: str


class ConversationGone(Exception):
    """whatsapp-api no longer has the conversation, so the job can never succeed."""


async def fetch_history(job: AgentJob) -> list[dict]:
    url = (
        f"{settings.whatsapp_api_url.rstrip('/')}/api/internal/agent/tenants/{job.tenant_domain}"
        f"/conversations/{job.conversation_id}/history"
    )
    headers = {"x-internal-api-key": settings.whatsapp_internal_api_key, "Accept": "application/json"}
    response = await shared_http().get(url, headers=headers, timeout=_HISTORY_TIMEOUT_SECONDS)
    if response.status_code == 404:
        raise ConversationGone(response.text[:200])
    response.raise_for_status()
    return response.json()["data"]["messages"]


async def handle_job(
    job: AgentJob, receive_count: int, max_receives: int, before_reply: Callable[[], Awaitable[None]],
) -> bool:
    """Runs one job; True means delete it, False leaves it for SQS to retry."""
    payload: dict = {"message_ref": job.message_ref, "reply": "", "agent": None, "handover_failed": False, "detail": None}
    try:
        messages = await fetch_history(job)
        result = await run_agent(AgentRunInput(
            tenant_domain=job.tenant_domain,
            tenant_id=job.tenant_id,
            agent_key=job.agent_key,
            messages=messages,
            contact_phone=job.contact_phone,
            contact_name=job.contact_name,
            branch_id=job.branch_id,
            message_ref=job.message_ref,
        ))
        payload.update(outcome="replied", reply=result.reply, agent=result.agent, handover_failed=result.handover_failed)
    except AgentSwitchedOff as exc:
        payload.update(outcome="agent_off", detail=str(exc))
    except ConversationGone as exc:
        print(f"[agent worker] conversation {job.conversation_id} is gone, job dropped: {exc}", flush=True)
        return True
    except Exception as exc:  # noqa: BLE001 - nothing was sent yet, so a retry is safe
        print(f"[agent worker] run {receive_count}/{max_receives} failed for {job.conversation_id}: {exc!r}", flush=True)
        if receive_count < max_receives:
            return False
        payload.update(outcome="failed", detail=str(exc))

    # Once the reply is posted the job is never retried, as a retry could send it twice.
    await before_reply()
    await whatsapp_callback.report_agent_reply(job.tenant_domain, job.conversation_id, payload)
    return True


def read_max_receives(sqs, queue_url: str) -> int:
    try:
        attributes = sqs.get_queue_attributes(QueueUrl=queue_url, AttributeNames=["RedrivePolicy"])["Attributes"]
        return int(json.loads(attributes["RedrivePolicy"])["maxReceiveCount"])
    except Exception as exc:  # noqa: BLE001 - the default keeps the worker running
        print(f"[agent worker] couldn't read the redrive policy, assuming {_DEFAULT_MAX_RECEIVES}: {exc!r}", flush=True)
        return _DEFAULT_MAX_RECEIVES


async def process_message(sqs, queue_url: str, message: dict, max_receives: int) -> None:
    receipt = message["ReceiptHandle"]

    async def delete() -> None:
        try:
            await asyncio.to_thread(sqs.delete_message, QueueUrl=queue_url, ReceiptHandle=receipt)
        except Exception as exc:  # noqa: BLE001 - the job reappears; whatsapp-api skips a reply it already sent
            print(f"[agent worker] couldn't delete job {message.get('MessageId')}: {exc!r}", flush=True)

    async def keep_hidden() -> None:
        try:
            await asyncio.to_thread(
                sqs.change_message_visibility,
                QueueUrl=queue_url, ReceiptHandle=receipt, VisibilityTimeout=_CALLBACK_VISIBILITY_SECONDS,
            )
        except Exception as exc:  # noqa: BLE001 - the reply still goes out
            print(f"[agent worker] couldn't extend job {message.get('MessageId')}: {exc!r}", flush=True)

    try:
        job = AgentJob.model_validate_json(message["Body"])
    except ValidationError as exc:
        print(f"[agent worker] unreadable job {message.get('MessageId')} dropped: {exc}", flush=True)
        await delete()
        return

    receive_count = int((message.get("Attributes") or {}).get("ApproximateReceiveCount", "1"))
    if await handle_job(job, receive_count, max_receives, keep_hidden):
        await delete()


async def _poll(sqs, queue_url: str, max_receives: int, stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            response = await asyncio.to_thread(
                sqs.receive_message,
                QueueUrl=queue_url,
                MaxNumberOfMessages=1,
                WaitTimeSeconds=_WAIT_SECONDS,
                MessageSystemAttributeNames=["ApproximateReceiveCount"],
            )
        except Exception as exc:  # noqa: BLE001 - keep polling after a network or AWS error
            print(f"[agent worker] receive failed: {exc!r}", flush=True)
            await asyncio.sleep(_POLL_ERROR_PAUSE_SECONDS)
            continue
        for message in response.get("Messages", []):
            await process_message(sqs, queue_url, message, max_receives)


async def main() -> None:
    queue_url = settings.aws_sqs_whatsapp_agent_runs_fifo_url
    if not queue_url or not whatsapp_callback.configured():
        raise SystemExit("AWS_SQS_WHATSAPP_AGENT_RUNS_FIFO_URL, WHATSAPP_API_URL and WHATSAPP_INTERNAL_API_KEY must be set.")

    sqs = boto3.client("sqs", region_name=settings.aws_region)
    max_receives = read_max_receives(sqs, queue_url)
    stop = asyncio.Event()
    # On shutdown each poller finishes its current job, then stops.
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)

    print(f"[agent worker] listening with {settings.agent_worker_concurrency} pollers, max receives {max_receives}", flush=True)
    try:
        await asyncio.gather(*(_poll(sqs, queue_url, max_receives, stop) for _ in range(settings.agent_worker_concurrency)))
    finally:
        await close_shared_http()


if __name__ == "__main__":
    asyncio.run(main())
