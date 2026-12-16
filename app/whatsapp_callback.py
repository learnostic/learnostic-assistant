import asyncio

import httpx

from app.config import settings
from app.mpa_client import shared_http

# Longer than whatsapp-api's worst Meta send (20 s x 2), so a slow send isn't mistaken for a failure.
_CALLBACK_TIMEOUT_SECONDS = 60.0
# Seconds to wait before each retry; only a request that never reached whatsapp-api is retried.
_RETRY_DELAYS = (1, 5, 15)


def configured() -> bool:
    return bool(settings.whatsapp_api_url and settings.whatsapp_internal_api_key)


async def report_agent_reply(tenant_domain: str, conversation_id: str, payload: dict) -> bool:
    """Sends a finished run back to whatsapp-api; never retries once it arrived, as the reply may already be sent."""
    url = (
        f"{settings.whatsapp_api_url.rstrip('/')}/api/internal/agent/tenants/{tenant_domain}"
        f"/conversations/{conversation_id}/replies"
    )
    headers = {"x-internal-api-key": settings.whatsapp_internal_api_key, "Accept": "application/json"}

    for attempt in range(len(_RETRY_DELAYS) + 1):
        try:
            response = await shared_http().post(url, json=payload, headers=headers, timeout=_CALLBACK_TIMEOUT_SECONDS)
        except httpx.ConnectError as exc:
            print(f"[agent callback] couldn't reach whatsapp-api for {conversation_id}: {exc}", flush=True)
            if attempt < len(_RETRY_DELAYS):
                await asyncio.sleep(_RETRY_DELAYS[attempt])
            continue
        except httpx.HTTPError as exc:
            print(f"[agent callback] no answer from whatsapp-api for {conversation_id}, not retried: {exc!r}", flush=True)
            return False
        if response.status_code >= 400:
            print(f"[agent callback] whatsapp-api refused {conversation_id}: {response.status_code} {response.text[:200]}", flush=True)
        return response.status_code < 400

    print(f"[agent callback] gave up on {conversation_id} after {len(_RETRY_DELAYS) + 1} tries", flush=True)
    return False
