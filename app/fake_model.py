"""Load-test stand-in for Bedrock: a scripted answer after a short wait, so everything else in the run is real."""

import asyncio
import re
from types import SimpleNamespace

from app.config import settings

_DEFAULT_PIPELINE = re.compile(r'"default_pipeline": \{[^}]*"slug": "([^"]+)"')
_WHATSAPP_NAME = re.compile(r'"whatsapp_name": "([^"]+)"')


def _block(**fields) -> SimpleNamespace:
    return SimpleNamespace(**fields)


class _Messages:
    async def create(self, *, system, tools, messages, **_):
        await asyncio.sleep(settings.agent_fake_model_delay_seconds)
        context = system[-1]["text"] if system else ""
        last = messages[-1]["content"] if messages else ""
        answering_a_tool = isinstance(last, list) and any(
            isinstance(block, dict) and block.get("type") == "tool_result" for block in last
        )
        pipeline = _DEFAULT_PIPELINE.search(context)

        # First round: create the lead like Sage does; second round: reply.
        if not answering_a_tool and pipeline and any(tool["name"] == "create_item" for tool in tools):
            name = (_WHATSAPP_NAME.search(context) or [None, "Load test enquiry"])[1]
            return SimpleNamespace(
                stop_reason="tool_use",
                content=[_block(type="tool_use", id="fake-create", name="create_item",
                                input={"pipeline": pipeline.group(1), "name": name, "summary": "Load test"})],
                usage=None,
            )
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[_block(type="text", text="Thanks for your message! (load test reply)")],
            usage=None,
        )


fake_client = SimpleNamespace(messages=_Messages())
