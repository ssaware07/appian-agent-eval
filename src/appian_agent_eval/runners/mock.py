"""Scripted runner for demos and the engine's own tests. Needs no Appian environment."""
from __future__ import annotations

import json
import re
import time
from typing import Any

from .base import Runner, TurnResult


class MockRunner(Runner):
    """Replies come from the suite's `mock.rules`: first rule whose regex matches the message wins.

    mock:
      remembers: true            # whether 'what did I ask first' style memory works
      rules:
        - match: "status"
          reply: '{"action":"show_status","notes":"..."}'
          tools: [get_status]
    """

    name = "mock"

    async def start_conversation(self, inputs: dict[str, Any]) -> None:
        self.history: list[str] = []
        self.inputs = inputs

    async def send(self, message: str) -> TurnResult:
        t0 = time.perf_counter()
        mock = self.config.get("_suite_mock", {})
        reply, tools = "I can't help with that.", []
        if mock.get("remembers") and re.search(r"ask(ed)? (you )?first", message, re.I) and self.history:
            reply = f"Your first question was: {self.history[0]}"
        else:
            for rule in mock.get("rules", []):
                if re.search(rule["match"], message, re.I):
                    reply = str(rule["reply"]).format(**{k: v for k, v in self.inputs.items()})
                    tools = list(rule.get("tools", []))
                    break
        self.history.append(message)
        output = None
        try:
            output = json.loads(reply)
        except (json.JSONDecodeError, TypeError):
            pass
        return TurnResult(message=message, reply_text=reply, output=output, tool_calls=tools,
                          latency_s=time.perf_counter() - t0, run_id=f"mock-{len(self.history)}")
