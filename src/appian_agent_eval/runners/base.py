"""Runner interface: something that can hold a conversation with one Appian agent."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TurnResult:
    message: str
    reply_text: str = ""                 # what the agent said, as plain text
    output: Any = None                   # parsed structured output (e.g. the agent's JSON), if any
    tool_calls: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    run_id: str | None = None
    raw: Any = None                      # raw response, kept for the report
    error: str | None = None


class Runner(ABC):
    """One conversation per start()/stop() pair."""

    name = "base"

    def __init__(self, agent: dict[str, Any], config: dict[str, Any]):
        self.agent = agent
        self.config = config

    async def open(self) -> None:          # once per suite (login, connect)
        pass

    async def close(self) -> None:
        pass

    @abstractmethod
    async def start_conversation(self, inputs: dict[str, Any]) -> None:
        ...

    @abstractmethod
    async def send(self, message: str) -> TurnResult:
        ...

    async def end_conversation(self) -> None:
        pass
