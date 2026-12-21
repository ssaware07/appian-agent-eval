"""Load and validate YAML test suites and the environment config."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_ENV_REF = re.compile(r"\$\{([A-Z0-9_]+)\}")


def expand_env(value: Any) -> Any:
    """Replace ${VAR} references with environment values, recursively."""
    if isinstance(value, str):
        def repl(m: re.Match) -> str:
            name = m.group(1)
            if name not in os.environ:
                raise SpecError(f"Environment variable {name} is not set")
            return os.environ[name]
        return _ENV_REF.sub(repl, value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


class SpecError(ValueError):
    pass


@dataclass
class Turn:
    message: str
    checks: list[dict] = field(default_factory=list)


@dataclass
class Case:
    id: str
    turns: list[Turn]
    inputs: dict[str, Any] = field(default_factory=dict)
    checks: list[dict] = field(default_factory=list)   # applied to the whole conversation
    runs: int | None = None
    tags: list[str] = field(default_factory=list)
    description: str = ""


@dataclass
class Suite:
    name: str
    agent: dict[str, Any]
    runner: str
    cases: list[Case]
    runs: int = 1
    min_pass_rate: float = 1.0
    judge: dict[str, Any] = field(default_factory=dict)
    safety: dict[str, Any] = field(default_factory=dict)
    mock: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None


def _as_turns(raw: dict) -> list[Turn]:
    if "turns" in raw and "message" in raw:
        raise SpecError(f"case {raw.get('id')}: use either 'message' or 'turns', not both")
    if "message" in raw:
        return [Turn(message=str(raw["message"]), checks=list(raw.get("expect", []) or []))]
    turns = []
    for i, t in enumerate(raw.get("turns") or []):
        if isinstance(t, str):
            turns.append(Turn(message=t))
        elif isinstance(t, dict) and "message" in t:
            turns.append(Turn(message=str(t["message"]), checks=list(t.get("expect", []) or [])))
        else:
            raise SpecError(f"case {raw.get('id')}: turn {i + 1} needs a 'message'")
    if not turns:
        raise SpecError(f"case {raw.get('id')}: needs 'message' or 'turns'")
    return turns


def load_suite(path: str | Path) -> Suite:
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    for key in ("name", "agent", "runner", "cases"):
        if key not in data:
            raise SpecError(f"{p}: missing top-level '{key}'")
    runner = data["runner"]
    if runner not in ("mcp", "ui", "mock"):
        raise SpecError(f"{p}: runner must be mcp, ui or mock (got {runner!r})")

    cases: list[Case] = []
    seen: set[str] = set()
    for raw in data["cases"]:
        cid = str(raw.get("id") or "").strip()
        if not cid:
            raise SpecError(f"{p}: every case needs an 'id'")
        if cid in seen:
            raise SpecError(f"{p}: duplicate case id {cid!r}")
        seen.add(cid)
        turns = _as_turns(raw)
        if runner == "mcp" and len(turns) > 1:
            raise SpecError(
                f"case {cid}: the mcp runner is single-turn (Appian MCP agent calls keep no "
                "conversation memory). Use runner: ui for multi-turn cases."
            )
        cases.append(Case(
            id=cid,
            turns=turns,
            inputs=dict(raw.get("inputs") or {}),
            checks=list(raw.get("expect_conversation", []) or []),
            runs=raw.get("runs"),
            tags=list(raw.get("tags") or []),
            description=str(raw.get("description") or ""),
        ))

    return Suite(
        name=str(data["name"]),
        agent=dict(data["agent"]),
        runner=runner,
        cases=cases,
        runs=int(data.get("runs", 1)),
        min_pass_rate=float(data.get("min_pass_rate", 1.0)),
        judge=dict(data.get("judge") or {}),
        safety=dict(data.get("safety") or {}),
        mock=dict(data.get("mock") or {}),
        path=p,
    )


def load_config(path: str | Path | None) -> dict[str, Any]:
    """Environment config (URLs, selectors, tool argument templates). Secrets come from env vars."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise SpecError(f"config file not found: {p}")
    return expand_env(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
