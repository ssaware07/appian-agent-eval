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


TURN_CHECKS = ("contains", "not_contains", "matches", "field", "tool_called", "tool_not_called",
               "max_latency_s", "judge")
CONVERSATION_CHECKS = TURN_CHECKS + ("max_total_latency_s",)


def check_problems(checks: Any, where: str, allowed: tuple[str, ...] = TURN_CHECKS) -> list[str]:
    """Problems with a list of checks, found before any agent is called."""
    if checks is None:
        return []
    if not isinstance(checks, list):
        return [f"{where}: 'expect' must be a list of checks, e.g. '- contains: text' "
                f"(got a {type(checks).__name__})"]
    out = []
    for i, chk in enumerate(checks, 1):
        if not isinstance(chk, dict) or len(chk) != 1:
            out.append(f"{where}: check {i} must be a single key, e.g. '- contains: text' (got {chk!r})")
            continue
        (kind, arg), = chk.items()
        if kind not in allowed:
            out.append(f"{where}: check {i}: unknown check type {kind!r} "
                       f"(use one of: {', '.join(allowed)})")
        elif kind == "field" and not (isinstance(arg, dict) and "path" in arg):
            out.append(f"{where}: check {i}: field check needs 'path', e.g. field: {{path: action, equals: x}}")
        elif kind == "judge" and not (isinstance(arg, str) or (isinstance(arg, dict) and "rubric" in arg)):
            out.append(f"{where}: check {i}: judge needs a rubric (text, or a mapping with 'rubric')")
        elif kind in ("max_latency_s", "max_total_latency_s"):
            try:
                float(arg)
            except (TypeError, ValueError):
                out.append(f"{where}: check {i}: {kind} needs a number of seconds (got {arg!r})")
    return out


def _checks(raw: Any, where: str, allowed: tuple[str, ...] = TURN_CHECKS) -> list[dict]:
    problems = check_problems(raw, where, allowed)
    if problems:
        raise SpecError("\n".join(problems))
    return list(raw or [])


def _as_turns(raw: dict) -> list[Turn]:
    cid = raw.get("id")
    if "turns" in raw and "message" in raw:
        raise SpecError(f"case {cid}: use either 'message' or 'turns', not both")
    if "message" in raw:
        return [Turn(message=str(raw["message"]), checks=_checks(raw.get("expect"), f"case {cid}"))]
    turns = []
    for i, t in enumerate(raw.get("turns") or []):
        if isinstance(t, str):
            turns.append(Turn(message=t))
        elif isinstance(t, dict) and "message" in t:
            turns.append(Turn(message=str(t["message"]),
                              checks=_checks(t.get("expect"), f"case {cid} turn {i + 1}")))
        else:
            raise SpecError(f"case {cid}: turn {i + 1} needs a 'message'")
    if not turns:
        raise SpecError(f"case {cid}: needs 'message' or 'turns'")
    return turns


def load_suite(path: str | Path) -> Suite:
    p = Path(path)
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except OSError as e:
        raise SpecError(f"cannot read suite file {p}: {e.strerror or e}") from e
    except yaml.YAMLError as e:
        raise SpecError(f"{p}: invalid YAML: {e}") from e
    if not isinstance(data, dict):
        raise SpecError(f"{p}: a suite must be a YAML mapping with name, agent, runner and cases")
    for key in ("name", "agent", "runner", "cases"):
        if key not in data:
            raise SpecError(f"{p}: missing top-level '{key}'")
    runner = data["runner"]
    if runner not in ("mcp", "ui", "mock"):
        raise SpecError(f"{p}: runner must be mcp, ui or mock (got {runner!r})")
    if not isinstance(data["cases"], list) or not data["cases"]:
        raise SpecError(f"{p}: 'cases' must be a non-empty list")

    cases: list[Case] = []
    seen: set[str] = set()
    for raw in data["cases"]:
        if not isinstance(raw, dict):
            raise SpecError(f"{p}: every case must be a mapping with an 'id' (got {raw!r})")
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
            checks=_checks(raw.get("expect_conversation"), f"case {cid} expect_conversation",
                           CONVERSATION_CHECKS),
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


def load_config(path: str | Path | None, sections: list[str] | None = None) -> dict[str, Any]:
    """Environment config (URLs, selectors, tool argument templates). Secrets come from env vars.

    sections: expand ${VAR} only in these top-level sections (others are dropped), so a ui run
    or `generate` does not need the MCP key. None = all sections."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise SpecError(f"config file not found: {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise SpecError(f"{p}: invalid YAML: {e}") from e
    if not isinstance(data, dict):
        raise SpecError(f"{p}: config must be a YAML mapping")
    if sections is not None:
        data = {k: v for k, v in data.items() if k in sections}
    return expand_env(data)
