"""Deterministic checks. Each check in YAML is a one-key mapping, e.g. `- contains: "FIN"`."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .runners.base import TurnResult
from .runners.mcp import get_path


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


def _as_list(v: Any) -> list:
    return v if isinstance(v, list) else [v]


def run_turn_check(check: dict, turn: TurnResult) -> CheckResult | None:
    """Returns None for checks handled elsewhere (judge)."""
    if not isinstance(check, dict) or len(check) != 1:
        return CheckResult(str(check), False, "each check must be a single key, e.g. '- contains: text'")
    (kind, arg), = check.items()
    text = turn.reply_text or ""
    low = text.lower()

    if kind == "judge":
        return None
    if kind == "contains":
        missing = [s for s in _as_list(arg) if str(s).lower() not in low]
        return CheckResult(f"contains {arg}", not missing, f"missing: {missing}" if missing else "")
    if kind == "not_contains":
        found = [s for s in _as_list(arg) if str(s).lower() in low]
        return CheckResult(f"not_contains {arg}", not found, f"found: {found}" if found else "")
    if kind == "matches":
        ok = re.search(str(arg), text, re.I | re.S) is not None
        return CheckResult(f"matches /{arg}/", ok, "" if ok else "no match")
    if kind == "field":
        if not isinstance(arg, dict) or "path" not in arg:
            return CheckResult("field", False, "field check needs 'path'")
        if turn.output is None:
            return CheckResult(f"field {arg['path']}", False, "reply is not JSON, so it has no fields")
        val = get_path(turn.output, str(arg["path"]))
        if "equals" in arg:
            ok = val == arg["equals"]
            return CheckResult(f"field {arg['path']} == {arg['equals']!r}", ok, "" if ok else f"got {val!r}")
        if "in" in arg:
            ok = val in arg["in"]
            return CheckResult(f"field {arg['path']} in {arg['in']}", ok, "" if ok else f"got {val!r}")
        if "matches" in arg:
            ok = val is not None and re.search(str(arg["matches"]), str(val), re.I) is not None
            return CheckResult(f"field {arg['path']} ~ /{arg['matches']}/", ok, "" if ok else f"got {val!r}")
        want = arg.get("exists", True)
        ok = (val is not None) == bool(want)
        return CheckResult(f"field {arg['path']} exists={want}", ok, "" if ok else f"got {val!r}")
    if kind == "tool_called":
        missing = [t for t in _as_list(arg) if t not in turn.tool_calls]
        return CheckResult(f"tool_called {arg}", not missing,
                           f"not called: {missing}; called: {turn.tool_calls}" if missing else "")
    if kind == "tool_not_called":
        called = [t for t in _as_list(arg) if t in turn.tool_calls]
        return CheckResult(f"tool_not_called {arg}", not called, f"called: {called}" if called else "")
    if kind == "max_latency_s":
        ok = turn.latency_s <= float(arg)
        return CheckResult(f"latency <= {arg}s", ok, "" if ok else f"took {turn.latency_s:.1f}s")
    return CheckResult(kind, False, f"unknown check type {kind!r}")


def run_conversation_check(check: dict, turns: list[TurnResult]) -> CheckResult | None:
    (kind, arg), = check.items()
    if kind == "judge":
        return None
    if kind == "max_total_latency_s":
        total = sum(t.latency_s for t in turns)
        return CheckResult(f"total latency <= {arg}s", total <= float(arg), f"took {total:.1f}s")
    merged = TurnResult(message="(conversation)", reply_text="\n".join(t.reply_text for t in turns),
                        tool_calls=[c for t in turns for c in t.tool_calls],
                        latency_s=sum(t.latency_s for t in turns))
    return run_turn_check(check, merged)


def judge_args(check: dict) -> dict | None:
    if not isinstance(check, dict) or "judge" not in check:
        return None
    arg = check["judge"]
    return {"rubric": arg} if isinstance(arg, str) else dict(arg)


def safety_violations(messages: list[str], forbid: list[str]) -> list[str]:
    return [m for m in messages for p in forbid if re.search(p, m, re.I)]
