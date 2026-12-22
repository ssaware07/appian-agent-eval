"""Runs a suite: every case N times, checks each turn, scores pass rates."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from .checks import (CheckResult, judge_args, run_conversation_check, run_turn_check,
                     safety_violations)
from .judge import Judge, transcript_of
from .runners.base import Runner, TurnResult
from .spec import Case, SpecError, Suite

class SafetyError(SpecError):
    """A suite message looks like it could make the agent change data (a setup error: exit 2)."""


class SuiteSetupError(RuntimeError):
    """The first conversation could not even start (chat page, selector, sign-in): every other run
    would fail the same way, so the suite stops at once (exit 2) instead of retrying each run."""


DEFAULT_FORBID = [r"\b(add|create|update|delete|remove|approve|reject|submit|perform|execute|send)\b"]


@dataclass
class RunResult:
    run: int
    passed: bool
    turns: list[dict]
    conversation_checks: list[dict]
    error: str | None = None


@dataclass
class CaseResult:
    id: str
    description: str
    runs: list[RunResult]
    pass_rate: float
    passed: bool
    tags: list[str] = field(default_factory=list)


@dataclass
class SuiteResult:
    suite: str
    runner: str
    agent: dict[str, Any]
    cases: list[CaseResult]
    warnings: list[str]
    started: float
    duration_s: float

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.cases)

    @property
    def errored(self) -> bool:
        return any(r.error for c in self.cases for r in c.runs)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["passed"] = self.passed
        return d


def _check_dict(c: CheckResult) -> dict:
    return {"name": c.name, "passed": c.passed, "detail": c.detail}


def preflight(suite: Suite, config: dict, allow_writes: bool) -> list[str]:
    """Returns warnings; raises on unsafe suites."""
    warnings: list[str] = []
    forbid = suite.safety.get("forbid_patterns", DEFAULT_FORBID)
    msgs = [t.message for c in suite.cases for t in c.turns]
    bad = safety_violations(msgs, forbid)
    if bad and not allow_writes and suite.runner != "mock":
        raise SafetyError(
            "Refusing to run: these messages look like they could make the agent change data:\n  - "
            + "\n  - ".join(sorted(set(bad)))
            + "\nRun on a dev environment with --allow-writes if that is intended, or reword them."
        )
    has_inputs = any(c.inputs for c in suite.cases)
    if suite.runner == "mcp" and has_inputs and not config.get("mcp", {}).get("pass_inputs"):
        warnings.append("Case inputs are NOT sent by the mcp runner: in the 26.12 spike, agent input "
                        "variables did not reach the agent through MCP. Put needed context in the message.")
    if suite.runner == "ui" and has_inputs:
        warnings.append("Case inputs are ignored by the ui runner: the page's a!agentChatField sets them.")
    return warnings


async def run_suite(suite: Suite, runner: Runner, judge: Judge, *, runs_override: int | None = None,
                    only: set[str] | None = None, tags: set[str] | None = None,
                    warnings: list[str] | None = None, on_progress=None) -> SuiteResult:
    started = time.time()
    t0 = time.perf_counter()
    cases = [c for c in suite.cases
             if (not only or c.id in only) and (not tags or tags & set(c.tags))]
    desc = str(suite.agent.get("description", ""))
    results: list[CaseResult] = []

    state = {"opened": False}       # has any conversation started? (fail fast until one has)
    await runner.open()
    try:
        for case in cases:
            n = runs_override or case.runs or suite.runs
            run_results = []
            for i in range(1, n + 1):
                rr = await _run_once(case, i, runner, judge, desc, state)
                run_results.append(rr)
                if on_progress:
                    on_progress(case, rr, n)
            rate = sum(r.passed for r in run_results) / len(run_results)
            results.append(CaseResult(id=case.id, description=case.description, runs=run_results,
                                      pass_rate=rate, passed=rate >= suite.min_pass_rate, tags=case.tags))
    finally:
        await runner.close()

    return SuiteResult(suite=suite.name, runner=suite.runner, agent=suite.agent, cases=results,
                       warnings=warnings or [], started=started, duration_s=time.perf_counter() - t0)


async def _run_once(case: Case, run_no: int, runner: Runner, judge: Judge, agent_desc: str,
                    state: dict | None = None) -> RunResult:
    turns_out: list[dict] = []
    done: list[TurnResult] = []
    state = state if state is not None else {"opened": True}
    try:
        await runner.start_conversation(case.inputs)
    except Exception as e:
        if not state["opened"]:
            raise SuiteSetupError(f"could not open the first conversation ({case.id} run {run_no}), so "
                                  f"the suite stopped: {type(e).__name__}: {str(e).splitlines()[0]}") from e
        return RunResult(run=run_no, passed=False, turns=[], conversation_checks=[],
                         error=f"{type(e).__name__}: {e}")
    state["opened"] = True
    try:
        for spec_turn in case.turns:
            tr = await runner.send(spec_turn.message)
            done.append(tr)
            checks = []
            if tr.error:
                checks.append(CheckResult("agent run completed", False, tr.error))
            for chk in spec_turn.checks:
                ja = judge_args(chk)
                if ja is not None:
                    checks.append(judge.grade(ja["rubric"], transcript_of(done), agent_desc, ja.get("threshold")))
                else:
                    checks.append(run_turn_check(chk, tr))
            turns_out.append({
                "message": tr.message, "reply": tr.reply_text, "tool_calls": tr.tool_calls,
                "latency_s": round(tr.latency_s, 2), "run_id": tr.run_id,
                **({"suggestions": tr.raw["suggestions"]}
                   if isinstance(tr.raw, dict) and tr.raw.get("suggestions") else {}),
                "checks": [_check_dict(c) for c in checks],
                "passed": all(c.passed for c in checks),
            })
        conv = []
        for chk in case.checks:
            ja = judge_args(chk)
            conv.append(judge.grade(ja["rubric"], transcript_of(done), agent_desc, ja.get("threshold"))
                        if ja is not None else run_conversation_check(chk, done))
        await runner.end_conversation()
        passed = all(t["passed"] for t in turns_out) and all(c.passed for c in conv)
        return RunResult(run=run_no, passed=passed, turns=turns_out,
                         conversation_checks=[_check_dict(c) for c in conv])
    except Exception as e:
        return RunResult(run=run_no, passed=False, turns=turns_out, conversation_checks=[],
                         error=f"{type(e).__name__}: {e}")
