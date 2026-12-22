"""appian-agent-eval command line."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

import typer

from . import __version__
from .engine import SuiteSetupError, preflight, run_suite
from .judge import Judge
from .report import write_all
from .spec import SpecError, load_config, load_suite

app = typer.Typer(add_completion=False, help="Automated testing for Appian AI agents.")


def _make_runner(suite, config):
    if suite.runner == "mcp":
        from .runners.mcp import McpRunner
        return McpRunner(suite.agent, config)
    if suite.runner == "ui":
        from .runners.ui import UiRunner
        return UiRunner(suite.agent, config)
    from .runners.mock import MockRunner
    return MockRunner(suite.agent, {**config, "_suite_mock": suite.mock})


@app.command()
def run(
    suite_file: Path = typer.Argument(..., help="YAML test suite"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Environment config (config.yaml)"),
    out: Path = typer.Option(Path("eval-results"), "--out", "-o", help="Report folder"),
    runs: Optional[int] = typer.Option(None, help="Override runs per case"),
    case: list[str] = typer.Option([], "--case", help="Only these case ids (repeatable)"),
    tag: list[str] = typer.Option([], "--tag", help="Only cases with these tags (repeatable)"),
    no_judge: bool = typer.Option(False, "--no-judge", help="Skip LLM judge checks (they pass as skipped)"),
    allow_writes: bool = typer.Option(False, "--allow-writes",
                                      help="Allow messages that may make the agent change data (dev only)"),
):
    """Run a suite. Exit code: 0 all passed, 1 some failed, 2 setup error."""
    try:
        suite = load_suite(suite_file)
        # Only the sections this run needs, so e.g. a ui run does not require the MCP key.
        cfg = load_config(config, sections=[suite.runner, "judge"])
        selected = [c for c in suite.cases
                    if (not case or c.id in case) and (not tag or set(tag) & set(c.tags))]
        unknown = sorted(set(case) - {c.id for c in suite.cases})
        if unknown:
            raise SpecError(f"no case with id {', '.join(unknown)} in {suite_file}")
        if not selected:
            raise SpecError("no cases match --case/--tag, so nothing would be tested")
        warnings = preflight(suite, cfg, allow_writes)
    except SpecError as e:
        typer.secho(f"Setup error: {e}", fg="red", err=True)
        raise typer.Exit(2)
    for w in warnings:
        typer.secho(f"warning: {w}", fg="yellow", err=True)

    judge_cfg = {**cfg.get("judge", {}), **suite.judge}
    if no_judge:
        judge_cfg["enabled"] = False

    def progress(c, r, n):
        mark = typer.style("PASS", fg="green") if r.passed else typer.style("FAIL", fg="red")
        typer.echo(f"  {mark} {c.id} run {r.run}/{n}" + (f"  ({r.error})" if r.error else ""))

    typer.echo(f"{suite.name}: {len(suite.cases)} cases, runner={suite.runner}")
    try:
        res = asyncio.run(run_suite(suite, _make_runner(suite, cfg), Judge(judge_cfg),
                                    runs_override=runs, only=set(case) or None, tags=set(tag) or None,
                                    warnings=warnings, on_progress=progress))
    except SuiteSetupError as e:
        typer.secho(f"Setup error: {e}", fg="red", err=True)
        raise typer.Exit(2)
    except Exception as e:
        typer.secho(f"Setup error: {type(e).__name__}: {e}", fg="red", err=True)
        raise typer.Exit(2)

    paths = write_all(res, out)
    ok = sum(c.passed for c in res.cases)
    colour = "green" if res.passed else "red"
    typer.secho(f"\n{'PASSED' if res.passed else 'FAILED'}: {ok}/{len(res.cases)} cases passed "
                f"in {res.duration_s:.0f}s", fg=colour, bold=True)
    for c in res.cases:
        if not c.passed:
            typer.secho(f"  - {c.id} ({c.pass_rate:.0%} of runs)", fg="red")
    typer.echo(f"Report: {paths['html']}\nJUnit:  {paths['junit']}")
    errors = [(c.id, r.run, r.error) for c in res.cases for r in c.runs if r.error]
    if errors:
        # The run could not be carried out (page/selector, sign-in, network, timeout): a setup
        # problem, not a verdict on the agent. Exit 2 so CI does not report it as an agent failure.
        typer.secho(f"Setup error: {len(errors)} run(s) could not complete, e.g. "
                    f"{errors[0][0]} run {errors[0][1]}: {errors[0][2].splitlines()[0]}", fg="red", err=True)
        raise typer.Exit(2)
    raise typer.Exit(0 if res.passed else 1)


@app.command()
def validate(suite_file: Path):
    """Check a suite file without running it."""
    try:
        s = load_suite(suite_file)
    except SpecError as e:
        typer.secho(f"Invalid: {e}", fg="red")
        raise typer.Exit(2)
    turns = sum(len(c.turns) for c in s.cases)
    typer.secho(f"OK: {s.name}, {len(s.cases)} cases, {turns} turns, runner={s.runner}", fg="green")


@app.command()
def discover(
    config: Path = typer.Option(..., "--config", "-c"),
    search: Optional[str] = typer.Option(None, help="Also call appian_search_tools with this keyword"),
):
    """Connect to the Appian MCP Server and print tool schemas, to fill config.yaml correctly."""
    from .runners.mcp import McpClient

    async def go():
        cfg = load_config(config, sections=["mcp"]).get("mcp") or {}
        if "url" not in cfg or "api_key" not in cfg:
            raise SpecError("config.yaml mcp section needs url and api_key")
        client = McpClient(cfg["url"], {"Authorization": f"Bearer {cfg['api_key']}"})
        try:
            await client.initialize()
            for t in await client.list_tools():
                typer.secho(f"\n== {t['name']}", fg="cyan", bold=True)
                typer.echo(t.get("description", ""))
                typer.echo(json.dumps(t.get("inputSchema", {}), indent=2))
            if search:
                typer.secho(f"\n== appian_search_tools({search!r})", fg="cyan", bold=True)
                res = await client.call_tool("appian_search_tools", {"query": search})
                typer.echo(json.dumps(res, indent=2, default=str))
        finally:
            await client.close()
    from .runners.mcp import McpError
    try:
        asyncio.run(go())
    except (SpecError, McpError) as e:
        typer.secho(f"Setup error: {e}", fg="red", err=True)
        raise typer.Exit(2)


@app.command()
def login(config: Path = typer.Option(..., "--config", "-c")):
    """Open a browser, sign in yourself; the session is saved once the chat page shows (no Enter needed)."""
    from .runners.ui import UiError, interactive_login
    try:
        path = asyncio.run(interactive_login(load_config(config, sections=["ui"]), on_wait=typer.echo))
    except (UiError, SpecError) as e:
        typer.secho(f"Login failed: {e}", fg="red", err=True)
        raise typer.Exit(2)
    typer.secho(f"Saved sign-in to {path}. Keep this file out of git.", fg="green")


@app.command()
def generate(
    name: str = typer.Option(..., help="Agent name"),
    description_file: Path = typer.Option(..., help="Text file with the agent's description/instructions"),
    tools: list[str] = typer.Option([], "--tool", help="Agent tool names (repeatable)"),
    runner: str = typer.Option("ui", help="mcp or ui"),
    count: int = typer.Option(12, help="How many cases to draft"),
    out: Path = typer.Option(Path("generated-cases.yaml")),
    config: Optional[Path] = typer.Option(None, "--config", "-c",
                                          help="Use the judge section (provider, model, AWS region/profile)"),
    model: Optional[str] = typer.Option(None, help="Override judge.model"),
):
    """Draft test cases with an LLM. Review them before adding to a suite."""
    from .generate import draft_cases
    try:
        settings = load_config(config, sections=["judge"]).get("judge", {}) if config else {}
        try:
            description = description_file.read_text(encoding="utf-8")
        except OSError as e:
            raise SpecError(f"cannot read --description-file {description_file}: {e.strerror or e}") from e
        text, problems = draft_cases(name, description, tools, runner, count, model=model, settings=settings)
    except (SpecError, RuntimeError) as e:
        typer.secho(f"Setup error: {e}", fg="red", err=True)
        raise typer.Exit(2)
    out.write_text(text + "\n", encoding="utf-8")
    for p in problems:
        typer.secho(f"warning: {p}", fg="yellow", err=True)
    typer.secho(f"Drafted cases in {out}. Review and edit before use.", fg="green")


@app.command()
def version():
    typer.echo(__version__)


if __name__ == "__main__":
    sys.exit(app())
