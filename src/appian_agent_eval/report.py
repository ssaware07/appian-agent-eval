"""Reports: JSON (full detail), JUnit XML (for CI), HTML (for people)."""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET

from .engine import SuiteResult


def write_json(res: SuiteResult, path: Path) -> None:
    path.write_text(json.dumps(res.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _failures(run) -> list[str]:
    out = []
    if run.error:
        out.append(f"error: {run.error}")
    for i, t in enumerate(run.turns, 1):
        out += [f"turn {i}: {c['name']} -> {c['detail']}" for c in t["checks"] if not c["passed"]]
    out += [f"conversation: {c['name']} -> {c['detail']}" for c in run.conversation_checks if not c["passed"]]
    return out


def write_junit(res: SuiteResult, path: Path) -> None:
    failures = sum(not c.passed for c in res.cases)
    errors = sum(1 for c in res.cases if any(r.error for r in c.runs) and not c.passed)
    suite = ET.Element("testsuite", name=res.suite, tests=str(len(res.cases)),
                       failures=str(failures - errors), errors=str(errors), time=f"{res.duration_s:.2f}")
    for c in res.cases:
        t = sum(turn["latency_s"] for r in c.runs for turn in r.turns)
        tc = ET.SubElement(suite, "testcase", classname=res.suite, name=c.id, time=f"{t:.2f}")
        if not c.passed:
            lines = [f"pass rate {c.pass_rate:.0%}"]
            for r in c.runs:
                lines += [f"run {r.run}: {f}" for f in _failures(r)]
            tag = "error" if any(r.error for r in c.runs) else "failure"
            el = ET.SubElement(tc, tag, message=f"{c.id}: pass rate {c.pass_rate:.0%}")
            el.text = "\n".join(lines)
    ET.ElementTree(suite).write(path, encoding="utf-8", xml_declaration=True)


def write_html(res: SuiteResult, path: Path) -> None:
    e = html.escape
    passed = sum(c.passed for c in res.cases)
    when = datetime.fromtimestamp(res.started, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    rows = []
    for c in res.cases:
        runs_html = []
        for r in c.runs:
            turns = []
            for i, t in enumerate(r.turns, 1):
                checks = "".join(
                    f"<li class='{'ok' if k['passed'] else 'bad'}'>{'PASS' if k['passed'] else 'FAIL'} "
                    f"{e(k['name'])}{(' - ' + e(k['detail'])) if k['detail'] else ''}</li>" for k in t["checks"])
                tools = ", ".join(t["tool_calls"]) or "none seen"
                turns.append(
                    f"<div class='turn'><div class='msg'><b>User:</b> {e(t['message'])}</div>"
                    f"<pre>{e(t['reply'] or '(empty reply)')}</pre>"
                    f"<div class='meta'>{t['latency_s']}s · tools: {e(tools)} · run {e(str(t['run_id']))}</div>"
                    f"<ul>{checks}</ul></div>")
            conv = "".join(
                f"<li class='{'ok' if k['passed'] else 'bad'}'>{'PASS' if k['passed'] else 'FAIL'} "
                f"{e(k['name'])} - {e(k['detail'])}</li>" for k in r.conversation_checks)
            err = f"<p class='bad'>Error: {e(r.error)}</p>" if r.error else ""
            runs_html.append(f"<details><summary class='{'ok' if r.passed else 'bad'}'>Run {r.run}: {'PASS' if r.passed else 'FAIL'}</summary>"
                             f"{err}{''.join(turns)}{f'<ul>{conv}</ul>' if conv else ''}</details>")
        rows.append(
            f"<section class='case {'cpass' if c.passed else 'cfail'}'><h3 class='{'ok' if c.passed else 'bad'}'>{'PASS' if c.passed else 'FAIL'} · "
            f"{e(c.id)} <small>{c.pass_rate:.0%} of {len(c.runs)} runs</small></h3>"
            f"<p>{e(c.description)}</p>{''.join(runs_html)}</section>")
    warn = "".join(f"<p class='warn'>{e(w)}</p>" for w in res.warnings)
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{e(res.suite)} - agent eval</title>
<style>
body{{font:14px/1.5 system-ui,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#1f2933}}
h1{{margin:0}} .sum{{font-size:18px;margin:8px 0 20px}} .case{{border:1px solid #d9dee5;border-radius:8px;
padding:8px 16px;margin:12px 0}} .case.cfail{{border-left:5px solid #c0392b}} .case.cpass{{border-left:5px solid #1e8e3e}}
.ok{{color:#1e8e3e}} .bad{{color:#c0392b}} .warn{{background:#fff7e0;padding:8px 12px;border-radius:6px}}
pre{{background:#f5f7fa;padding:8px;border-radius:6px;white-space:pre-wrap;word-break:break-word;color:#1f2933}}
.turn{{margin:10px 0 14px}} .meta{{color:#6b7785;font-size:12px}} li{{list-style:none;margin-left:-24px}}
summary{{cursor:pointer;font-weight:600}} small{{color:#6b7785;font-weight:400}}
</style></head><body>
<h1>{e(res.suite)}</h1>
<div class="sum"><b class="{'ok' if res.passed else 'bad'}">{'PASSED' if res.passed else 'FAILED'}</b> ·
{passed}/{len(res.cases)} cases · runner: {e(res.runner)} · agent: {e(str(res.agent.get('name', '')))} ·
{when} · {res.duration_s:.0f}s</div>{warn}{''.join(rows)}</body></html>"""
    path.write_text(doc, encoding="utf-8")


def write_all(res: SuiteResult, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"json": out_dir / "results.json", "junit": out_dir / "junit.xml", "html": out_dir / "report.html"}
    write_json(res, paths["json"])
    write_junit(res, paths["junit"])
    write_html(res, paths["html"])
    return paths
