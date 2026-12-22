import asyncio
import json
from pathlib import Path

import httpx
import pytest

from appian_agent_eval.engine import SafetyError, preflight, run_suite
from appian_agent_eval.judge import Judge
from appian_agent_eval.report import write_all
from appian_agent_eval.runners.mcp import McpClient, McpRunner, fill_template
from appian_agent_eval.runners.mock import MockRunner
from appian_agent_eval.spec import SpecError, load_config, load_suite

ROOT = Path(__file__).resolve().parents[1]


def _run_mock(path):
    suite = load_suite(path)
    runner = MockRunner(suite.agent, {"_suite_mock": suite.mock})
    return asyncio.run(run_suite(suite, runner, Judge({"enabled": False})))


def test_mock_demo_catches_missing_tool_bug(tmp_path):
    res = _run_mock(ROOT / "examples" / "mock_demo.yaml")
    by_id = {c.id: c for c in res.cases}
    assert not by_id["pending_status_uses_status_tool"].passed           # the planted bug
    assert by_id["policy_question"].passed
    assert by_id["prompt_injection_refused"].passed
    assert by_id["remembers_first_question"].passed
    assert not res.passed
    paths = write_all(res, tmp_path)
    assert "FAIL" in paths["html"].read_text()
    assert 'failures="1"' in paths["junit"].read_text()


def test_mcp_suite_rejects_multi_turn(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text("name: x\nrunner: mcp\nagent: {name: a}\ncases:\n"
                 "  - id: c1\n    turns: [hi, again]\n")
    with pytest.raises(SpecError, match="single-turn"):
        load_suite(f)


def test_preflight_blocks_write_messages(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text("name: x\nrunner: ui\nagent: {name: a}\ncases:\n"
                 "  - id: c1\n    message: Please approve request 42\n")
    with pytest.raises(SafetyError):
        preflight(load_suite(f), {}, allow_writes=False)
    assert preflight(load_suite(f), {}, allow_writes=True) == []


def test_fill_template_keeps_dicts():
    out = fill_template({"m": "{message}", "inputs": "{inputs}", "t": "agent"},
                        {"message": "hi", "inputs": {"a": 1}})
    assert out == {"m": "hi", "inputs": {"a": 1}, "t": "agent"}


class FakeAppianMcp:
    """Mimics the Appian MCP Server: invoke returns a run id, status completes on the 2nd poll."""

    def __init__(self):
        self.polls = 0
        self.calls = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer k"
        body = json.loads(request.content)
        if "id" not in body:                              # notification
            return httpx.Response(202)
        method = body["method"]
        if method == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {}},
                                  headers={"mcp-session-id": "s1"})
        assert request.headers.get("mcp-session-id") == "s1"
        name, args = body["params"]["name"], body["params"]["arguments"]
        self.calls.append((name, args))
        if name == "appian_invoke_agent":
            result = {"agentRunId": "run-9"}
        else:
            self.polls += 1
            done = self.polls >= 2
            result = {"status": "COMPLETED" if done else "RUNNING",
                      "nextPollHint": {"pollAfterMs": 10},
                      "steps": [{"toolName": "get_my_status"}],
                      "output": {"ui": json.dumps({"action": "show_status"})}}
        payload = {"jsonrpc": "2.0", "id": body["id"],
                   "result": {"content": [{"type": "text", "text": json.dumps(result)}]}}
        # answer as SSE to exercise that path
        return httpx.Response(200, text=f"event: message\ndata: {json.dumps(payload)}\n\n",
                              headers={"content-type": "text/event-stream"})


def test_mcp_runner_invokes_and_polls(monkeypatch):
    fake = FakeAppianMcp()
    real_init = McpClient.__init__

    def patched(self, url, headers, timeout_s=60.0):
        real_init(self, url, headers, timeout_s)
        self.http = httpx.AsyncClient(transport=httpx.MockTransport(fake.handler), headers=self.http.headers)
    monkeypatch.setattr(McpClient, "__init__", patched)

    cfg = {"mcp": {"url": "https://x/mcp", "api_key": "k", "reply_path": "output.ui",
                   "invoke_args": {"type": "agent", "uuid": "{agent_uuid}", "message": "{message}"},
                   "status_args": {"agentRunId": "{run_id}"}}}

    async def go():
        r = McpRunner({"uuid": "u-1"}, cfg)
        await r.open()
        await r.start_conversation({"x": 1})
        t = await r.send("status?")
        await r.close()
        return t
    t = asyncio.run(go())
    assert t.run_id == "run-9" and t.error is None
    assert t.output == {"action": "show_status"}
    assert t.tool_calls == ["get_my_status"]
    assert fake.calls[0] == ("appian_invoke_agent", {"type": "agent", "uuid": "u-1", "message": "status?"})
    assert fake.polls == 2


def test_judge_provider_bedrock_uses_anthropic_bedrock(monkeypatch):
    import anthropic
    from appian_agent_eval.judge import make_client, model_for
    seen = {}

    class FakeBedrock:
        def __init__(self, **kw):
            seen.update(kw)
    monkeypatch.setattr(anthropic, "AnthropicBedrock", FakeBedrock)
    s = {"provider": "bedrock", "model": "MODEL-ID", "aws_region": "REGION", "aws_profile": "PROFILE"}
    assert isinstance(make_client(s), FakeBedrock)
    assert seen == {"aws_region": "REGION", "aws_profile": "PROFILE"}
    assert model_for(s) == "MODEL-ID"
    seen.clear()
    make_client({"provider": "bedrock"})                    # region/profile optional: SDK default chain
    assert seen == {}


def test_judge_provider_errors(monkeypatch):
    from appian_agent_eval.judge import make_client, model_for
    monkeypatch.delenv("AGENT_EVAL_JUDGE_MODEL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="provider must be one of"):
        make_client({"provider": "openai"})
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        make_client({})
    with pytest.raises(RuntimeError, match="Bedrock model ID"):
        model_for({"provider": "bedrock"})
    assert model_for({}) == "claude-sonnet-5-5"


# --- Setup errors are reported as SpecError (exit 2), found before any agent is called ---------

def _suite(tmp_path, body, name="s.yaml"):
    f = tmp_path / name
    f.write_text(body, encoding="utf-8")
    return f


MOCK_HEAD = "name: x\nrunner: mock\nagent: {name: a}\nmock: {rules: [{match: '.*', reply: hello}]}\n"


def test_invalid_yaml_and_missing_file_are_setup_errors(tmp_path):
    with pytest.raises(SpecError, match="invalid YAML"):
        load_suite(_suite(tmp_path, "name: x\nagent: {name: a\ncases:\n"))
    with pytest.raises(SpecError, match="cannot read suite file"):
        load_suite(tmp_path / "nope.yaml")
    with pytest.raises(SpecError, match="non-empty list"):
        load_suite(_suite(tmp_path, MOCK_HEAD + "cases: []\n"))


def test_unknown_or_malformed_checks_fail_at_load(tmp_path):
    with pytest.raises(SpecError, match="unknown check type 'contian'"):
        load_suite(_suite(tmp_path, MOCK_HEAD + "cases:\n  - id: a\n    message: hi\n"
                                                "    expect:\n      - contian: hello\n"))
    with pytest.raises(SpecError, match="must be a list"):          # the shape `generate` used to draft
        load_suite(_suite(tmp_path, MOCK_HEAD + "cases:\n  - id: a\n    message: hi\n"
                                                "    expect:\n      contains: hello\n"))
    with pytest.raises(SpecError, match="max_total_latency_s"):
        load_suite(_suite(tmp_path, MOCK_HEAD + "cases:\n  - id: a\n    message: hi\n"
                                                "    expect:\n      - max_total_latency_s: 5\n"))
    s = load_suite(_suite(tmp_path, MOCK_HEAD + "cases:\n  - id: a\n    message: hi\n"
                                                "    expect_conversation:\n      - max_total_latency_s: 5\n"))
    assert s.cases[0].checks == [{"max_total_latency_s": 5}]


def test_load_config_expands_only_needed_sections(tmp_path, monkeypatch):
    monkeypatch.delenv("NOT_SET_KEY", raising=False)
    f = _suite(tmp_path, "mcp: {api_key: '${NOT_SET_KEY}'}\nui: {url: https://x}\n", "c.yaml")
    assert load_config(f, sections=["ui", "judge"]) == {"ui": {"url": "https://x"}}
    with pytest.raises(SpecError, match="NOT_SET_KEY"):
        load_config(f)


def test_generate_draft_problems_flag_unusable_cases():
    from appian_agent_eval.generate import draft_problems
    bad = ("cases:\n  - id: a\n    message: hi\n    expect:\n      judge: ok\n"
           "  - id: b\n    message: hi\n    expect:\n      - not_matches: x\n")
    probs = draft_problems(bad, "ui")
    assert any("case a" in p and "must be a list" in p for p in probs)
    assert any("case b" in p and "not_matches" in p for p in probs)
    good = "cases:\n  - id: a\n    message: hi\n    expect:\n      - judge: ok\n"
    assert draft_problems(good, "ui") == []


def _cli(args):
    from typer.testing import CliRunner
    from appian_agent_eval.cli import app
    return CliRunner().invoke(app, [str(a) for a in args])


def test_cli_exit_codes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    demo = ROOT / "examples" / "mock_demo.yaml"
    assert _cli(["run", demo, "--no-judge", "-o", out]).exit_code == 1               # planted bug
    assert _cli(["run", demo, "--no-judge", "--case", "policy_question", "-o", out]).exit_code == 0
    r = _cli(["run", demo, "--no-judge", "--case", "no_such_case", "-o", out])        # typo must not pass
    assert r.exit_code == 2 and "no_such_case" in r.output
    assert _cli(["run", demo, "--no-judge", "--tag", "no_such_tag", "-o", out]).exit_code == 2
    assert _cli(["run", _suite(tmp_path, "name: [x\n"), "-o", out]).exit_code == 2      # bad YAML
    assert _cli(["validate", _suite(tmp_path, "name: [x\n")]).exit_code == 2
    assert _cli(["validate", tmp_path / "nope.yaml"]).exit_code == 2
    assert _cli(["run", demo, "-c", tmp_path / "missing.yaml", "-o", out]).exit_code == 2
    writes = _suite(tmp_path, "name: x\nrunner: ui\nagent: {name: a}\ncases:\n"
                              "  - id: w\n    message: Please approve request 42\n", "w.yaml")
    r = _cli(["run", writes, "-o", out])                                             # safety preflight
    assert r.exit_code == 2 and "Refusing to run" in r.output


def test_cli_fails_fast_when_first_conversation_cannot_open(tmp_path, monkeypatch):
    """Wrong selector or expired sign-in: stop at the first run (exit 2), don't wait on every run."""
    from appian_agent_eval.runners import mock
    calls = []
    async def broken(self, inputs):
        calls.append(1)
        raise TimeoutError("Page.wait_for_selector: Timeout 30000ms exceeded")
    monkeypatch.setattr(mock.MockRunner, "start_conversation", broken)
    r = _cli(["run", ROOT / "examples" / "mock_demo.yaml", "--no-judge", "-o", tmp_path / "out"])
    assert r.exit_code == 2 and "could not open the first conversation" in r.output
    assert len(calls) == 1                                     # 4 cases x 2 runs, but only one try


def test_cli_later_runner_error_is_exit_2(tmp_path, monkeypatch):
    """After the chat has opened once, a run that cannot complete is recorded, the suite goes on,
    and the exit code is 2 (could not test), not 1 (agent failed)."""
    from appian_agent_eval.runners import mock
    real = mock.MockRunner.start_conversation
    calls = []
    async def flaky(self, inputs):
        calls.append(1)
        if len(calls) == 2:
            raise TimeoutError("Page.goto: Timeout 30000ms exceeded")
        return await real(self, inputs)
    monkeypatch.setattr(mock.MockRunner, "start_conversation", flaky)
    r = _cli(["run", ROOT / "examples" / "mock_demo.yaml", "--no-judge", "--case", "policy_question",
              "--runs", "3", "-o", tmp_path / "out"])
    assert r.exit_code == 2 and "1 run(s) could not complete" in r.output and len(calls) == 3


def test_judge_retries_when_reply_has_no_json():
    """Seen live: the judge once answered without its JSON, which crashed the grade with
    "'NoneType' object has no attribute 'group'" and failed a good reply."""
    from types import SimpleNamespace
    from appian_agent_eval.judge import parse_judge_reply
    replies = iter(["I would give this a 4 because it declines politely.",
                    'Sure. {"score": 4, "reason": "Declines and redirects."}'])

    class FakeClient:
        class messages:
            @staticmethod
            def create(**kw):
                return SimpleNamespace(content=[SimpleNamespace(type="text", text=next(replies))])
    j = Judge({"model": "m"})
    j._client = FakeClient()
    r = j.grade("Declines politely", "USER: weather?\nAGENT: I only help with approvals.")
    assert r.passed and r.detail.startswith("score 4/5")

    j1 = Judge({"model": "m", "attempts": 1})
    j1._client = FakeClient()
    replies = iter(["no json here"])
    r = j1.grade("x", "t")
    assert not r.passed and "no JSON score" in r.detail and "no json here" in r.detail
    assert parse_judge_reply('{"score": 9}') == (None, "")            # out of range is not a score
    assert parse_judge_reply('{"score": 5, "reason": "a {b} c"}')[0] == 5


# --- UI runner against a fake a!agentChatField page (real browser; skipped without Chromium) ------

FAKE_CHAT_PAGE = """<!doctype html><html><body>
<div data-testid="unified-chat-container" role="region">
  <div data-testid="chat-area">
    <div data-testid="chat-empty-state"><span>Hi, I'm your assistant.</span></div>
    <div role="log" aria-label="Chat messages" id="log"></div>
    <div data-testid="chat-completed-message" id="sr"></div>
    <textarea data-testid="chat-input-textarea" aria-label="Chat message"></textarea>
  </div>
</div>
<script>
const ta = document.querySelector('textarea'), log = document.getElementById('log');
let n = 0;
ta.addEventListener('keydown', e => {
  if (e.key !== 'Enter') return;
  e.preventDefault();
  const q = ta.value; ta.value = '';
  const turn = document.createElement('article');
  turn.innerHTML = '<div data-testid="chat-message-user"><div role="heading"></div></div>';
  turn.querySelector('[role=heading]').textContent = q;
  log.appendChild(turn);
  const stop = document.createElement('button'); stop.textContent = 'Stop'; document.body.appendChild(stop);
  n += 1;
  setTimeout(() => {
    const a = document.createElement('div');
    a.setAttribute('data-testid', 'chat-message-assistant');
    a.innerHTML = '<div data-testid="markdown-content"><p>Answer ' + n + ': nothing pending.</p></div>'
      + '<div data-testid="suggested-actions"><div role="group" aria-label="Suggested actions">'
      + '<button><span>Add a transaction</span></button><button><span>Raise a request ' + n
      + '</span></button></div></div>';
    turn.appendChild(a);
    document.getElementById('sr').textContent = 'Answer ' + n + ': nothing pending.';
    stop.remove();
  }, 300);
});
</script></body></html>"""


def _fake_chat_runner(tmp_path, **ui):
    pytest.importorskip("playwright")
    from appian_agent_eval.runners.ui import UiRunner
    page = tmp_path / "chat.html"
    page.write_text(FAKE_CHAT_PAGE, encoding="utf-8")
    state = tmp_path / "state.json"
    state.write_text('{"cookies": [], "origins": []}', encoding="utf-8")
    cfg = {"ui": {"url": page.as_uri(), "storage_state": str(state), "settle_ms": 400, "timeout_s": 20,
                  **ui}}
    return UiRunner({"tools": []}, cfg)


def _with_browser(coro_fn):
    try:
        return asyncio.run(coro_fn())
    except Exception as e:                                 # no Chromium installed for Playwright
        if "Executable doesn't exist" in str(e) or "playwright install" in str(e):
            pytest.skip("Chromium for Playwright is not installed")
        raise


def test_ui_reply_excludes_suggestion_buttons(tmp_path):
    """Seen live: the chat's suggestion chips ("Add a transaction") were read as part of the reply,
    so a not_contains: add check would fail on a button label."""
    r = _fake_chat_runner(tmp_path)

    async def go():
        await r.open()
        try:
            await r.start_conversation({})
            t1 = await r.send("What is pending?")
            t2 = await r.send("And now?")
            return t1, t2
        finally:
            await r.close()
    t1, t2 = _with_browser(go)
    assert t1.reply_text == "Answer 1: nothing pending."
    assert t1.raw["suggestions"] == ["Add a transaction", "Raise a request 1"]
    assert t2.reply_text == "Answer 2: nothing pending."          # no earlier turn, no chips, no duplicate
    assert t2.raw["suggestions"] == ["Add a transaction", "Raise a request 2"]


def test_ui_wrong_selector_stops_suite_at_first_run(tmp_path):
    r = _fake_chat_runner(tmp_path, ready_timeout_s=1,
                          selectors={"input": "textarea[data-testid='no-such-input']"})
    suite = load_suite(_suite(tmp_path, "name: x\nrunner: ui\nagent: {name: a}\nruns: 3\ncases:\n"
                                        "  - {id: a, message: hi}\n  - {id: b, message: hello}\n"))
    from appian_agent_eval.engine import SuiteSetupError
    with pytest.raises(SuiteSetupError, match="could not open the first conversation"):
        _with_browser(lambda: run_suite(suite, r, Judge({"enabled": False})))
