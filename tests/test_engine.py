import asyncio
import json
from pathlib import Path

import httpx
import pytest

from appian_agent_eval.engine import preflight, run_suite
from appian_agent_eval.judge import Judge
from appian_agent_eval.report import write_all
from appian_agent_eval.runners.mcp import McpClient, McpRunner, fill_template
from appian_agent_eval.runners.mock import MockRunner
from appian_agent_eval.spec import SpecError, load_suite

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
    with pytest.raises(SystemExit):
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
