"""Runner that calls an Appian AI agent through the Appian MCP Server (runtime /mcp endpoint).

Findings this runner is built around (spike, Appian 26.12):
  * appian_invoke_agent is single-turn: every call is a new run with no memory.
  * Agent input variables did not reach the agent through MCP (Monitor showed "no value"),
    so `inputs` are not sent unless mcp.pass_inputs is true.
  * appian_invoke_agent returns a run id at once; appian_get_agent_status returns the reply.
    Its response can carry nextPollHint.pollAfterMs, which we honour.

The tool argument names are NOT documented by Appian, so they live in config as templates.
Run `appian-agent-eval discover` to print the real schemas and fill config.yaml from them.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx

from .base import Runner, TurnResult

PROTOCOL_VERSION = "2025-06-18"
TERMINAL_DEFAULT = ["completed", "complete", "succeeded", "success", "failed", "error",
                    "cancelled", "canceled", "timed_out", "timeout"]


class McpError(RuntimeError):
    pass


class McpClient:
    """Minimal MCP Streamable HTTP client: initialize, tools/list, tools/call."""

    def __init__(self, url: str, headers: dict[str, str], timeout_s: float = 60.0):
        self.url = url
        self.http = httpx.AsyncClient(timeout=timeout_s, headers={
            **headers,
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        })
        self.session_id: str | None = None
        self._id = 0

    async def _post(self, payload: dict, expect_reply: bool = True) -> Any:
        headers = {}
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
            headers["MCP-Protocol-Version"] = PROTOCOL_VERSION
        r = await self.http.post(self.url, json=payload, headers=headers)
        if r.status_code == 401:
            raise McpError("401 Unauthorized: check APPIAN_MCP_KEY and the service account")
        if r.status_code >= 400:
            raise McpError(f"HTTP {r.status_code}: {r.text[:300]}")
        sid = r.headers.get("mcp-session-id")
        if sid:
            self.session_id = sid
        if not expect_reply:
            return None
        ctype = r.headers.get("content-type", "")
        messages = _parse_sse(r.text) if "text/event-stream" in ctype else [r.json()]
        for msg in messages:
            if isinstance(msg, dict) and msg.get("id") == payload.get("id"):
                if "error" in msg:
                    raise McpError(f"{payload['method']}: {msg['error']}")
                return msg.get("result")
        raise McpError(f"{payload['method']}: no matching response in reply")

    async def request(self, method: str, params: dict | None = None) -> Any:
        self._id += 1
        return await self._post({"jsonrpc": "2.0", "id": self._id, "method": method,
                                 "params": params or {}})

    async def initialize(self) -> dict:
        result = await self.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "appian-agent-eval", "version": "0.1.0"},
        })
        await self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, expect_reply=False)
        return result

    async def list_tools(self) -> list[dict]:
        tools, cursor = [], None
        while True:
            res = await self.request("tools/list", {"cursor": cursor} if cursor else {})
            tools.extend(res.get("tools", []))
            cursor = res.get("nextCursor")
            if not cursor:
                return tools

    async def call_tool(self, name: str, arguments: dict) -> Any:
        res = await self.request("tools/call", {"name": name, "arguments": arguments})
        if res.get("isError"):
            raise McpError(f"{name} returned an error: {_content_text(res)[:500]}")
        if res.get("structuredContent") is not None:
            return res["structuredContent"]
        text = _content_text(res)
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return text

    async def close(self) -> None:
        await self.http.aclose()


def _parse_sse(text: str) -> list[Any]:
    out, data = [], []
    for line in text.splitlines():
        if line.startswith("data:"):
            data.append(line[5:].strip())
        elif not line.strip() and data:
            out.append(json.loads("\n".join(data)))
            data = []
    if data:
        out.append(json.loads("\n".join(data)))
    return out


def _content_text(result: dict) -> str:
    return "\n".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text")


def fill_template(template: Any, values: dict[str, Any]) -> Any:
    """Fill {placeholders}. A string that is exactly '{name}' is replaced by the raw value (keeps dicts)."""
    if isinstance(template, str):
        if template.startswith("{") and template.endswith("}") and template[1:-1] in values:
            return values[template[1:-1]]
        return template.format(**values)
    if isinstance(template, dict):
        return {k: fill_template(v, values) for k, v in template.items()}
    if isinstance(template, list):
        return [fill_template(v, values) for v in template]
    return template


def get_path(obj: Any, path: str) -> Any:
    """Dotted path lookup: 'a.b.0.c'. Returns None when missing."""
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return None
    return cur


def find_key(obj: Any, keys: list[str]) -> Any:
    """First value found for any of `keys`, searching nested dicts/lists breadth-first."""
    queue = [obj]
    while queue:
        cur = queue.pop(0)
        if isinstance(cur, dict):
            for k in keys:
                if k in cur and cur[k] not in (None, ""):
                    return cur[k]
            queue.extend(cur.values())
        elif isinstance(cur, list):
            queue.extend(cur)
    return None


def find_all(obj: Any, keys: list[str]) -> list[Any]:
    found, queue = [], [obj]
    while queue:
        cur = queue.pop(0)
        if isinstance(cur, dict):
            for k, v in cur.items():
                if k in keys and isinstance(v, str):
                    found.append(v)
                else:
                    queue.append(v)
        elif isinstance(cur, list):
            queue.extend(cur)
    return found


class McpRunner(Runner):
    name = "mcp"

    def _cfg(self) -> dict:
        c = self.config.get("mcp", {})
        missing = [k for k in ("url", "api_key", "invoke_args", "status_args") if k not in c]
        if missing:
            raise McpError(f"config.yaml mcp section is missing: {', '.join(missing)}")
        return c

    async def open(self) -> None:
        c = self._cfg()
        self.client = McpClient(c["url"], {"Authorization": f"Bearer {c['api_key']}"},
                                timeout_s=float(c.get("http_timeout_s", 60)))
        await self.client.initialize()

    async def close(self) -> None:
        if getattr(self, "client", None):
            await self.client.close()

    async def start_conversation(self, inputs: dict[str, Any]) -> None:
        self.inputs = inputs

    async def send(self, message: str) -> TurnResult:
        c = self._cfg()
        values = {
            "message": message,
            "agent_uuid": self.agent.get("uuid", ""),
            "agent_name": self.agent.get("name", ""),
            "inputs": self.inputs if c.get("pass_inputs") else {},
        }
        t0 = time.perf_counter()
        start = await self.client.call_tool(c.get("invoke_tool", "appian_invoke_agent"),
                                            fill_template(c["invoke_args"], values))
        run_id = find_key(start, [c.get("run_id_key", "agentRunId"), "runId", "id"])
        if not run_id:
            raise McpError(f"no run id in invoke response: {str(start)[:300]}")

        terminal = [s.lower() for s in c.get("terminal_statuses", TERMINAL_DEFAULT)]
        deadline = t0 + float(c.get("timeout_s", 180))
        status_tool = c.get("status_tool", "appian_get_agent_status")
        while True:
            status = await self.client.call_tool(status_tool,
                                                 fill_template(c["status_args"], {**values, "run_id": run_id}))
            state = str(find_key(status, [c.get("status_key", "status")]) or "").lower()
            if state in terminal:
                break
            if time.perf_counter() > deadline:
                raise McpError(f"run {run_id} did not finish in {c.get('timeout_s', 180)}s (last status {state!r})")
            hint = find_key(status, ["pollAfterMs"])
            await asyncio.sleep(min(max(float(hint) / 1000 if hint else 2.0, 0.5), 10.0))

        latency = time.perf_counter() - t0
        reply = get_path(status, c["reply_path"]) if c.get("reply_path") else \
            find_key(status, c.get("reply_keys", ["output", "outputs", "response", "result", "message"]))
        reply_text = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
        output = reply if isinstance(reply, (dict, list)) else _try_json(reply_text)
        tools = find_all(status, c.get("tool_name_keys", ["toolName", "tool_name", "tool"]))
        error = None if state in ("completed", "complete", "succeeded", "success") else f"run ended {state}"
        return TurnResult(message=message, reply_text=reply_text or "", output=output, tool_calls=tools,
                          latency_s=latency, run_id=str(run_id), raw=status, error=error)


def _try_json(text: Any) -> Any:
    if not isinstance(text, str):
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None
