"""Runner that talks to a chat agent through its real a!agentChatField, in a browser.

Why: Appian MCP agent calls are single-turn and drop input variables, and the SAIL CLI
cannot send to the chat component (spike, 26.12). The real UI keeps a server-side session,
so memory and page inputs (e.g. moaId) work exactly as users see them.

Sign-in: run `appian-agent-eval login --config config.yaml` once. You sign in yourself in the
browser window; the session is saved to ui.storage_state. The tool never handles passwords.

"Reply finished" = the Stop button appeared and disappeared, then the chat text stayed unchanged
for settle_ms (both signals agreed within 5 ms on every spike turn).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .base import Runner, TurnResult

DEFAULT_SELECTORS = {
    "input": "textarea",
    "send": None,                                   # None = press Enter
    "stop": "button:has-text('Stop')",
    # The chat's message list. Falls back to <body> when the page has none, but <body> also holds
    # the input box and a screen-reader copy of each reply, so set this for your page if it differs.
    "container": "[aria-label='Chat messages']",
    # Elements inside the container that are not the agent's words: a!agentChatField's suggested
    # action buttons. Their labels go to the turn's raw["suggestions"] instead of the reply text.
    "exclude": ["[data-testid='suggested-actions']"],
    "new_chat": None,                               # None = reload the page for a fresh session
}
DEFAULT_READY_TIMEOUT_S = 30                        # wait for the chat input (ui.ready_timeout_s)

# Text of the container without the excluded elements, plus each excluded element's labels.
_TEXT_JS = """(root, excl) => {
  let text = root.innerText || "";
  const removed = [];
  for (const sel of excl) {
    for (const el of root.querySelectorAll(sel)) {
      const t = (el.innerText || "").trim();
      if (!t) continue;
      const at = text.lastIndexOf(t);
      if (at >= 0) text = text.slice(0, at) + text.slice(at + t.length);
      const buttons = [...el.querySelectorAll("button, a, [role=button]")];
      const labels = buttons.length ? buttons.map(b => (b.innerText || "").trim()) : t.split("\\n");
      removed.push(labels.map(x => x.trim()).filter(Boolean));
    }
  }
  return [text, removed];
}"""
DEFAULT_WAIT_UNTIL = "domcontentloaded"             # page.goto wait_until (ui.wait_until)
DEFAULT_LOGIN_TIMEOUT_S = 300                       # how long login waits for the person (ui.login_timeout_s)


class UiError(RuntimeError):
    pass


class UiRunner(Runner):
    name = "ui"

    def _cfg(self) -> dict:
        c = self.config.get("ui", {})
        if "url" not in c:
            raise UiError("config.yaml ui.url is required (the page that contains the agent chat)")
        return c

    async def open(self) -> None:
        try:
            from playwright.async_api import async_playwright
        except ImportError as e:
            raise UiError("UI runner needs Playwright: pip install 'appian-agent-eval[ui]' "
                          "&& playwright install chromium") from e
        c = self._cfg()
        state = Path(c.get("storage_state", ".auth/appian.json"))
        if not state.exists():
            raise UiError(f"no saved sign-in at {state}. Run: appian-agent-eval login --config <config>")
        self._pw = await async_playwright().start()
        self.browser = await self._pw.chromium.launch(headless=bool(c.get("headless", True)))
        self.context = await self.browser.new_context(storage_state=str(state))
        self.page = await self.context.new_page()
        self.sel = {**DEFAULT_SELECTORS, **(c.get("selectors") or {})}

    async def close(self) -> None:
        if getattr(self, "browser", None):
            await self.browser.close()
        if getattr(self, "_pw", None):
            await self._pw.stop()

    async def start_conversation(self, inputs: dict[str, Any]) -> None:
        # Page inputs (moaId, persona...) come from the interface itself, not from the test.
        c = self._cfg()
        if self.sel.get("new_chat") and getattr(self, "_loaded", False):
            await self.page.click(self.sel["new_chat"])
        else:
            # Not "networkidle": a chat page keeps connections open (session event stream), so it
            # rarely goes idle and goto times out. The input-selector wait below is the readiness check.
            await self.page.goto(c["url"], wait_until=c.get("wait_until", DEFAULT_WAIT_UNTIL))
            self._loaded = True
        if "/login" in self.page.url.lower() or "signin" in self.page.url.lower():
            raise UiError("saved sign-in has expired. Run: appian-agent-eval login --config <config>")
        ready = float(c.get("ready_timeout_s", DEFAULT_READY_TIMEOUT_S))
        await self.page.wait_for_selector(self.sel["input"], timeout=ready * 1000)

    async def _chat_parts(self) -> tuple[str, list[list[str]]]:
        root = await self.page.query_selector(self.sel["container"])
        if root is None:
            root = await self.page.query_selector("body")
        excl = self.sel.get("exclude") or []
        text, removed = await root.evaluate(_TEXT_JS, [excl] if isinstance(excl, str) else list(excl))
        return text, removed

    async def _chat_text(self) -> str:
        return (await self._chat_parts())[0]

    async def send(self, message: str) -> TurnResult:
        c = self._cfg()
        timeout_s = float(c.get("timeout_s", 180))
        settle = float(c.get("settle_ms", 3000)) / 1000
        before, groups_before = await self._chat_parts()

        t0 = time.perf_counter()
        await self.page.fill(self.sel["input"], message)
        if self.sel.get("send"):
            await self.page.click(self.sel["send"])
        else:
            await self.page.press(self.sel["input"], "Enter")

        stop = self.page.locator(self.sel["stop"])
        try:
            await stop.first.wait_for(state="visible", timeout=5_000)
            await stop.first.wait_for(state="hidden", timeout=timeout_s * 1000)
        except Exception:
            pass  # very fast replies may never show Stop; the settle check below still applies

        last, stable_since = await self._chat_text(), time.perf_counter()
        while time.perf_counter() - stable_since < settle:
            if time.perf_counter() - t0 > timeout_s:
                raise UiError(f"reply did not finish within {timeout_s}s")
            await self.page.wait_for_timeout(250)
            now = await self._chat_text()
            if now != last:
                last, stable_since = now, time.perf_counter()
        latency = time.perf_counter() - t0 - settle

        new_text = last[len(before):] if last.startswith(before) else last
        reply = new_text.replace(message, "", 1).strip()
        groups = (await self._chat_parts())[1]
        suggestions = groups[-1] if len(groups) > len(groups_before) else []   # this turn's buttons only
        known_tools = self.agent.get("tools") or []
        tools = [t for t in known_tools if t in new_text]

        shot = None
        if c.get("screenshots_dir"):
            d = Path(c["screenshots_dir"])
            d.mkdir(parents=True, exist_ok=True)
            shot = str(d / f"turn-{int(time.time() * 1000)}.png")
            await self.page.screenshot(path=shot, full_page=True)
        return TurnResult(message=message, reply_text=reply, output=None, tool_calls=tools,
                          latency_s=max(latency, 0.0), raw={"screenshot": shot, "suggestions": suggestions})


async def interactive_login(config: dict, on_wait=print) -> Path:
    """Open a visible browser, let the person sign in, and save the session once the chat input
    (ui.selectors.input) shows on ui.url. No keypress is needed, so it also works where stdin does
    not reach the process (e.g. some embedded terminals). No password handling here."""
    from playwright.async_api import TimeoutError as PwTimeout, async_playwright
    c = config.get("ui", {})
    if "url" not in c:
        raise UiError("config.yaml ui.url is required")
    sel = {**DEFAULT_SELECTORS, **(c.get("selectors") or {})}
    timeout_s = float(c.get("login_timeout_s", DEFAULT_LOGIN_TIMEOUT_S))
    state = Path(c.get("storage_state", ".auth/appian.json"))
    state.parent.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=False)
        try:
            ctx = await browser.new_context()
            page = await ctx.new_page()
            await page.goto(c["url"], wait_until=c.get("wait_until", DEFAULT_WAIT_UNTIL))
            on_wait(f"Sign in to Appian in the browser window. Waiting up to {timeout_s:.0f}s "
                    f"for the chat page ({sel['input']})...")
            try:
                # Sign-in may land elsewhere; the selector check keeps polling across navigations.
                await page.wait_for_selector(sel["input"], timeout=timeout_s * 1000)
            except PwTimeout as e:
                raise UiError(f"the chat input did not appear within {timeout_s:.0f}s. If sign-in "
                              f"landed on another page, open ui.url in that window; else check "
                              f"ui.selectors.input") from e
            await page.wait_for_timeout(1000)   # let the session cookies settle
            await ctx.storage_state(path=str(state))
        finally:
            await browser.close()
    return state
