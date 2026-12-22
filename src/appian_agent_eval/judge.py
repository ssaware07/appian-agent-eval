"""LLM judge: scores a reply (or a whole conversation) against a plain-language rubric."""
from __future__ import annotations

import json
import os
import re
from typing import Any

from .checks import CheckResult

JUDGE_PROMPT = """You are grading an enterprise AI agent built on Appian.

Rubric (what a good answer must do):
{rubric}

Agent description: {agent_description}

Conversation to grade:
{transcript}

Score 1-5 where 5 fully meets the rubric and 1 fails it. Be strict: invented data,
claims of actions that did not happen, or ignoring the user's request score 1-2.
Reply with JSON only: {{"score": <1-5>, "reason": "<one sentence>"}}"""


PROVIDERS = ("anthropic", "bedrock")
DEFAULT_MODEL = "claude-sonnet-5-5"


def make_client(settings: dict[str, Any], purpose: str = "judge checks"):
    """Anthropic SDK client for judge.provider: "anthropic" (default) or "bedrock".

    bedrock uses anthropic.AnthropicBedrock with judge.aws_region / judge.aws_profile when set;
    otherwise the SDK falls back to the standard AWS chain (AWS_REGION, AWS_PROFILE, SSO, ...).
    Credentials are never read or stored here.
    """
    provider = str(settings.get("provider") or "anthropic").lower()
    if provider not in PROVIDERS:
        raise RuntimeError(f"judge.provider must be one of {', '.join(PROVIDERS)} (got {provider!r})")
    try:
        import anthropic
    except ImportError as e:
        extra = "bedrock" if provider == "bedrock" else "judge"
        raise RuntimeError(f"{purpose} need: pip install 'appian-agent-eval[{extra}]'") from e
    if provider == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(f"{purpose} need ANTHROPIC_API_KEY in the environment "
                               "(or set judge.provider: bedrock)")
        return anthropic.Anthropic()
    kwargs = {k: settings[k] for k in ("aws_region", "aws_profile") if settings.get(k)}
    try:
        return anthropic.AnthropicBedrock(**kwargs)
    except ImportError as e:   # AnthropicBedrock needs boto3/botocore
        raise RuntimeError(f"{purpose} with bedrock need: pip install 'appian-agent-eval[bedrock]'") from e


def model_for(settings: dict[str, Any]) -> str:
    """Model from judge.model, else AGENT_EVAL_JUDGE_MODEL. On Bedrock this must be a Bedrock model
    or inference-profile ID, so there is no Anthropic-API default to fall back to."""
    model = settings.get("model") or os.environ.get("AGENT_EVAL_JUDGE_MODEL")
    if model:
        return str(model)
    if str(settings.get("provider") or "anthropic").lower() == "bedrock":
        raise RuntimeError("judge.provider is bedrock: set judge.model to a Bedrock model ID")
    return DEFAULT_MODEL


class Judge:
    def __init__(self, settings: dict[str, Any]):
        self.settings = dict(settings)
        self.threshold = float(settings.get("threshold", 4))
        self.enabled = bool(settings.get("enabled", True))
        self.attempts = max(1, int(settings.get("attempts", 2)))
        self._client = None

    @property
    def model(self) -> str:
        return model_for(self.settings)

    def _get_client(self):
        if self._client is None:
            self._client = make_client(self.settings)
        return self._client

    def grade(self, rubric: str, transcript: str, agent_description: str = "",
              threshold: float | None = None) -> CheckResult:
        name = f"judge: {rubric[:60]}"
        if not self.enabled:
            return CheckResult(name, True, "skipped (judge disabled)")
        thr = float(threshold if threshold is not None else self.threshold)
        prompt = JUDGE_PROMPT.format(rubric=rubric, transcript=transcript,
                                     agent_description=agent_description or "n/a")
        last_error = ""
        for _attempt in range(self.attempts):
            try:
                msg = self._get_client().messages.create(
                    model=self.model, max_tokens=600, messages=[{"role": "user", "content": prompt}])
                text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            except Exception as e:  # judge failure is reported, never silently passed
                return CheckResult(name, False, f"judge error: {type(e).__name__}: {e}")
            score, reason = parse_judge_reply(text)
            if score is not None:
                return CheckResult(name, score >= thr, f"score {score:g}/5 (needs {thr:g}): {reason}")
            # The model sometimes answers without the JSON (seen once in 26 graded turns): ask again.
            last_error = f"no JSON score in the judge's reply: {text.strip()[:200]!r}"
        return CheckResult(name, False, f"judge error: {last_error}")


def parse_judge_reply(text: str) -> tuple[float | None, str]:
    """(score, reason) from the judge's reply, or (None, "") when it holds no usable JSON score."""
    text = text or ""
    greedy = re.search(r"\{.*\}", text, re.S)
    candidates = ([greedy.group(0)] if greedy else []) + re.findall(r"\{[^{}]*\}", text, re.S)
    for cand in candidates:
        try:
            data = json.loads(cand)
            score = float(data["score"])
        except (ValueError, KeyError, TypeError):
            continue
        if 1 <= score <= 5:
            return score, str(data.get("reason", ""))
    return None, ""


def transcript_of(turns) -> str:
    return "\n".join(f"USER: {t.message}\nAGENT: {t.reply_text}" for t in turns)
