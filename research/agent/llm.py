"""
Model clients with a hard USD spend cap.

  AnthropicClient         the researcher (official `anthropic` SDK; research machine only)
  OpenAICompatibleClient  gate 2 reviewers from other providers (plain HTTPS chat API)
  ScriptedClient          tests: returns canned replies, costs nothing

Every call goes through a Ledger that refuses the call up front if its worst case
(input estimate + max output tokens) could cross the session cap or the monthly
cap, then records the real usage afterwards. Spend is appended to
research/agent/state/spend.jsonl so the monthly cap survives restarts.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from research.agent.config import MONTHLY_USD_CAP, ModelSpec

STATE_DIR = Path(__file__).resolve().parent / "state"
SPEND_LOG = STATE_DIR / "spend.jsonl"
WEB_SEARCH_USD = 0.01          # Anthropic web search: $10 per 1,000 searches (fetch costs tokens only)
MAX_CONTINUATIONS = 3          # pause_turn resumes per web call


class BudgetExceeded(RuntimeError):
    pass


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class Reply:
    text: str
    usd: float
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""
    web_searches: int = 0
    sources: list = None       # URLs the web tools returned (audit trail)


class SpendLedger:
    def __init__(self, session_usd: float, monthly_usd: float = MONTHLY_USD_CAP, log: Path | None = SPEND_LOG,
                 session_id: str = ""):
        self.session_usd, self.monthly_usd, self.log, self.session_id = session_usd, monthly_usd, log, session_id
        self.spent = 0.0

    def month_spent(self) -> float:
        if not self.log or not self.log.exists():
            return 0.0
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        return sum(r["usd"] for r in map(json.loads, self.log.read_text().splitlines())
                   if r["ts"].startswith(month))

    def reserve(self, worst_case_usd: float) -> None:
        if self.spent + worst_case_usd > self.session_usd:
            raise BudgetExceeded(f"session cap ${self.session_usd:.2f}: spent ${self.spent:.2f}, "
                                 f"next call could cost up to ${worst_case_usd:.2f}")
        if self.month_spent() + worst_case_usd > self.monthly_usd:
            raise BudgetExceeded(f"monthly cap ${self.monthly_usd:.2f} would be crossed")

    def record(self, spec: ModelSpec, reply: Reply, purpose: str) -> None:
        self.spent += reply.usd
        if self.log:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a") as f:
                f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                    "session": self.session_id, "model": spec.model, "purpose": purpose,
                                    "usd": round(reply.usd, 6), "in": reply.input_tokens,
                                    "out": reply.output_tokens}) + "\n")


def _est_tokens(text: str) -> int:
    return len(text) // 3 + 50          # deliberately pessimistic (~3 chars per token)


class _Base:
    def __init__(self, spec: ModelSpec, ledger: SpendLedger):
        self.spec, self.ledger = spec, ledger

    def worst_case(self, system: str, user: str, max_tokens: int, web: dict | None = None) -> float:
        s = self.spec
        usd = (_est_tokens(system + user) * s.usd_per_mtok_in + max_tokens * s.usd_per_mtok_out) / 1e6
        if web:
            usd += web["max_searches"] * WEB_SEARCH_USD + web["worst_input_tokens"] * s.usd_per_mtok_in / 1e6
        return usd

    def ask(self, system: str, user: str, *, max_tokens: int, purpose: str, effort: str = "high",
            web: dict | None = None) -> Reply:
        """web: None, or limits for the web search/fetch tools (config.SCAN_WEB); Anthropic only."""
        self.ledger.reserve(self.worst_case(system, user, max_tokens, web))
        reply = self._call(system, user, max_tokens, effort, web) if web else self._call(system, user, max_tokens, effort)
        self.ledger.record(self.spec, reply, purpose)
        return reply

    def _call(self, system, user, max_tokens, effort, web=None) -> Reply:
        raise NotImplementedError


class AnthropicClient(_Base):
    """Claude through the official SDK (`pip install anthropic` on the research machine)."""

    def __init__(self, spec: ModelSpec, ledger: SpendLedger):
        super().__init__(spec, ledger)
        if not os.environ.get(spec.key_env):
            raise ModelUnavailable(f"{spec.key_env} is not set")
        try:
            import anthropic
        except ImportError as e:
            raise ModelUnavailable("the anthropic SDK is not installed: pip install anthropic") from e
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(api_key=os.environ[spec.key_env], max_retries=3)

    def _call(self, system, user, max_tokens, effort, web=None) -> Reply:
        # Stable system prompt is cached; refusals fall back server-side to another model.
        kwargs = {}
        if web:
            kwargs["tools"] = [
                {"type": "web_search_20260209", "name": "web_search", "max_uses": web["max_searches"]},
                {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": web["max_fetches"],
                 "max_content_tokens": web["max_content_tokens"]},
            ]
        content: list = []                 # the assistant turn, accumulated across pause_turn resumes
        totals = {"usd": 0.0, "in": 0, "out": 0, "searches": 0}
        resp = None
        for _ in range(1 + (MAX_CONTINUATIONS if web else 0)):
            messages = [{"role": "user", "content": user}]
            if content:
                messages.append({"role": "assistant", "content": content})
            resp = self._client.beta.messages.create(
                model=self.spec.model, max_tokens=max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=messages, output_config={"effort": effort},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs,
            )
            content = content + list(resp.content)
            self._add_usage(resp.usage, totals)
            if resp.stop_reason != "pause_turn":
                break
        text = "".join(b.text for b in content if b.type == "text")
        if resp.stop_reason == "refusal":
            text = ""
        return Reply(text, totals["usd"], totals["in"], totals["out"], resp.stop_reason,
                     web_searches=totals["searches"], sources=_sources(content) if web else None)

    def _add_usage(self, u, totals: dict) -> None:
        cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
        stu = getattr(u, "server_tool_use", None)
        searches = (getattr(stu, "web_search_requests", 0) or 0) if stu else 0
        s = self.spec
        totals["usd"] += (u.input_tokens * s.usd_per_mtok_in + cache_write * s.usd_per_mtok_in * 1.25
                          + cache_read * s.usd_per_mtok_in * 0.1 + u.output_tokens * s.usd_per_mtok_out) / 1e6
        totals["usd"] += searches * WEB_SEARCH_USD
        totals["in"] += u.input_tokens + cache_read + cache_write
        totals["out"] += u.output_tokens
        totals["searches"] += searches


def _sources(content) -> list:
    """URLs returned by web_search / web_fetch result blocks, in order, without repeats."""
    urls = []
    for b in content:
        t = getattr(b, "type", "")
        c = getattr(b, "content", None)
        if t == "web_search_tool_result" and isinstance(c, list):
            urls += [getattr(r, "url", "") for r in c]
        elif t == "web_fetch_tool_result" and c is not None and not isinstance(c, list):
            urls.append(getattr(c, "url", ""))
    return list(dict.fromkeys(u for u in urls if u))


class OpenAICompatibleClient(_Base):
    """Any provider with an OpenAI-style /chat/completions endpoint (reviewers only)."""

    def __init__(self, spec: ModelSpec, ledger: SpendLedger):
        super().__init__(spec, ledger)
        if not os.environ.get(spec.key_env):
            raise ModelUnavailable(f"{spec.key_env} is not set")

    def _call(self, system, user, max_tokens, effort, web=None) -> Reply:
        if web:
            raise ModelUnavailable("web tools are only wired for the Anthropic researcher")
        import requests

        body = {"model": self.spec.model, self.spec.token_param: max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if self.spec.reasoning_effort:
            body["reasoning_effort"] = self.spec.reasoning_effort
        # 300 s: a reviewer stuck reasoning should fail fast into the retry, not hold a drill for 20 min
        r = requests.post(f"{self.spec.base_url.rstrip('/')}/chat/completions", timeout=300,
                          headers={"Authorization": f"Bearer {os.environ[self.spec.key_env]}"}, json=body)
        r.raise_for_status()
        data = r.json()
        u = data.get("usage") or {}
        i, o = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
        usd = (i * self.spec.usd_per_mtok_in + o * self.spec.usd_per_mtok_out) / 1e6
        choice = (data.get("choices") or [{}])[0]
        return Reply((choice.get("message") or {}).get("content") or "", usd, i, o,
                     choice.get("finish_reason", ""))


class ScriptedClient(_Base):
    """Tests: replies come from a list or a function(system, user) -> str. Free."""

    def __init__(self, spec: ModelSpec, ledger: SpendLedger, replies):
        super().__init__(spec, ledger)
        self.replies, self.calls, self.web_calls = replies, [], []

    def _call(self, system, user, max_tokens, effort, web=None) -> Reply:
        self.calls.append((system, user))
        if web:
            self.web_calls.append(len(self.calls) - 1)
        text = self.replies(system, user) if callable(self.replies) else self.replies.pop(0)
        if isinstance(text, Exception):
            raise text
        return Reply(text, 0.0, sources=["https://example.com/report"] if web else None)


def make_client(spec: ModelSpec, ledger: SpendLedger):
    if spec.provider == "anthropic":
        return AnthropicClient(spec, ledger)
    if spec.provider == "openai_compatible":
        return OpenAICompatibleClient(spec, ledger)
    raise ValueError(f"unknown provider {spec.provider!r}")
