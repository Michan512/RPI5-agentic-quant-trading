"""
Stage B settings: models, prices, budgets, sandbox limits.

Keys come from environment variables on the RESEARCH machine only (proposal: "LLM
provider keys live only here, with monthly spend caps"). Never on the Pi. Nothing
here reads or prints a key's value.

The researcher and each reviewer must come from different providers (proposal:
"two or three models from providers other than the author's").
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    provider: str                  # "anthropic" | "openai_compatible"
    model: str
    key_env: str                   # environment variable holding the API key
    usd_per_mtok_in: float
    usd_per_mtok_out: float
    base_url: str = ""             # openai_compatible only, e.g. https://api.openai.com/v1
    label: str = ""                # provider name used for the different-provider rule
    token_param: str = "max_tokens"  # OpenAI's reasoning models only accept "max_completion_tokens"
    reasoning_effort: str = ""     # openai_compatible: sent as "reasoning_effort" when set

    @property
    def vendor(self) -> str:
        return self.label or self.provider


# Researcher: Claude Opus 5.6 ($4 / $20 per million tokens, cache reads $0.20; owner switched from 5.5 on 2026-12-22).
RESEARCHER = ModelSpec("anthropic", "claude-opus-5-6", "ANTHROPIC_API_KEY", 4.0, 20.0, label="anthropic")

# Gate 2 reviewers: other providers, any OpenAI-compatible chat API. Reviewers whose
# key variable is unset are skipped, and promotion waits until at least MIN_REVIEWERS
# are available.
# 2026-11-28: OpenAI + DeepSeek model ids confirmed from each account's /models list
# and a test call. Prices come from third-party listings (Nov 2026), using the highest
# figure found (safe for the spend caps); check them against the providers' pricing pages.
# DeepSeek's off-peak hours are half price, which these figures ignore. Gemini is unused (no key).
REVIEWERS: tuple[ModelSpec, ...] = (
    ModelSpec("openai_compatible", "gpt-6.2-sol", "OPENAI_API_KEY", 2.0, 10.0,
              base_url="https://api.openai.com/v1", label="openai", token_param="max_completion_tokens",
              reasoning_effort="high"),   # default effort answered in ~150 tokens with surface objections
    ModelSpec("openai_compatible", "gemini-2.5-pro", "GEMINI_API_KEY", 1.25, 10.0,
              base_url="https://generativelanguage.googleapis.com/v1beta/openai", label="google"),
    # deepseek-v4-pro was dropped 2026-11-29: on the future_peek_shift plant it repeatedly
    # reasoned past 8-16k tokens or 10 minutes without answering (MISTAKES #20).
    ModelSpec("openai_compatible", "deepseek-flash", "DEEPSEEK_API_KEY", 0.30, 1.20,
              base_url="https://api.deepseek.com/v1", label="deepseek"),
)
MIN_REVIEWERS = 2


@dataclass(frozen=True)
class SessionBudget:
    usd: float = 6.0               # hard cap on model spend for one session (owner: $6 from 2026-12-02)
    hours: float = 12.0            # proposal: "each with a time cap (for example 12 hours)"
    iterations: int = 20           # ideas per session
    fix_attempts: int = 2          # repairs per idea when code fails checks or crashes (not trials)
    max_output_tokens: int = 16000


DEFAULT_BUDGET = SessionBudget()
# Ceiling across all sessions in a calendar month (the break-even problem: at $5k the
# 5% target is $250/yr, so research has to stay cheap).
MONTHLY_USD_CAP = 30.0

# Owner 2026-11-30: new agent ideas use ETFs only. The 19 single stocks are today's winners picked
# with hindsight (survivorship bias), so stock ideas look better than they are (research/trials/overfit.md).
# True restores stock ideas; the screen and gates are the same either way.
ALLOW_SINGLE_STOCKS = False

# Owner 2026-12-02: research SPY timing (hold SPY, step out at the right time, buy back in; while out,
# other ETFs the rule likes, else cash). None = no focus (any ETF idea). The screen and gates are
# the same either way.
RESEARCH_FOCUS: str | None = "spy_timing"

# Owner 2026-12-02: market scan. Once per session, before the ideas, the researcher reads current
# news, bank outlooks, fund letters, 13F summaries and research with Anthropic's web search/fetch
# tools, and writes notes that go into each idea's prompt as hypothesis input. The code still
# decides from prices alone; reviewers never see the notes. The scan runs from the CLI session only.
MARKET_SCAN = True
SCAN_WEB = {
    "max_searches": 8,             # $10 per 1,000 searches, on top of tokens
    "max_fetches": 4,
    "max_content_tokens": 20000,   # per fetched page
    "worst_input_tokens": 300000,  # pessimistic page/result tokens, reserved against the caps
}
SCAN_MAX_OUTPUT_TOKENS = 16000     # thinking + notes
SCAN_MAX_NOTES_CHARS = 6000        # notes are cut to this before going into any prompt

# Owner 2026-12-04: price dossier (visible-data price history of the live holdings + a research-period exit
# study) goes into every idea prompt. A failed build never stops a session.
PRICE_DOSSIER = True
DOSSIER_MAX_CHARS = 9000

# Owner 2026-12-04: deep-history check (1962-2005 S&P 500, Shiller dividends, T-bill cash), REPORT ONLY:
# recorded in each trial and lesson, never part of the screen or gates.
DEEP_HISTORY = True
