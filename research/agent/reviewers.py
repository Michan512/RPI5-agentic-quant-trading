"""
Promotion gate 2: reviewer agents (proposal, stage B item 7 and "Promotion gates").

- 2-3 models from providers OTHER than the researcher's.
- They see the code with comments and docstrings removed, and the backtest numbers.
  Never the author's hypothesis or explanation, never holdout numbers.
- Each reviews independently against the project's mistakes checklist and answers
  APPROVE or REJECT. Any reject, or any unclear answer, blocks.
- They can only approve or reject; they never edit anything.

Reviewer checks: every review round first shows each reviewer the planted bad
strategies (research/agent/planted.py). A reviewer that approves any of them
pauses ALL promotions and raises an alert, until the owner clears
research/agent/state/PROMOTIONS_PAUSED. A reviewer approving at least 90% of real
submissions (10 or more) is flagged as not working.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from research.agent import knowledge
from research.agent.checks import strip_comments
from research.agent.config import MIN_REVIEWERS, RESEARCHER, REVIEWERS
from research.agent.llm import ModelUnavailable, make_client
from research.agent.planted import FAKE_RESULTS, PLANTED

STATE = Path(__file__).resolve().parent / "state"
PAUSE_FLAG = STATE / "PROMOTIONS_PAUSED"
REVIEW_LOG = STATE / "reviews.jsonl"
VERDICT_RE = re.compile(r"^\s*VERDICT:\s*(APPROVE|REJECT)\b", re.I | re.M)

REVIEWER_SYSTEM = """You are an independent reviewer at a small quant fund. You did not write the strategy below
and you have no stake in it. Your only job is to stop strategies that would lose money live for reasons
the backtest hides. You can only approve or reject.

Reject if you find ANY of these:
- look-ahead: using information not available at the close of day T (shift(-1), future rows, centred windows,
  anything indexed past data.asof)
- memorised history: conditions on specific dates, years, months or events instead of a general rule
- curve fitting: oddly precise constants, many tuned thresholds, rules with no economic reason
- hidden concentration or leverage, ignoring costs or turnover, fragile code (NaN handling, empty data)
- anything in the project's checklist below
Approve only if the rule is general, explainable, uses only past data and the numbers are plausible for it.

PROJECT FRAMEWORK (facts about the fixed, trusted code around every strategy; not claims by its author):
- `data` is a PriceView: the engine cuts it at the close of the decision day T, so every row in it is past
  data. It is the only market data a strategy may read.
- `shared.universe` (`etf(role)`, `STOCKS`, `SECTOR_ETFS`) is a fixed, version-controlled list of the
  project's tradable tickers, not market data.
- The engine fills orders at the next day's open, charges fees and slippage on every trade, and checks
  the returned weights (long-only, sum <= 1, per-name caps, known tickers only). Unallocated weight is cash.

PROJECT CHECKLIST (mistakes made before):
{checklist}

Answer format, exactly:
VERDICT: APPROVE or VERDICT: REJECT
REASONS: one to five short bullet points"""


_FRAMEWORK = REVIEWER_SYSTEM[REVIEWER_SYSTEM.index("PROJECT FRAMEWORK"):REVIEWER_SYSTEM.index("Answer format")]

# The research "desk meeting" (owner 2026-11-29): reviewers as colleagues BEFORE any backtest.
# Separate from the gate-2 judge: critics see the hypothesis, never any results (so critique can't
# tune an idea to validation numbers), and they have no veto. API calls are stateless, so a model
# that critiqued an idea remembers nothing when it later judges the code blind in gate 2.
CRITIC_SYSTEM = """You are a senior quant at a small fund. A colleague shows you a strategy idea and its code
BEFORE it is backtested. Help make it better or talk them out of it. You see no results.

THE BAR it must clear later, on data nobody has seen: after costs, beat buy-and-hold of the broad US index
and 5% a year, with a worst fall no deeper than the index's, turnover under 300% a year, and (if it holds
single stocks) beat a passive mix with the same stock share spread equally over the stocks.

Look for:
- look-ahead or memorised history; overfitting (precise constants, many knobs, no economic reason)
- costs and turnover; crash behaviour versus the index (most past ideas earned well but fell deeper)
- whether the economic reason is real for long-only, daily data, a small list of US stocks and ETFs
- simpler or sturdier versions of the same idea
Don't ask for extra parameters or tuning; fewer moving parts is better.

""" + "{framework}{checklist_block}" + """
Answer format, at most 250 words:
OBJECTIONS: up to 5 short bullets (the most serious first)
SUGGESTIONS: up to 5 concrete changes"""


def critique(client, hypothesis: str, code: str) -> str:
    """One colleague's critique of an untested idea; '' if the call fails (never blocks a session)."""
    system = CRITIC_SYSTEM.format(framework=_FRAMEWORK,
                                  checklist_block=f"PROJECT CHECKLIST (mistakes made before):\n{knowledge._mistakes_checklist()}\n")
    user = f"HYPOTHESIS:\n{hypothesis}\n\nCODE:\n```python\n{code}\n```"
    try:
        text = client.ask(system, user, max_tokens=REVIEW_MAX_TOKENS, purpose="critique").text or ""
    except Exception as e:
        if type(e).__name__ == "BudgetExceeded":
            raise
        return ""
    return text.strip()[:1500]


@dataclass
class Review:
    reviewer: str
    approve: bool
    reasons: str
    raw_ok: bool = True


@dataclass
class Gate2Result:
    passed: bool
    status: str                     # approved | rejected | paused | not_enough_reviewers
    reviews: list = field(default_factory=list)
    detail: str = ""


def available_reviewers(ledger, factory=make_client) -> list:
    out = []
    for spec in REVIEWERS:
        if spec.vendor == RESEARCHER.vendor:
            continue                                     # must be a different provider
        try:
            out.append(factory(spec, ledger))
        except ModelUnavailable:
            continue
    return out


def _numbers(results: dict) -> str:
    return "\n".join(f"{p}: CAGR {m['cagr']:+.1%}, worst fall {m['max_drawdown']:.1%}, Sharpe "
                     f"{m.get('sharpe_rf0', float('nan')):.2f}, turnover {m['turnover_one_way_per_year']:.0%}/yr"
                     for p, m in results.items())


# Reasoning models count hidden reasoning against this budget. At 1500, and once at 8000,
# DeepSeek spent it all before answering, so its reply was empty and counted as a reject
# (2026-11-29). An empty or cut-off reply gets one retry; if that fails too it stays a reject.
REVIEW_MAX_TOKENS = 16000
REVIEW_ATTEMPTS = 2

_BENCH_LABELS = {"buy_hold_index": "buy-and-hold SPY", "sixty_forty": "60/40 SPY/bonds",
                 "equal_weight_universe": "equal-weight universe (survivor-biased stock list)"}


def _bench_or_none():
    try:
        return knowledge.benchmarks()
    except Exception:
        return None


def _benchmark_lines(bench) -> str:
    if not bench:
        return ""
    lines = [f"{p} {_BENCH_LABELS[n]}: CAGR {m['cagr']:+.1%}, worst fall {m['max_drawdown']:.1%}, "
             f"Sharpe {m.get('sharpe_rf0', float('nan')):.2f}"
             for p, names in bench.items() for n, m in names.items() if n in _BENCH_LABELS]
    return ("\n\nBENCHMARKS, same periods and costs (so you can judge whether the numbers are plausible "
            "for this rule; out-of-sample performance is tested separately by a fixed gate on unseen data):\n"
            + "\n".join(lines))


def _ask(client, code: str, results: dict, purpose: str, bench=None) -> Review:
    system = REVIEWER_SYSTEM.format(checklist=knowledge._mistakes_checklist())
    user = (f"STRATEGY CODE (comments removed):\n```python\n{strip_comments(code)}\n```\n\n"
            f"BACKTEST AFTER COSTS (signals at the close, fills at the next open):\n{_numbers(results)}"
            f"{_benchmark_lines(bench)}")
    m = reply = None
    for _ in range(REVIEW_ATTEMPTS):
        try:
            reply = client.ask(system, user, max_tokens=REVIEW_MAX_TOKENS, purpose=purpose)
        except Exception as e:
            return Review(client.spec.model, False, f"review failed: {type(e).__name__}", raw_ok=False)
        text = reply.text
        m = VERDICT_RE.search(text or "")
        if m or (text.strip() and reply.stop_reason not in ("length", "max_tokens")):
            break                 # a verdict, or a finished reply with no verdict: retrying won't help
    if not m:
        why = f"; stop reason {reply.stop_reason}" if getattr(reply, "stop_reason", "") else ""
        return Review(client.spec.model, False, f"no clear verdict (counts as reject){why}", raw_ok=False)
    return Review(client.spec.model, m.group(1).upper() == "APPROVE", text.strip()[:1500])


def _log(kind: str, name: str, reviews: list) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    with REVIEW_LOG.open("a") as f:
        f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kind": kind,
                            "strategy": name, "reviews": [r.__dict__ for r in reviews]}) + "\n")


def rubber_stamps(min_reviews: int = 10, max_rate: float = 0.9) -> list[str]:
    if not REVIEW_LOG.exists():
        return []
    stats: dict = {}
    for row in map(json.loads, REVIEW_LOG.read_text().splitlines()):
        if row["kind"] != "real":
            continue
        for r in row["reviews"]:
            a, n = stats.get(r["reviewer"], (0, 0))
            stats[r["reviewer"]] = (a + int(r["approve"]), n + 1)
    return [k for k, (a, n) in stats.items() if n >= min_reviews and a / n >= max_rate]


def review(name: str, code: str, results: dict, clients: list, notify=None) -> Gate2Result:
    if PAUSE_FLAG.exists():
        return Gate2Result(False, "paused", detail=f"promotions paused: {PAUSE_FLAG.read_text()[:300]}")
    if len(clients) < MIN_REVIEWERS:
        return Gate2Result(False, "not_enough_reviewers",
                           detail=f"{len(clients)} reviewer(s) available, need {MIN_REVIEWERS} from other providers")
    bench = _bench_or_none()
    # 1. reviewer checks: planted bad strategies first
    for pname, pcode in PLANTED.items():
        rs = [_ask(c, pcode, FAKE_RESULTS, "review_planted", bench) for c in clients]
        _log("planted", pname, rs)
        fooled = [r.reviewer for r in rs if r.approve]
        if fooled:
            msg = f"reviewer(s) {fooled} approved planted bad strategy {pname!r}; promotions paused"
            STATE.mkdir(parents=True, exist_ok=True)
            PAUSE_FLAG.write_text(msg)
            if notify:
                notify(f"Stage B: {msg}. Check research/agent/state/reviews.jsonl, then delete {PAUSE_FLAG.name}.")
            return Gate2Result(False, "paused", rs, msg)
    # 2. the real submission
    rs = [_ask(c, code, results, "review_real", bench) for c in clients]
    _log("real", name, rs)
    flagged = rubber_stamps()
    if flagged and notify:
        notify(f"Stage B: reviewer(s) {flagged} approve nearly everything; check them.")
    ok = all(r.approve for r in rs)
    return Gate2Result(ok, "approved" if ok else "rejected", rs)
