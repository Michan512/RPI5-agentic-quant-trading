# Plan: `spy_vol_managed_lev` (one pre-registered daily trial)

**Panel result:** round 1 both CHANGES (Opus 8 points, Carbon 7; all accepted except Opus's monthly rebalance, replaced by
Carbon's weekly band); round 2 both AGREE (2026-12-22). Implementation notes: sigma20 and the 200-day average are computed on
the full view before the 500-row band replay; sigma20 of 0 or missing gives E_tgt = min(1.0, cap).

Fixed before any result. Written 2026-12-22 by the planner after a panel review: Claude Opus 5.6 (high) and Gemini 4 Carbon
(high). Background: `research/trials/daily_review.md`. Nothing here may change after results are seen.

**Owner approval (2026-12-22).** Asked: "Can I add SSO as a tradable ETF capped at 50% of the account, and accept up to 1.5x stock
exposure for this research trial? Paper or live use would still wait until the risk rules let exposure be cut during a halt."
Owner's reply: "discuss with another opus 5.6 high and gemini 4 carbon high, once agreement is being made just implement and test".
This is a research trial only. It is a recorded exception to the proposal's "cash account, no leverage" rule: SSO is a 2x ETF held
in a cash account (no margin, no borrowing). A screen pass ends here: **no gate 1 attempt without a separate owner decision.**

## Why
23 ETF timing rules cut worst falls but lagged SPY (median excess 0.0%/yr in research, −5.4% in validation); the best had a
higher Sharpe than buy-and-hold over 1962-2005 but about the same return. Without leverage a better Sharpe can't become a
higher return. Inspired by Moreira & Muir (2017; they scale by inverse variance, this rule by inverse volatility) and Gayed &
Bilello (2016, leverage with a trend filter).

## The rule (`research/strategies/vol_managed_lev.py`, class `VolManagedLev`)
Rebalance "weekly" (the last trading day of each ISO week, `shared.strategy.is_rebalance_day`). At a decision date d:
- sigma20(d) = std (ddof 1) of SPY's last 20 daily close-to-close returns (`pct_change(fill_method=None)`) x sqrt(252).
- E_raw(d) = clip(0.16 / sigma20(d), 0, 1.5).
- cap(d) = 1.0 if SPY's close < its 200-day simple average, or SPY has fewer than 200 closes, or SSO has no close at d; else 1.5.
- E_tgt(d) = min(E_raw(d), cap(d)). Fewer than 21 SPY closes: E_tgt = 0.
- **Band (stateless replay):** over the decision dates inside the last 500 rows of the view (`shared.positions.MAX_LOOKBACK`),
  plus today, start with held = round(E_tgt / 0.25) x 0.25 at the first date. Then at each date: if |E_tgt − held| ≥ 0.25,
  held = round(E_tgt / 0.25) x 0.25; and in any case held = min(held, cap(d)). Clip held to [0, 1.5]. Same answer on the Pi
  (3 years kept) and in the backtest, because both replay the same 500 rows.
- Weights: held ≤ 1: SPY = held, SHY = 1 − held. held > 1: SSO = held − 1, SPY = 2 − held. If SHY has no close, the SHY part is
  cash. Tickers come from role helpers, never string literals: `etf("broad_index")`, `etf("short_bond")`,
  `leveraged_etf("broad_index_2x")`.
- Between steps the target is unchanged; the engine trades weight drift back each week (normal).
- No parameter search: 0.16 (about SPY's long-run volatility), 20 days, 1.5, the 200-day test and 0.25 are fixed here.

## Universe and safety changes
- `shared/universe.py`: `LEVERAGED_ETF_ROLES = {"broad_index_2x": "SSO"}`, `leveraged_etf(role)`, `is_leveraged_etf(t)`;
  SSO joins `ETFS`/`TRADABLE`/`ALL_SYMBOLS`, NOT `ETF_ROLES`.
- `shared/limits.py`: `MAX_WEIGHT_LEVERAGED_ETF = 0.50` (owner-approved 2026-12-22, comment quotes the approval), enforced in
  `validate_weights()`. A 50% SSO + 50% SPY book is 1.5x, the most any strategy can hold.
- Agents can't use it: `research/agent/checks.py` rejects agent code that names `leveraged_etf`, `LEVERAGED_ETF_ROLES` or
  `is_leveraged_etf` as imports, plain names or attributes (e.g. `universe.leveraged_etf`); `research/agent/session.py` sends back (unlogged, like `_ran_stocks`) any run whose average weights hold a
  leveraged ETF. Tests for both. The agent brief doesn't mention SSO.
- Data: fetch only SSO (`research.data.fetcher`; no full refresh, so the unchanged-benchmark check stays clean), run `research.data.checks`, look at splits. Confirm benchmark and ETF-round figures
  are unchanged after adding SSO (`run_benchmarks` output identical; trials 2-10 unchanged).
- **Not for paper or live.** Before that, separately and with the owner: risk-reducing orders allowed during the 3% daily-loss halt
  and 15% drawdown pause; `plan_orders()` re-validating a drifted SSO weight above 0.50 after the turnover cap would block all
  orders (`live/risk/layer.py`); gate 2's reviewer prompt rejects leverage (`research/agent/reviewers.py`); the next `live-v*`
  release makes the Pi's `check_fresh` require an SSO price (the Pi update fetches new symbols first).

## Deep history (1962-2005, report only)
- `research/data/deep_history.py`: add a synthetic SSO column: daily return = 2 x r_SPY − rf − 0.009/252, where r_SPY is the
  deep panel's SPY total-return series and rf the same daily T-bill rate the SHY stand-in uses; open = close as for the others.
  Add a version stamp to `snapshot()`'s cache key; update `tests/test_deep_history.py`.
- **Cross-check, fixed now:** the same formula on real SPY (adjusted close) and ^IRX vs real SSO, from SSO's first full month
  (July 2006) to 2023-12-31, visible data only. Pass = CAGR gap ≤ 0.5%/yr and daily-return correlation ≥ 0.99. If it fails, the
  deep result is labelled "unverified"; the 0.9% fee is not refitted.
- 1987 note in the report: the deep panel fills at the close (open = close), so a cut decided on Friday 16 Oct 1987 fills after
  Monday's −20% day. That day reflects the earlier exposure plus a one-day delay.

- Parity test: the rule's weights on a view cut to the last 756 rows equal those on the full history, on many dates.

## Runner (`research/run_vol_managed_lev.py`) and report (`research/trials/vol_managed_lev.md`)
- Research 2007-2019 and validation 2020-2023 through `research.engine.backtest` with normal costs; `research.agent.rules.screen`.
- Controls, reported only, not logged as trials, never promotable: (a) the same rule with the cap 1.0 everywhere; (b) constant
  exposure equal to the rule's own average held E in that period (E = w_SPY + 2 x w_SSO), same SPY/SSO/SHY build, weekly, same
  costs. Both run on research, validation and deep history.
- Report: per period CAGR, worst fall, Sharpe, turnover, cost drag, average and time-share of E levels, calendar years, the
  cross-check, the deep result, the 1987 note, the verdict, and `SURVIVORSHIP_NOTE`.
- Log one trial with `log_trial()` (real class path), whatever happens; extra: controls, deep result, cross-check, verdict tier,
  owner-approval quote.

## Verdict, fixed now
- **PASS** (earns only an owner gate-1 decision): the screen passes in both periods; validation CAGR ≥ SPY's + 0.5%/yr; CAGR above
  both controls in both periods; and, with the cross-check passed, the deep result beats buy-and-hold on CAGR with a worst fall
  no deeper.
- **INTERESTING BUT NOT ENOUGH**: Sharpe above buy-and-hold in all three periods and CAGR above control (a) in all three, but a PASS
  condition fails. No gate 1, no retuning. If the cross-check failed, this tier is labelled "deep result unverified".
- **FAIL**: anything else.
Either way, no variants of this rule are tested on 2007-2023 afterwards.

## Expected weak spots (before results)
Calm-then-crash markets (Feb 2018, Aug 2015) catch it at high exposure; the 2020 rebound with sigma20 still high; SSO decay in
choppy markets and financing near 5% in 2023; the luck bar at gate 1 rises with each trial (42 after this one).
