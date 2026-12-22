# Daily strategies: why trials 1-31 failed, and what to change

**Status:** reviewed by Gemini 4 Neon on 2026-12-22 (verdict CHANGES; all 8 changes accepted and included below). Part A waits for owner decisions. **This file names holdout outcomes, so it must never be put into an agent prompt.**

Written 2026-12-22 from the trial log (`research/trials/trials.jsonl`), gate log (`research/gates/gate_log.jsonl`), reports in
`research/trials/` and each trial's lesson. Research = 2007-2019, validation = 2020-2023, holdout 2024+ (3 attempts used).
SPY: research +8.7%/yr, worst fall −55.2%; validation +12.1%, −33.7%; gate-1 holdout bar +17.3%/yr, worst fall −18.8%.

## What happened

**1. Stock-holding rules (trials 1, 12-18) looked strong only because of the universe.** The 19 stocks are today's winners, so
equal-weighting them made +21.7%/yr in research. Momentum on them made +22-30%. This is hindsight, and new agent ideas have been
ETF-only since 2026-11-30. Two of them (13, 18) still reached gate 1 and beat SPY on the holdout (+30.9%, +33.6% vs +17.3%), but
failed on a worst fall deeper than SPY's (−23.8%, −22.4% vs −18.8%) and a deflated Sharpe just under 0.95 (0.937, 0.949). PBO:
across all trials 14%, but that ranking is held up by the same survivorship bias in every period.

**2. ETF/SPY timing rules (23 trials) traded return for smaller falls, and the falls they avoided were mostly 2008.**
- Median excess over SPY: 0.0%/yr in research, **−5.4%/yr in validation**. Only 3 of 23 beat SPY in both periods, by 0.2-1.3
  points (19, 22, 23); trial 22 then failed gate 1 (14.3% vs 17.5% on the holdout).
- Median cut in the worst fall: 29 points in research (2008) but only 7 in validation. Trend and stop signals were too slow for
  the 2020 crash and rebound, and in 2022 stocks and bonds fell together, so bonds, the usual "safe" holding, didn't protect.
- Median Sharpe 0.67 in research (SPY 0.53) but 0.55 in validation (SPY 0.62).
- The 1962-2005 deep history (report only, unseen by the screen) agrees: the best timing rules (27, 29-31) made +10.6-11.8%/yr vs
  buy-and-hold +10.2%, with worst falls of −33% vs −47% and Sharpe 0.88-0.93 vs 0.73. That is a real risk-adjusted edge from slow
  bear markets (1973-74, 2000-02), but a small return edge.
- PBO for the ETF-only trials is 51%: the research-period winner was no better than a random pick in the other half.

**3. Why this structure can't pass the bar.** Gate 1 needs, on 2024+ (a strong bull market), a CAGR above SPY's AND a worst fall no
deeper than SPY's. A timing rule that holds bonds or cash part of the time earns less than SPY in a bull market almost by
construction. Its edge is a better return per unit of risk, and without leverage a better ratio can't become a higher return.
Lesson 31 says the same: reshaping the exit signal is a tweak of a lagging trend parameter and has been exhausted.

**4. Process notes.** Many agent ideas were variants of one family (trend or stop exits). Their own falsification tests often
weren't reported (21: no static-mix control; 22: no 50/50 control). Holdout attempts went to ideas with thin margins.

## Proposal

**A. A different idea, needing two owner decisions: turn the timing edge into return with modest leverage while calm.** Literature:
volatility-managed portfolios (Moreira & Muir 2017) and leverage-with-trend (Gayed & Bilello 2016, "Leverage for the Long Run").
One pre-registered rule, `spy_vol_managed_lev`:
- Exposure E = clip(0.16 / sigma20, 0, 1.5), where sigma20 is SPY's annualized volatility over the last 20 trading days. If SPY
  closes below its 200-day average, E = min(E, 1.0).
- E <= 1: hold E in SPY and the rest in SHY. E > 1: hold (E - 1) in SSO (2x S&P 500, trading since June 2006) and (2 - E) in SPY,
  so the weights sum to 1 and the exposure equals E.
- Weekly decisions. E is rounded to the nearest 0.25 so it changes only in steps, with no memory needed (the strategy sees only
  prices, and the Pi keeps 3 years). Weights drift between steps and are traded back weekly; turnover is reported against the
  300%/yr cap. sigma20 = standard deviation (ddof 1) of the last 20 daily SPY returns x sqrt(252). Before SSO has prices (June 2006)
  or if it is missing, E is capped at 1.0. No parameter search; 0.16 is about SPY's long-run volatility.
- Evidence: `research.agent.rules.screen` on research and validation (beats SPY and 5%, worst fall no deeper, turnover <= 300%,
  both periods), plus the 1962-2005 deep history. That needs a synthetic 2x series in `research/data/deep_history.py` (2x daily
  total return minus the T-bill rate and 0.9%/yr), a new cache key for its snapshot, updated `tests/test_deep_history.py`, and a
  cross-check of the synthetic formula against real SSO on 2007-2023 before the 1962-2005 numbers are trusted.
- Control: the same rule with the cap at 1.0, run on all three periods and reported beside the trial (trial 8, vol_target_15,
  differs in four other ways, so it is only a secondary reference).
- **Owner decisions first:** (1) add SSO under its own cap, `MAX_WEIGHT_LEVERAGED_ETF = 0.50` in `shared/limits.py`, enforced in
  `validate_weights()`, so no strategy can go above 1.5x; keep SSO out of the agent's `ETF_ROLES` for this first, manual trial (like
  trial 23), and tell the gate-2 reviewers about the cap only if it later reaches them. (2) Accept effective exposure up to 1.5x.
- **Not safe live yet:** the 3% daily-loss halt skips all orders that day, and the 15% drawdown pause stops trading without
  selling, so at 1.5x a fall could block the very trade that cuts exposure while SSO is still held. Before any paper or live use,
  the risk layer would need to allow risk-reducing orders during a halt or pause (an owner decision on `live/risk/`).
- Expected weak spots: sudden crashes start in calm markets (Feb 2020, Aug 2015, the 1987 one-day crash) when E is at its highest,
  so its worst fall could exceed SPY's; leveraged-ETF decay in choppy markets; 2x shares cost about 0.9%/yr.

**B. Process changes that need no new trial:**
- Rewrite the agent's SPY-timing brief (`knowledge.FOCUS_TEXT`) with these lessons, stated generally and saying nothing about the
  holdout: no more exit-signal reshaping; the validation years have no slow bear market, and in 2022 bonds fell with stocks;
  holding bonds or cash drags return below buy-and-hold in long rising markets; and test claims against what the harness
  reports (buy-and-hold, the logged benchmarks, the deep history), since it runs no custom controls. **Done 2026-12-22.**
- A deep-history pre-gate check (deep result must beat buy-and-hold on return and worst fall before a gate-1 attempt) needs the owner,
  must say what happens when a rule uses assets or signals absent from 1962-2005 (their weight drops to cash today), and would have
  to be wired into the automatic submission path (`research/agent/rules.py` or `session.py`), or autonomous sessions skip it.

## Verification
Run the trial through the normal screen (research + validation), log it whatever happens, write its deep-history result into the
report, and compare it with vol_target_15 (trial 8, the same rule capped at 1x) to see what the leverage added.
