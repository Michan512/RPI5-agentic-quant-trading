# Plan D3 (frozen 2026-12-23): leverage only in recoveries, leverage only in recoveries (design on 1926-2005, at most one run on 2007-2023)

**Review:** Gemini 4 Neon, two rounds. Round 1 CHANGES (6: kill test 3 rebuilt since D3's levered days are a subset of C2's;
per-period leave-out; explicit S&P cross-check inputs; drifted sleeves and calendar-time costs/annualisation; latest-date ties,
no ticker literals, parity at 504/~750 rows; separate daily French loader), all accepted. Round 2 CHANGES (3: log the design row
unconditionally; null on the weekly grid; one cost formula), all accepted. Frozen; nothing tuned after. Reference code:
`research/data/french.py`, `research/design_round/stacking.py` (previous design stage, same conventions),
`research/strategies/vol_managed_lev.py` (SPY+SSO strategy), `shared/strategy.py`.

## Context
- Owner goal: a rule that beats buy-and-hold SPY. Pass screen (fixed): in research 2007-2019 AND validation 2020-2023, CAGR
  above SPY (total return) and above 5%, worst daily fall no deeper than SPY's, one-way turnover <= 300%/yr; 6 bp per side,
  next-open fills. Then gate 1 on a locked 2024+ holdout (owner's OK), then paper trading.
- 52 trials logged. Price-only timing (trend, vol targeting) cut drawdowns but never added return over SPY; vol-managed SPY up
  to 1.5x via SSO (2x ETF, 50% cap) failed (it sat at low exposure during the 2020 rebound). A pre-2006 design round found that
  synthetic 2x costs about 1.63%/yr over bills (0.90% fee + 0.73% measured tracking gap vs real SSO).
- This idea was the reserve of a research meeting (two of three colleagues for, one against: "few episodes; if 2024+ has no
  recovery it equals SPY"). The owner chose to run it. The economic story: expected equity returns are highest after large
  falls (high risk premia, forced sellers, mean reversion of valuation), and confirmation by the 200-day average avoids
  levering into the middle of a crash.
- Leverage is research only: SSO can't go live until the risk layer lets exposure be cut during a halt (recorded owner rule).

## Rule (all numbers fixed now, chosen from convention and the Pi's 3-year data window, not from data)
Market index I(t) = total-return index. Weekly decision at the close of the last trading day of each week, applied from the
next trading day.
- H(t) = max of I over the last 504 trading days including t (expanding window while fewer rows exist) (2 years; a 3-year window would not fit the Pi's 756-row view with
  the 200-day warm-up). d*(t) = the LATEST date achieving that maximum (a revisit of the high disarms).
- **Armed(t)** = min of I over [d*(t), t] <= 0.80 x H(t) (a fall of at least 20% from the 2-year high has happened since that
  high). Stateless: computable from the last 504 rows, so live and backtest agree; it disarms automatically at a new 2-year high.
- **Levered(t)** = Armed(t) and I(t) > its 200-trading-day simple average. Levered -> 1.5x (50% SPY + 50% SSO), else 1.0x (100%
  SPY). No other state.

## Design data (trimmed at parse to <= 2005-12-31)
- Ken French daily factors (F-F_Research_Data_Factors_daily, 1926-07-01 on): market total return m = Mkt-RF + RF; RF daily bill.
  A separate daily download/load pair in `research/data/french.py` (same trim-at-parse discipline; daily dates YYYYMMDD);
  `french.FILES` and `french.download()` stay unchanged (tests/test_french.py asserts them).
- Cross-check: deep-history S&P 500 total return 1962-2005: `close[etf("broad_index")]` and forward-filled
  `close[ref("yield_3m")]` from `deep_history.build_panel()`, bill from the previous day's ^IRX converted with
  `bey_from_discount` (as in `research/design_round/stacking.py`), run through the same two-sleeve simulator with c = 1.63%/yr.
  The panel's built-in 2x column (fee only) is not used.
- SSO cost over bills c = 1.63%/yr, accrued by calendar time on the 2x sleeve (next bullet). Stress: c + 1.50%/yr before
  1990-01-01, c + 0.50%/yr from 1990.
- Two sleeves with daily-drifting weights between weekly rebalances: market sleeve earns m; 2x sleeve earns 2m - rf - c x
  (calendar days since the previous trading day)/365.25 (Ken French daily includes Saturday sessions to 1952, so costs accrue by
  calendar time). 1.5m - 0.5rf - 0.5c is only the return on a just-rebalanced day. Weekly rebalancing back to target; cost 6 bp
  per side on |target - drifted weights|. CAGR and turnover/yr annualise by calendar years ((end - start).days / 365.25), as
  research/engine/metrics.py does.
- Warm-up: H uses an expanding window until 504 rows exist; evaluation starts 1927-07-01.

## Controls and null
- Market (1x, no cost). C1 always 1.5x. C2 trend 1.5x: levered whenever I > 200-day average (no arming). C3 armed-only:
  levered whenever Armed (no 200-day confirmation).
- Random-placement null on the same weekly grid: take the rule's levered episodes as maximal runs of levered WEEKS over
  1927-2005; place runs of the same lengths at random non-overlapping start weeks within 1927-07..2005-12, with at least one
  unlevered week between runs (1,000 draws, fixed seed 20261222); same simulator and cost model.
- Report: each levered episode (start, end, days, market return in it, rule minus market), time levered, turnover, and the
  same table on the S&P 1962-2005 cross-check.

## Periods
1927-07..2005-12 (full), 1927-07..1949-12, 1950-1979, 1980-2005; S&P cross-check 1962-2005.

## Logging
The design row `design_d3_recovery_lev` (`extra.kind="design"`, `results={}`, kill-test outcomes, candidate) is logged by the
design stage unconditionally, pass or fail, before any 2007-2023 code is written (gate 1 counts every row in n_trials).

## Kill tests (all must hold, else no 2007-2023 run)
1. CAGR above the market in each of the four French periods and on the S&P 1962-2005 cross-check.
2. Worst daily-close drawdown no deeper than the market's in each of those five.
3. The pieces add (over 1927-2005): CAGR above C3; Sharpe (excess of rf) above both the market's and C2's; and mean excess
   return over the market per levered day above C2's (D3's levered days are a subset of C2's, so raw CAGR vs C2 is not the test).
4. Not luck of placement: excess CAGR over the market (1927-2005) above the 90th percentile of the random-placement null.
5. No single episode carries it: within 1927-2005, set Levered = False on the episode with the largest excess (rule minus
   market) and re-simulate: CAGR still above the market over 1927-2005. Separately, within 1950-2005, drop that period's
   largest-excess episode the same way: CAGR still above the market over 1950-2005.
6. Cost stress: still above the market over 1927-2005 and 1980-2005.
7. Turnover <= 300%/yr one-way.

## If it passes: one 2007-2023 trial
`research/strategies/recovery_lev.py`, class `RecoveryLev` (no-argument), weekly, SPY close as I (split/dividend adjusted
closes from the panel), weights {SPY: 1.0} or {SPY: 0.5, SSO: 0.5} via etf("broad_index") / leveraged_etf("broad_index_2x")
(no quoted ticker strings: gate 1 check 1); SSO missing or fewer than 200 closes -> 1.0x; same expanding H up to 504 rows.
Report carries shared.universe.SURVIVORSHIP_NOTE. Runs through the normal screen on
research and validation once, logged as a trial. Nothing tuned afterwards. A live-vs-backtest test proves 504-row and ~750-row views
give the same weights as the full history.

## Risks
- Few episodes (about 12-15 armed episodes in 1927-2005); tests 4-5 target exactly this. 1930-1932 bear-market rallies are the
  hardest stress (armed, and above the 200-day average at times).
- 2x ETF path effects are inside the daily compounding of the sleeve; real SSO tracking gap is in c.
- French market is CRSP value-weighted, not the S&P 500; the S&P cross-check covers 1962-2005.
- 2007-2023 has two or three recoveries (2009, 2020, 2023) so the trial is not trivially equal to SPY; the holdout may have none
  (then it ties SPY and fails gate 1's beat-SPY bar; accepted).

Kill test 2 uses a 1e-12 tolerance. The null keeps at least one unlevered day between placed episodes.

## Verification
Unit tests on synthetic series: Armed/Levered timing (no look-ahead; decision at week end, applied next day), stateless
equivalence (504+200-row tail vs full history), cost and drift accounting, episode extraction, null reproducibility, trim at
parse (> 2005 rows never stored). Full test suite before commit.
