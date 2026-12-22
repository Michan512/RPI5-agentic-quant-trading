# Plan: arm B, 100%-invested sector momentum designed on Ken French data 1926-2005

Fixed before any design data is built or any return is computed. Written 2026-12-22 after a panel (Claude Opus 5.6 high,
Gemini 4 Carbon high) on changing direction after trial 42. Context: `research/trials/daily_review.md`.

**Panel result.** Round 1: both CHANGES (Opus: stacking SSO + Treasuries; Carbon: this sector arm). Round 2: Opus #1 agreed after
two accepted changes (drop low-volatility R3; fix warm-up and buffer replay). Gemini hit its quota; the owner said "use opus as
the second reviewer, keep going", so a second, independent Opus 5.6 reviewed: CHANGES, 7 points, all accepted below. The
stacking arm (A) is **dropped**: passive 2020-2023 prices already show 50% SSO + 50% IEF at about 8%/yr vs SPY 12%.

**Owner basis.** After trial 42 the owner wrote: "no, others have done and complete it before, you can also do that, keep
thinking and figure a way out ... you can take a step back and change the direction if you want, whether is machine learning
model or whatever". Using pre-2006 data to *choose* a candidate (not to judge it) is read from that; it's an inference and
is reported to the owner as one. Pre-2006 results never enter `results`, the screen or the gates.

## Why this arm
Every daily trial was designed and chosen on 2007-2023 (PBO 51% for ETF-only trials). Ken French's industry data (1926-2005)
has never been used in this repo. Industry momentum is one of the best-documented effects (Moskowitz & Grinblatt 1999). Earlier
sector trials 4 and 9 are related (momentum on the same ETFs) but parked 25% in SHY and used a 200-day market filter that moved
to bonds; this arm is always 100% in stocks, so it can't miss a rebound by sitting out. Low-volatility ranking was dropped: it
is nearly trial 10, whose 2007-2023 result is known.

## Data (`research/data/french.py`, raw files in `research/data/raw/french/`, gitignored)
- Ken French data library (public, free): "49 Industry Portfolios" monthly (value-weighted returns, number of firms, average
  firm size) and "Fama/French 3 Factors" monthly (Mkt-RF, RF). Only months 1926-07 .. 2005-12 are read; later rows are dropped
  on download, before anything is saved: only trimmed CSVs (1926-07..2005-12) are written to disk, the zips are not kept. A test
  checks no saved row is after 2005-12. Missing codes −99.99 and −999 are missing.
- Mapping to the 9 sector ETFs in `shared.universe.SECTOR_ETFS`, fixed here (pre-2018 GICS; SPDR XLK held telecom, XLF held
  real estate until 2016):
  - XLP: Agric, Food, Soda, Beer, Smoke, Hshld
  - XLY: Toys, Fun, Books, Clths, Txtls, Autos, Rtail, Meals, PerSv
  - XLV: Hlth, MedEq, Drugs
  - XLB: Chems, Rubbr, BldMt, Steel, Gold, Mines, Paper, Boxes
  - XLI: Cnstr, FabPr, Mach, ElcEq, Aero, Ships, Guns, Trans, BusSv, Whlsl
  - XLE: Oil, Coal
  - XLU: Util
  - XLK: Hardw, Softw, Chips, LabEq, Telcm
  - XLF: Banks, Insur, RlEst, Fin
  - left out: Other
- Sector return in month m = cap-weighted mean of its industries' returns, weights = firms x average size from the row for
  month **m−1** (known before month m whatever the file's timing convention); industries with missing data drop out that month.
  A timing test is reported (does cap(m)/cap(m−1) track return(m−1) or return(m)?), for information only.
- **Checks (stop the arm if either fails):** the cap-weighted mix of the 9 sectors vs the FF market return (Mkt-RF + RF),
  1927-2005: monthly correlation ≥ 0.99, and the gap in annualised mean return ≤ 0.5%/yr ("Other", ~a few % of the market,
  is left out, hence 0.5 rather than 0.3).

## Candidates (monthly, always 100% in 4 sectors at 25% each)
- **R1:** at each month-end, rank sectors by 12-1 momentum (compounded return over months t-11 .. t-1, skipping month t);
  hold the top 4 next month.
- **R2:** R1 with a buffer: a held sector stays while it ranks in the top 6; empty slots go to the best-ranked sectors not held.
  Stateless: replay from 18 months back (start = R1's top 4 at that month), so it needs 31 months of prices (the Pi keeps 36).
  With fewer than 31 months, replay from the first month with a rank (this covers 2007 to mid-2008 in the ETF run).
- Ranks use completed months only. Before a rank exists (fewer than 13 month-ends): equal weight in all 9 sectors.
- Cost on the design set, matching the engine: 6 bp (1 bp fee + 5 bp slippage) on every buy and every sell, i.e. 2 x one-way
  turnover x 6 bp; the stress test doubles it (12 bp a side). The monthly trade back to 25% after drift counts as turnover.

## Selection on 1927-2005 (fixed now)
A candidate qualifies if, after costs: CAGR above the FF market over 1927-07..2005-12 AND in both halves (1927-07..1965-12,
1966-01..2005-12); worst fall no deeper than the market's; one-way turnover ≤ 250%/yr; CAGR at doubled cost (12 bp a side) above the market.
Pick the qualifier with the higher Sharpe (rf = 0, like the engine); tie -> R2 (less trading). None -> stop the arm, no
2007-2023 run.

## Logging and counting
Each candidate's design result is logged with `log_trial_record(results={}, extra={"kind": "design", "arm": "sector_rotation",
...design metrics})`: it counts in gate 1's n_trials, stays out of the Sharpe spread, is skipped by `run_overfit` and is tagged
in the agent's trial history (like intraday rows).

## The one 2007-2023 trial
The selected rule as `research/strategies/sector_rotation.py` on the 9 sector ETFs (25% each, within the 25% cap), monthly,
through `research.engine.backtest` and `research.agent.rules.screen` (beat SPY and 5%, worst fall no deeper, turnover ≤ 300%,
both periods). In 2007 the 12-1 rank needs a December 2005 close that the data lacks, so it holds the 9 sectors equally until a
rank exists (stated in the report). **Completed month (ETF code):** the strategy can't see the next date, so the month of the
last visible row counts as completed if the view holds at least 15 of its trading days (a scheduled month-end call); otherwise
(e.g. the first call of a window, 2007-01-03 or 2020-01-02) the previous month-end is the latest. Tests cover both cases and a
36-month view vs the full history. Controls, reported only: equal-weight 9 sectors monthly, and SPY. Logged as a trial
whatever happens. Report `research/trials/sector_rotation.md` with SURVIVORSHIP_NOTE and the note that the planner (an LLM)
knows general market history after 2023, so a later holdout result is weaker evidence. **2007-2023 is not a clean test for
this arm:** trials 4 and 9 used the same 12-1 signal on the same nine ETFs (validation +6.2% and +5.3% vs SPY +12.1%), and
dropping their SHY slice and market filter was partly motivated by those results; the report says so. No gate 1 without the owner. No variants
on 2007-2023 afterwards.

## Expected weak spots
Momentum crashes at sharp market turns (2009); concentration in 4 sectors; sector ETFs' worst fall can exceed SPY's (2008
financials); 2007-2023 was led by tech, which momentum may or may not catch in time.
