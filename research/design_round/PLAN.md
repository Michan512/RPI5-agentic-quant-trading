# Plan: research meeting 2026-12-22, two designs on pre-2006 data, at most two runs on 2007-2023

Fixed before any data for these designs is downloaded or run. Source: a research meeting of three colleagues (Gemini 4 Neon,
two Claude Opus 5.6) plus the planner, two rounds (ideas, then swap and rank). Owner: "keep researching ... get idea from other
agents as well, and swap ideas/plan, neural network is also an option". Disclosure: the two Opus colleagues read a file naming
holdout outcomes in round 1 (MISTAKES #22); the final choice below follows the round-2 rankings, where the clean-context
reviewer (Neon) and both Opus colleagues agreed on D1 and two of three on D2. Every Claude subagent also receives CLAUDE.md
(which names holdout outcomes) from its harness, so only the Gemini reviewer is fully clean.

**Review (round 1):** Gemini 4 Neon and a Claude Opus 5.6 reviewer, both CHANGES (7 + 13 points, overlapping; all accepted
and folded in below). Round 2: Opus CHANGES (4 small points) and Neon CHANGES (4 points), all accepted;
the plan is frozen here (two rounds). Implementation notes from Neon: loaders in research/data/, completed months only,
forward-fill ^IRX, one no-argument Strategy class per 2007-2023 candidate.

**Dropped by the meeting:** trend-filtered 1.5x alone (sits in cash, misses rebounds), turn-of-month leverage (~1,200%/yr
turnover), industry net alone (relearns failed sector momentum), stock ideas (gate 1 runs only on the ETF panel; stock data only
from 2016), exposure GRU and vol-compression leverage (variants of the failed trial 42), cross-asset breadth rotation (the
failed dual-momentum family). **Reserve:** leverage only in recoveries (split vote; hindsight risk).

**Rules for this round:** every design candidate is logged as a design row (`extra.kind = "design"`, no results). At most two
candidates go to 2007-2023, one from D1 and one from D2, and only if they pass their kill tests below. Nothing is tuned after.
A pass on 2007-2023 still needs gate 1 (owner's OK) and paper trading. D1 holds SSO, which can't go live until the risk layer
lets exposure be cut during a halt (owner decision, recorded).

## D1: return stacking (50% SSO + 50% trend sleeve)

**Data (all trimmed to <= 2005-12 when parsed):** deep-history daily S&P 500 total return (1962-2005, existing); daily ^TNX
(10y yield) and ^IRX (13-week bill, discount basis) from the existing deep-history files, sampled at month end; gold monthly USD
(datasets/gold-prices, World Bank Pink Sheet from 1960: monthly AVERAGE prices). No commodity slot: no free futures
total-return history was found, and spot prices lack roll yield (meeting rule: drop it rather than use spot).

**Bills:** month-end ^IRX converted from discount basis to bond-equivalent yield, held for the next month (rate known at the
start of the month). **Synthetic SSO (daily):** 2 x S&P daily total return − daily bill rate (bond-equivalent, previous day) −
cost, cost = 0.90% fee + 0.73% measured gap to real SSO (trial 42 cross-check) = 1.63%/yr. Stress: +1.50%/yr before 1990, +0.50%/yr
from 1990 (wider funding spreads in the high-rate era). The deep-history panel's own 2x column (fee only) is not used.

**Treasury return (monthly):** a 10-year par bond bought at month-end yield y0, valued a month later at the month-end yield y1
with 9 years 11 months left, semiannual coupons, exact: return = (1 + y1/2)^(1/6) x ((y0/y1)(1 − (1 + y1/2)^(−20)) +
(1 + y1/2)^(−20)) − 1 (dirty price, coupon accrual included); a unit test checks y1 = y0 gives (1 + y0/2)^(1/6) − 1. **Fees:** gold slot 0.40%/yr (GLD), Treasury slot 0.15%/yr (IEF), charged monthly in design.

**Rule (monthly, month-end decision, applied to the next month):** 50% synthetic SSO (≈1.0x S&P), 25% gold slot, 25% Treasury
slot. A slot holds its asset if the asset's trailing 12-month return beats the bills' trailing 12-month return, else bills.
Gold's signal uses prices lagged one extra month (monthly averages). Weights reset monthly.
- V0 control: both slots always held. V0B: V0 with V2's brake.
- V1 main: trend sleeve.
- V2 brake (Neon): as V1, but while the S&P total-return index is below its 200-trading-day average at month end, the SSO half
  is held as plain S&P (1x).

**Design periods:** 1973-01..2005-12, halves 1973-1989 and 1990-2005, plus 1981-2005 and 1975-2005 (US citizens could own gold
only from 31 Dec 1974). Monthly portfolio returns; the SSO leg compounds daily within the month; 6 bp per side on monthly weight
changes.

**Kill tests (all must hold).** Candidate = V2 if it passes, else V1 if it passes, else none (rule, not result).
1. CAGR above the market (S&P total return) in both halves, 1981-2005 and 1975-2005.
2. Worst month-end drawdown no deeper than the market's over 1973-2005 and 1975-2005, also with gold's monthly return deviations
   scaled up by 1.22 (≈ sqrt(3/2), undoing the variance lost to monthly averaging).
3. The filter adds: V2 beats V0B (V1 beats V0) over 1973-2005 on both CAGR and Sharpe.
4. Still above the market over 1973-2005 at the cost stress.
5. Each slot's return over bills (after its fee) is positive in 1973-2005 and 1981-2005, and the candidate still beats the
   market over 1973-2005 with the gold slot set to bills.

**2007-2023 run (once, if a candidate survives):** SSO 50%, GLD / IEF slots, SHY as the bills asset; the hurdle for each slot is
^IRX (bills, not SHY); signals from the ETFs' month-end closes (12 month-ends; GLD has true closes, so no extra lag). Until a
slot's first 12-month signal exists (January 2007 only), that slot holds SHY. V2's brake from SPY's 200-day average. Normal
screen. Reported beside it: the same portfolio with an always-held sleeve, and 100% SPY.

## D2: neural style/sector tilt (no SSO)

**Assets (design):** 9 sector portfolios from the Ken French 49 industries (existing `SECTOR_MAP`, value-weighted, weights
lagged one month, as in trials 43-45) and 4 style portfolios from "6 Portfolios Formed on Size and Book-to-Market (2 x 3)",
value-weighted: BIG LoBM (≈ IWF), BIG HiBM (≈ IWD), SMALL HiBM (≈ IJS; note it holds far smaller stocks than IJS), and the three
SMALL portfolios combined with lagged cap weights (number of firms x average firm size) (≈ IWM). Market = Mkt-RF + RF.
13 assets, monthly, 1927-2005.

**Features at month end t (12-month lookbacks, so they exist from January 2007 on the ETF data and fit the Pi):** per asset:
return relative to the market over 1, 3, 6 and 12 months; 12-month volatility of monthly returns; 12-month beta to the market;
each standardised across the 13 assets that month. Market state (same for all assets): market 12-month return, drawdown from
its 12-month high, 12-month volatility, dispersion of the 13 assets' 12-month returns; standardised with means and scales fitted
on the training rows only and frozen with the model. **Target:** next month's return minus the 13 assets' cross-sectional mean that
month, divided by their cross-sectional standard deviation. A row belongs to a split only if its target month is inside the split.

**Models (numpy only; no torch or sklearn):** (a) NN: MLP, 2 hidden layers of 16 units, ReLU, MSE loss, hand-written Adam
(lr 1e-3, decoupled weight decay as in AdamW), 200 epochs, batch 256; weight decay (weights only, not biases) chosen from {0.01, 0.1, 1} on
1980-1989 by mean monthly rank correlation (IC); average of 20 seeds. (b) Linear twin: ridge on the same inputs, closed form,
alpha chosen from {0.01, 0.1, 1} x n_train the same way. (c) Baseline: 12-month relative return rank. Training rows: target
months 1929-1979; selection: 1980-1989; design test: models refit on target months 1929-1989, frozen, scored on 1990-1997 and
1998-2005 (disjoint); final refit on target months 1929-2005, frozen (weights and scalers saved) for 2007-2023.

**Portfolio:** 60% market + 40% in the top 4 assets by score (10% each), monthly; a held asset stays while ranked in the top 6.
Holdings are replayed from flat over the last 11 formation months, or as many as exist (1 at the end of January 2007, 11 from
the end of November 2007), the same in design, backtest and on the Pi (which keeps 3 years). Month-end series use completed
months only (a month counts once a later trading day exists). Costs 6 bp per side; ETF fees charged in design too (sectors and
market 0.10%/yr, style funds 0.20%/yr).

**Kill tests, each window (1990-1997, 1998-2005), after costs, CAGR unless stated:** the NN portfolio must beat (i) the market;
(ii) the linear-twin portfolio by at least 0.5%/yr; (iii) the baseline portfolio; (iv) before costs on both sides, the 95th
percentile of 1,000 random top-4 portfolios with the same structure and buffer (seed 0; each random portfolio draws one fixed
score matrix, so its replay sees consistent past scores); (v) a static 60% market + 40% equal-weight-13 mix; and (vi) at doubled
cost (12 bp) still beat the market; with (vii) a worst month-end drawdown no deeper than the market's over 1990-2005 and (viii)
turnover ≤ 300%/yr. Candidate = the NN if it passes (i)-(viii), else the linear twin if it passes (i) and (iii)-(viii), else D2 stops.

**2007-2023 run (once, if a candidate survives):** the 9 SPDR sector ETFs + IWF, IWD, IJS, IWM, market = SPY, month-end closes,
the frozen model and scalers; 100% SPY until the first formation (end of January 2007). Normal screen. Reported beside it: the
baseline portfolio and the pass rate of 1,000 random top-4 picks (no-skill null).

## Logging and counting
Design rows: D1-V1, D1-V2, D2-NN, D2-linear (4 rows, `kind: design`). At most two trials on 2007-2023, logged whatever happens.
Each 2007-2023 trial counts in gate 1's n_trials and Sharpe spread like other daily strategies.
