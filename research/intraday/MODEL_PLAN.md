# Day-trading model (round 2): plan

Owner decision (2026-12-07): build one machine-learning model on the 1-minute data and test it with the
same honesty as round 1. Every rule below is fixed before any result is seen; any change is a new trial.

**Question:** can a model find intraday moves big enough to beat the ~0.12% round-trip cost, often
enough to beat buy-and-hold SPY? Round 1 (trials 32-35) found about zero edge before costs for four
fixed setups. Claude's expectation: a small real signal, too small to pay the costs.

## Data and periods

- Universe, bars, costs, slots and the 15:55 flat: exactly as round 1 (`PLAN.md`,
  `universe_2016_alpaca.json`, `research/intraday/engine.py`, `research/intraday/settings.py`).
- Research 2016-2019, validation 2020-2023, holdout 2024+ locked (loader).

## Rows, features, target

- **Decision times:** 10:00, 10:30, ..., 15:00 New York time (11 a day). Early-close days: none.
- **Row:** one (symbol, day, decision time T). At T everything strictly before T is known: the bars with a
  start time before T. The trade, if any, fills at the open of the first bar at or after T, and only if that
  bar starts before 15:55.
- **Price at time t**, p(t): the close of the symbol's last bar that starts before t (NaN if none today).
- **Features** (all from data before T; previous days allowed):
  - own returns: p(T)/p(T-k) - 1 for k = 5, 15, 30, 60 minutes; p(T)/open(09:30) - 1; overnight gap
    open(09:30)/previous close - 1; previous day's close-to-close return;
  - VWAP distance: p(T)/VWAP(bars before T) - 1;
  - position in today's range so far: (p(T) - low)/(high - low);
  - relative volume: today's volume before T / the average of the same quantity over the previous
    20 session days (NaN with fewer than 5 such days);
  - volatility: standard deviation of today's 1-minute log returns before T; standard deviation of the
    previous 20 daily close-to-close returns;
  - minutes since the open (T - 570);
  - market context: SPY and QQQ's 15- and 60-minute returns, return since the open and VWAP distance at
    the same T.
- **Target:** forced-flat price (15:55 open, as round 1) / entry price - 1, before costs. For training only,
  clipped to [-5%, +5%].

## Model and walk-forward

- XGBoost regressor, settings fixed: 300 trees, depth 4, learning rate 0.05, subsample 0.8, column sample
  0.8, min child weight 100, `hist` tree method, seed 0. No tuning at any point.
- **Walk-forward by month:** to predict month m, train on every row from 2016-01 to the end of month m-1
  (expanding window), with at least 12 months of training. So predictions start in January 2017; the
  research score covers 2017-2019 (3 years) and validation 2020-2023 (4 years). Validation months use a
  model trained only on earlier months, as in live trading.

## Trading rule

- At each decision time, the symbols whose predicted return is **above 0.25%** (about twice the
  round-trip cost) are candidates. Each symbol trades at most once a day (its first qualifying time).
- Slots as round 1: 25% of start-of-day equity each, at most 4 a day, each dollar once a day. Earlier
  decision times take slots first; at the same time, the higher prediction first.
- Hold to the 15:55 flat. Costs 1 + 5 bp per side, every result also at double cost.

## Screen (both periods, after costs)

- CAGR above buy-and-hold SPY and above 5%/yr;
- a profit in at least 2 of the 3 research years (2017-2019) and at least 3 of the 4 validation years;
- CAGR above the exposure-matched intraday hold (round 1's timing benchmark);
- above 5%/yr at double cost.

Logged as **one trial** (`intraday_xgb_v1`), only after the owner has seen the results.

## Diagnostics (reported, not judged)

- Out-of-sample **rank correlation** between predicted and actual returns, by month: mean and share of
  months above zero (does the model predict anything at all?).
- Average realised return of the top 1%, 10% and bottom 10% of predictions, before costs, vs the 0.12% cost.
- Edge per trade before costs; trades per year; days with a trade.

## Known limits

- Same as round 1 (next-bar fills, split-only adjustment, 15 missing names).
- Rows of the same day are not independent; the rank correlation is averaged by month, not pooled.
