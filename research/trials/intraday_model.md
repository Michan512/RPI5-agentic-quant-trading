# Day-trading model (round 2): walk-forward XGBoost on 1-minute bars

Plan (fixed before any result): `research/intraday/MODEL_PLAN.md`. Runner: `python -m research.run_intraday_model`.

2,125,796 rows (symbol x day x 11 decision times, 10:00-15:00), 21 features. A new model is trained every month on all earlier months (from 2016), so research is scored on 2017-2019 and validation on 2020-2023. Trade when the predicted return to 15:55 is above 0.25%; 25% slots, at most 4 a day; costs 1 + 5 bp per side (0.12% a round trip).

## Verdict: does not pass the screen (trial 36)

| | Research 2017-2019 | Validation 2020-2023 |
|---|---|---|
| CAGR after costs | -9.6% | -15.1% |
| Buy-and-hold SPY | +14.8% | +12.1% |
| Exposure-matched hold (timing benchmark) | -12.3% | -12.2% |
| Double cost | -19.5% | -24.9% |
| No cost (info) | +1.6% | -4.0% |
| Worst fall | -33.5% | -54.3% |
| Sharpe | -0.71 | -0.81 |
| Trades per year | 388 | 409 |
| Days with a trade | 58% | 52% |
| Win rate | 46% | 46% |
| Edge per trade before costs | +0.025% | -0.024% |
| Profitable years | 0 of 3 | 1 of 4 |
| Checks failed | beats_spy_and_5pct, profit_2_of_3_years, above_5pct_at_double_cost | beats_spy_and_5pct, profit_3_of_4_years, beats_exposure_matched_hold, above_5pct_at_double_cost |

## Does the model predict anything? (out of sample, before costs)

| | Research | Validation |
|---|---|---|
| Monthly rank correlation, mean | +0.022 | +0.016 |
| Months with a positive correlation | 72% of 36 | 56% of 48 |
| Average return to 15:55, all rows | -0.015% | +0.003% |
| Top 1% of predictions | +0.244% | +0.824% |
| Top 10% | -0.013% | +0.104% |
| Bottom 10% | -0.025% | +0.000% |
| Days the top 1% comes from | 197 | 99 |
| Share of the top 1% on its 10 busiest days | 53% | 57% |
| Actual trades on those 10 days, average | +0.006% (40 trades) | -0.421% (40 trades) |

For comparison, one round trip costs 0.12%.

**The top-1% figure is not a tradable edge.** Those rows cluster on a few very volatile days (in validation mostly March 2020), when many stocks moved together, so they are far fewer independent bets than the row count suggests. The last three rows were added after seeing the result, to explain it; they are not part of the screen.

### Research: calendar years

| | 2017 | 2018 | 2019 |
|---|---|---|---|
| Model | -0.4% | -24.8% | -1.1% |
| SPY buy-and-hold | +20.5% | -4.6% | +31.2% |

Trades by decision time (minute of day): {600: 613, 630: 178, 660: 136, 690: 54, 720: 52, 750: 35, 780: 21, 810: 17, 840: 16, 870: 18, 900: 21}. Most traded: {'UA': 88, 'NFLX': 78, 'GE': 52, 'AAL': 39, 'APC': 38, 'CMG': 38, 'HAL': 38, 'PXD': 38}.

### Validation: calendar years

| | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|
| Model | -25.3% | +1.8% | -26.4% | -6.9% |
| SPY buy-and-hold | +18.5% | +28.7% | -18.2% | +26.2% |

Trades by decision time (minute of day): {600: 925, 630: 285, 660: 126, 690: 71, 720: 30, 750: 39, 780: 21, 810: 25, 840: 25, 870: 50, 900: 37}. Most traded: {'AAL': 111, 'OXY': 103, 'HAL': 89, 'UA': 70, 'SLB': 61, 'VLO': 59, 'DAL': 59, 'NFLX': 59}.

## Correction (2026-12-08)

The plan said no trades on early-close days, but after-hours bars hid all 15 of them (2016-2023), so they were traded as full days. Fixed in `engine.session_days`. The logged trials and the tables here are unchanged. With those days' trades removed (models not retrained): research -8.7% (before costs +2.5%), validation -15.4% (before costs -4.4%). It still fails.

## Known limits

- Same as round 1: next-minute fills without queueing, split-only adjustment, 15 missing names.
- Rows of the same day are not independent, so the rank correlation is averaged by month.
- This round's stock list is point-in-time (January 2016), so the daily work's survivorship problem is much smaller here. The project-wide note follows.

_Survivorship bias: the 19 single stocks are today's large-cap winners picked in 2026 (free data has no delisted stocks), so stock-picking results are biased upwards. The ETF part of the universe has traded continuously since 2006 and is not affected._
