# SPY intraday step-out overlay

Plan (fixed before any result): `research/intraday/SPY_STEPOUT_PLAN.md`. Runner: `python -m research.run_spy_stepout`.

## spy_stepout_v1: does not pass the screen (trial 39)

| | Research 2016-2019 | Validation 2020-2023 |
|---|---|---|
| CAGR after costs (1+5 bp) | +14.0% | +6.1% |
| Buy-and-hold SPY | +14.3% | +12.0% |
| CAGR at 1+1 bp | +14.7% | +9.9% |
| CAGR before costs | +15.1% | +11.9% |
| CAGR at double cost | +13.0% | +0.6% |
| Without 5 best step-outs | +12.0% | +3.1% |
| Worst fall (overlay) | -20.1% | -39.3% |
| Worst fall (SPY) | -19.3% | -33.7% |
| Annual volatility | 12.7% | 22.9% |
| Sharpe (rf=0) | 1.09 | 0.37 |
| Step-outs | 31 | 177 |
| Avg trade net | -0.034% | -0.119% |
| Checks failed | beats_spy_and_5pct, drawdown_no_deeper, beats_spy_without_best5, beats_spy_at_double_cost | beats_spy_and_5pct, drawdown_no_deeper, beats_spy_without_best5, beats_spy_at_double_cost |

### Research: calendar years

| | 2016 | 2017 | 2018 | 2019 |
|---|---|---|---|---|
| Excess over SPY | -1.1% | +0.0% | +0.6% | -1.1% |
| Step-outs | 9 | 0 | 19 | 3 |

### Validation: calendar years

| | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|
| Excess over SPY | -10.9% | -2.2% | -5.9% | -3.5% |
| Step-outs | 61 | 23 | 80 | 13 |

## Gain statistics (step-outs)

| Period | n | Mean gross | Mean net (1+5 bp) | t-stat (gross) | Exit reasons |
|---|---|---|---|---|---|
| Research | 31 | +0.086% | -0.034% | +0.66 | {'signal': 25, 'flat': 6} |
| Validation | 177 | +0.001% | -0.119% | +0.01 | {'signal': 139, 'flat': 38} |

## Session counts (2016-2023)

| Count | Days |
|---|---|
| early_close_days | 15 |
| days_no_open_bar | 0 |
| days_no_sigma | 14 |
| days_vix_below | 1304 |
| days_no_vix | 0 |
| days_no_prev_close | 0 |
| days_eligible | 679 |

## Known limits

- Few step-outs in calm years (2017 may have none), so little statistical power.
- 2016-2023 has been used by many trials, and it is generally known when the volatile periods were.
- In a cash account the buy-back uses unsettled money, so settlement rules must be checked before any paper run.

_Survivorship bias: the 19 single stocks are today's large-cap winners picked in 2026 (free data has no delisted stocks), so stock-picking results are biased upwards. The ETF part of the universe has traded continuously since 2006 and is not affected._
