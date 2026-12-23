# QQQ noise-area intraday backtest (`noise_area_qqq_v1`)

Plan (frozen before any result): `research/intraday/NOISE_AREA_PLAN.md`. Runner: `python -m research.run_noise_area`. Status: **PASS** (trial 55).

> **Paper only:** Passing these checks permits paper trading only; real money still requires the normal promotion gates.

Buy-and-hold source: minute-bar session closes (price only, dividends excluded).

## Verdict against plan conditions

- **Condition 1 (mean gross per trade > 0 in research AND validation):** PASS (research +4.37 bp, validation +9.98 bp)
- **Condition 2 (full-period 2016-2023 CAGR at 1 bp/side > 0):** PASS (+5.8%)
- **Overall:** **PASS**

## Research (2016-2019)

| Variant | CAGR | Sharpe | Worst fall | Trades/yr | Avg gross (bp) | Avg net (bp) | Win rate | Days traded |
|---|---|---|---|---|---|---|---|---|
| v1 (0 bp) | +4.8% | 1.10 | -4.1% | 112.6 | +4.37 | +4.37 | 41.0% | 31.2% |
| v1 (1 bp) | +2.5% | 0.59 | -5.2% | 112.6 | +4.37 | +2.37 | 38.3% | 31.2% |
| v1 (2 bp) | +0.3% | 0.08 | -7.5% | 112.6 | +4.37 | +0.37 | 34.7% | 31.2% |
| v1 (6 bp) | -8.5% | -1.84 | -31.5% | 112.3 | +4.23 | -7.76 | 25.7% | 31.2% |
| long+short (1 bp) | +6.2% | 0.88 | -9.4% | 208.1 | +5.05 | +3.05 | 34.3% | 56.2% |
| control (1 bp) | -0.4% | 0.02 | -18.7% | 246.2 | +2.15 | +0.15 | 53.9% | 97.6% |
| SPY buy-and-hold | +12.5% | 0.98 | -20.2% | - | - | - | - | - |
| QQQ buy-and-hold | +18.1% | 1.07 | -23.1% | - | - | - | - | - |

## Validation (2020-2023)

| Variant | CAGR | Sharpe | Worst fall | Trades/yr | Avg gross (bp) | Avg net (bp) | Win rate | Days traded |
|---|---|---|---|---|---|---|---|---|
| v1 (0 bp) | +11.6% | 2.07 | -3.3% | 115.6 | +9.98 | +9.98 | 47.4% | 32.0% |
| v1 (1 bp) | +9.1% | 1.66 | -3.7% | 115.6 | +9.98 | +7.97 | 45.5% | 32.0% |
| v1 (2 bp) | +6.7% | 1.24 | -4.1% | 115.6 | +9.98 | +5.97 | 43.5% | 32.0% |
| v1 (6 bp) | -2.3% | -0.40 | -12.4% | 115.6 | +10.03 | -1.98 | 37.2% | 32.0% |
| long+short (1 bp) | +12.5% | 1.47 | -5.6% | 219.9 | +7.26 | +5.26 | 42.3% | 60.4% |
| control (1 bp) | -4.1% | -0.17 | -36.2% | 250.2 | +1.56 | -0.44 | 52.2% | 99.4% |
| SPY buy-and-hold | +10.2% | 0.54 | -34.2% | - | - | - | - | - |
| QQQ buy-and-hold | +17.8% | 0.74 | -35.6% | - | - | - | - | - |

## Full period (2016-2023)

| Variant | CAGR | Sharpe | Worst fall | Trades/yr | Avg gross (bp) | Avg net (bp) | Win rate | Days traded |
|---|---|---|---|---|---|---|---|---|
| v1 (0 bp) | +8.2% | 1.62 | -4.1% | 114.0 | +7.21 | +7.21 | 44.2% | 31.6% |
| v1 (1 bp) | +5.8% | 1.17 | -5.2% | 114.0 | +7.21 | +5.21 | 41.9% | 31.6% |
| v1 (2 bp) | +3.4% | 0.71 | -7.5% | 114.0 | +7.21 | +3.21 | 39.2% | 31.6% |
| v1 (6 bp) | -5.4% | -1.07 | -39.5% | 113.9 | +7.18 | -4.83 | 31.5% | 31.6% |
| long+short (1 bp) | +9.3% | 1.19 | -9.4% | 213.9 | +6.19 | +4.19 | 38.4% | 58.3% |
| control (1 bp) | -2.3% | -0.09 | -37.8% | 248.1 | +1.85 | -0.15 | 53.0% | 98.5% |
| SPY buy-and-hold | +11.4% | 0.67 | -34.2% | - | - | - | - | - |
| QQQ buy-and-hold | +17.9% | 0.84 | -35.6% | - | - | - | - | - |

## t-statistic of mean gross per trade

| Variant | Research | Validation | Full |
|---|---|---|---|
| v1 (1 bp) | +2.23 | +3.74 | +4.34 |
| long+short (1 bp) | +2.91 | +3.46 | +4.52 |
| control (1 bp) | +0.94 | +0.43 | +0.86 |

## Calendar-year returns

| Year | v1 (1 bp) | control (1 bp) | SPY buy-and-hold (price only) |
|---|---|---|---|
| 2016 | -0.2% | +0.9% | +11.2% |
| 2017 | +3.0% | +9.8% | +19.4% |
| 2018 | +4.8% | -11.5% | -6.3% |
| 2019 | +2.5% | +0.2% | +28.7% |
| 2020 | +3.7% | -0.8% | +16.1% |
| 2021 | +9.2% | -2.9% | +27.0% |
| 2022 | +11.9% | -22.6% | -19.5% |
| 2023 | +11.9% | +13.4% | +24.3% |

## Session info counts (v1, 2016-2023)

| Count | Days |
|---|---|
| days_total | 2012 |
| days_eligible | 1982 |
| days_traded | 636 |
| early_close_days | 15 |
| days_no_open_bar | 0 |
| days_no_prev_close | 1 |
| days_no_sigma | 13 |
| days_no_size | 1 |
| loss_stops | 2 |

_Survivorship bias: the 19 single stocks are today's large-cap winners picked in 2026 (free data has no delisted stocks), so stock-picking results are biased upwards. The ETF part of the universe has traded continuously since 2006 and is not affected._
