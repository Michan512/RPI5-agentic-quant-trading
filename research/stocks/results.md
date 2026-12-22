# Stock selection, 2017-2023 (research/stocks/PLAN.md)

Data: total-return bars (splits and dividends). Hold band: top 150. Endings with an unknown outcome (-30% base): 0. The -100% stress is therefore vacuous.
Turnover is one-way (traded value / equity at the open / 2, per year); the first buy from cash is counted only in the window where it happens (research).

## Trial B: FAIL

| Window | Run | CAGR | Worst fall | Sharpe | Turnover | Cost/yr |
|---|---|---:|---:|---:|---:|---:|
| research 2017-02-01..2019-12-31 | trial | +11.95% | -15.9% | 1.00 | 193% | 0.23% |
| research 2017-02-01..2019-12-31 | trial, double cost | +11.69% | -16.0% | 0.99 | 192% | 0.45% |
| research 2017-02-01..2019-12-31 | trial, unknown -100% | +11.95% | -15.9% | 1.00 | 193% | 0.23% |
| research 2017-02-01..2019-12-31 | trial, -100% and double cost | +11.69% | -16.0% | 0.99 | 192% | 0.45% |
| research 2017-02-01..2019-12-31 | SPY | +14.54% | -19.3% | 1.12 | 17% | 0.02% |
| research 2017-02-01..2019-12-31 | equal weight | +11.68% | -21.0% | 0.90 | 89% | 0.10% |
| research 2017-02-01..2019-12-31 | equal weight, -100% | +11.68% | -21.0% | 0.90 | 89% | 0.10% |
| validation 2020-01-02..2023-12-29 | trial | +8.65% | -33.6% | 0.52 | 185% | 0.22% |
| validation 2020-01-02..2023-12-29 | trial, double cost | +8.41% | -33.6% | 0.51 | 185% | 0.43% |
| validation 2020-01-02..2023-12-29 | trial, unknown -100% | +8.65% | -33.6% | 0.52 | 185% | 0.22% |
| validation 2020-01-02..2023-12-29 | trial, -100% and double cost | +8.41% | -33.6% | 0.51 | 185% | 0.43% |
| validation 2020-01-02..2023-12-29 | SPY | +12.00% | -33.8% | 0.62 | 0% | 0.00% |
| validation 2020-01-02..2023-12-29 | equal weight | +10.84% | -38.2% | 0.53 | 85% | 0.10% |
| validation 2020-01-02..2023-12-29 | equal weight, -100% | +10.84% | -38.2% | 0.53 | 85% | 0.10% |

- research, base: FAIL (cagr_above_spy, double_cost_cagr_above_spy)
- research, stress: FAIL (cagr_above_spy, double_cost_cagr_above_spy)
- validation, base: FAIL (cagr_above_spy, cagr_above_equal_weight, double_cost_cagr_above_spy)
- validation, stress: FAIL (cagr_above_spy, cagr_above_equal_weight, double_cost_cagr_above_spy)

Excess over SPY (monthly, annualised): -3.12%, 90% block-bootstrap interval -7.60% to +1.44% (83 months).
Rank correlation of score and next month's return (IC): +0.025, t = 0.89 (83 months).

| Year | Trial | SPY | Equal weight |
|---|---:|---:|---:|
| 2017 | +19.2% | +19.1% | +15.6% |
| 2018 | -2.0% | -5.0% | -8.3% |
| 2019 | +18.9% | +31.1% | +30.1% |
| 2020 | +13.1% | +18.5% | +25.0% |
| 2021 | +25.8% | +28.6% | +22.4% |
| 2022 | -5.9% | -18.2% | -19.4% |
| 2023 | +4.1% | +26.2% | +22.4% |

## Trial A: FAIL

| Window | Run | CAGR | Worst fall | Sharpe | Turnover | Cost/yr |
|---|---|---:|---:|---:|---:|---:|
| research 2018-02-01..2019-12-31 | trial | -4.10% | -18.8% | -0.15 | 522% | 0.63% |
| research 2018-02-01..2019-12-31 | trial, double cost | -4.71% | -19.5% | -0.18 | 522% | 1.27% |
| research 2018-02-01..2019-12-31 | trial, unknown -100% | -4.10% | -18.8% | -0.15 | 522% | 0.63% |
| research 2018-02-01..2019-12-31 | trial, -100% and double cost | -4.71% | -19.5% | -0.18 | 522% | 1.27% |
| research 2018-02-01..2019-12-31 | SPY | +9.17% | -19.3% | 0.66 | 26% | 0.03% |
| research 2018-02-01..2019-12-31 | equal weight | +7.11% | -21.0% | 0.52 | 97% | 0.12% |
| research 2018-02-01..2019-12-31 | equal weight, -100% | +7.11% | -21.0% | 0.52 | 97% | 0.12% |
| validation 2020-01-02..2023-12-29 | trial | +14.77% | -40.7% | 0.58 | 427% | 0.50% |
| validation 2020-01-02..2023-12-29 | trial, double cost | +14.19% | -40.7% | 0.56 | 427% | 1.00% |
| validation 2020-01-02..2023-12-29 | trial, unknown -100% | +14.77% | -40.7% | 0.58 | 427% | 0.50% |
| validation 2020-01-02..2023-12-29 | trial, -100% and double cost | +14.19% | -40.7% | 0.56 | 427% | 1.00% |
| validation 2020-01-02..2023-12-29 | SPY | +12.00% | -33.8% | 0.62 | 0% | 0.00% |
| validation 2020-01-02..2023-12-29 | equal weight | +10.84% | -38.2% | 0.53 | 85% | 0.10% |
| validation 2020-01-02..2023-12-29 | equal weight, -100% | +10.84% | -38.2% | 0.53 | 85% | 0.10% |

- research, base: FAIL (cagr_above_spy, cagr_above_equal_weight, cagr_above_5pct, turnover_within_300pct, double_cost_cagr_above_spy)
- research, stress: FAIL (cagr_above_spy, cagr_above_equal_weight, cagr_above_5pct, turnover_within_300pct, double_cost_cagr_above_spy)
- validation, base: FAIL (worst_fall_no_deeper_than_spy, turnover_within_300pct)
- validation, stress: FAIL (worst_fall_no_deeper_than_spy, turnover_within_300pct)

Excess over SPY (monthly, annualised): -0.78%, 90% block-bootstrap interval -10.18% to +9.88% (71 months).
Rank correlation of score and next month's return (IC): -0.024, t = -1.74 (71 months).

| Year | Trial | SPY | Equal weight |
|---|---:|---:|---:|
| 2018 | -11.5% | -9.8% | -12.3% |
| 2019 | +4.3% | +31.1% | +30.1% |
| 2020 | +50.8% | +18.5% | +25.0% |
| 2021 | +27.0% | +28.6% | +22.4% |
| 2022 | -21.2% | -18.2% | -19.4% |
| 2023 | +14.8% | +26.2% | +22.4% |

## Caveats

- Short windows: a real edge would often fail and a pass could be luck.
- The planner knows market history after 2016.
- Survivorship-free universe, but the endings and security types are hand-labelled.
- BRK.B and NVR are missing (fetch filters).
- Cash earns 0.
- A pass means only: worth forward paper testing or buying longer data.
