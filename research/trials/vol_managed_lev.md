# Pre-registered trial: `spy_vol_managed_lev`

Plan: [vol_managed_lev_plan.md](vol_managed_lev_plan.md) (fixed before results).

> Owner approval (2026-12-22): "Can I add SSO as a tradable ETF capped at 50% of the account, and accept up to 1.5x stock exposure for this research trial? Paper or live use would still wait until the risk rules let exposure be cut during a halt." Reply: "discuss with another opus 5.6 high and gemini 4 carbon high, once agreement is being made just implement and test".

Caveat: Survivorship bias: the 19 single stocks are today's large-cap winners picked in 2026 (free data has no delisted stocks), so stock-picking results are biased upwards. The ETF part of the universe has traded continuously since 2006 and is not affected.

## Screen (research and validation, visible data only)

Result: **FAIL**: validation: CAGR 8.7% not above buy-and-hold 12.1%

## Results and controls

Controls are report-only, not logged as trials, and never promotable: (a) same rule capped at 1.0x everywhere; (b) constant exposure equal to the rule's average held E = w_SPY + 2 * w_SSO in that period.

### Research (2007-01-01 to 2019-12-31)

| Strategy | CAGR | Worst fall | Sharpe | Turnover/yr | Cost drag/yr | Avg E |
|---|---:|---:|---:|---:|---:|---:|
| spy_vol_managed_lev | +9.7% | -37.4% | 0.64 | 278% | 0.33% | 1.16x |
| *buy_hold_index* | +8.7% | -55.2% | 0.53 | 4% | 0.00% | 1.00x |
| control (a): cap 1.0x | +9.4% | -36.7% | 0.71 | 88% | 0.09% | 0.91x |
| control (b): const 1.16x | +9.3% | -61.7% | 0.52 | 15% | 0.02% | 1.16x |

Time share of held exposure E (binned to 0.25): 0.00x: 0.0%, 0.25x: 2.3%, 0.50x: 8.2%, 0.75x: 13.5%, 1.00x: 20.8%, 1.25x: 11.1%, 1.50x: 44.1%

### Validation (2020-01-01 to 2023-12-31)

| Strategy | CAGR | Worst fall | Sharpe | Turnover/yr | Cost drag/yr | Avg E |
|---|---:|---:|---:|---:|---:|---:|
| spy_vol_managed_lev | +8.7% | -25.8% | 0.55 | 281% | 0.33% | 1.03x |
| *buy_hold_index* | +12.1% | -33.7% | 0.62 | 13% | 0.01% | 1.00x |
| control (a): cap 1.0x | +8.8% | -23.3% | 0.61 | 95% | 0.10% | 0.86x |
| control (b): const 1.03x | +12.2% | -34.5% | 0.61 | 15% | 0.01% | 1.02x |

Time share of held exposure E (binned to 0.25): 0.00x: 0.1%, 0.25x: 3.9%, 0.50x: 7.1%, 0.75x: 30.4%, 1.00x: 21.9%, 1.25x: 6.9%, 1.50x: 29.8%

## Synthetic 2x cross-check (2006-07-03 to 2023-12-31, visible data)

- Synthetic CAGR: +13.67%
- Real SSO CAGR: +12.94%
- Gap (synthetic − real): +0.73% (limit ±0.5%)
- Daily-return correlation: 0.9954 (limit ≥ 0.99)
- Status: **UNVERIFIED**

## Deep history (1962-2005, report only)

| Strategy | CAGR | Worst fall | Sharpe | Turnover/yr | Avg E |
|---|---:|---:|---:|---:|---:|
| spy_vol_managed_lev | +10.2% | -47.0% | 0.70 | 221% | 1.20x |
| *buy_hold_index* | +10.2% | -47.4% | 0.73 | 1% | 1.00x |
| control (a): cap 1.0x | +9.6% | -44.9% | 0.75 | 44% | — |
| control (b): const 1.20x | +10.7% | -55.6% | 0.66 | 15% | 1.20x |

Time share of held exposure E (binned to 0.25): 0.00x: 0.0%, 0.25x: 0.2%, 0.50x: 3.5%, 0.75x: 10.1%, 1.00x: 31.1%, 1.25x: 11.9%, 1.50x: 43.2%

**1987 note:** the deep panel fills at the close (open = close), so a cut decided on Friday 16 Oct 1987 fills after Monday's −20% day. That day reflects the earlier exposure plus a one-day delay.

> Deep result is **unverified** because the 2x cross-check did not pass.

## Calendar-year returns

### Research

| Year | Rule | SPY | Diff |
|---|---:|---:|---:|
| 2007 | +3.0% | +5.4% | -2.4% |
| 2008 | -22.5% | -36.8% | +14.3% |
| 2009 | +22.0% | +26.4% | -4.3% |
| 2010 | +19.1% | +15.1% | +4.0% |
| 2011 | -2.3% | +1.9% | -4.1% |
| 2012 | +15.1% | +16.0% | -0.9% |
| 2013 | +36.2% | +32.3% | +3.9% |
| 2014 | +12.8% | +13.5% | -0.7% |
| 2015 | -7.9% | +1.2% | -9.2% |
| 2016 | +10.8% | +12.0% | -1.2% |
| 2017 | +32.6% | +21.7% | +10.9% |
| 2018 | -5.1% | -4.6% | -0.5% |
| 2019 | +28.7% | +31.2% | -2.6% |

### Validation

| Year | Rule | SPY | Diff |
|---|---:|---:|---:|
| 2020 | +3.1% | +18.5% | -15.5% |
| 2021 | +29.7% | +28.7% | +1.0% |
| 2022 | -15.8% | -18.2% | +2.4% |
| 2023 | +23.8% | +26.2% | -2.3% |

## Verdict

**FAIL**: screen failed; validation CAGR < SPY + 0.5%/yr; validation: CAGR <= control (a); validation: CAGR <= control (b); 2x cross-check failed

No gate 1 attempt without a separate owner decision. No variants of this rule are tested on 2007-2023 afterwards.

## Not for paper or live

- Risk-reducing orders must be allowed during the 3% daily-loss halt and 15% drawdown pause.
- `plan_orders()` re-validating a drifted SSO weight above 0.50 after the turnover cap would block all orders (`live/risk/layer.py`).
- Gate 2's reviewer prompt rejects leverage unless it is told about the owner-approved cap (`research/agent/reviewers.py`).
- The next `live-v*` release makes the Pi's `check_fresh` require an SSO price (the Pi update fetches new symbols first).

Trial logged: 42 (total trials so far: 42)

