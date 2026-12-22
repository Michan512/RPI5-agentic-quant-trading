# Sector rotation: the 2007-2023 trial

Plan: [sector_rotation_plan.md](sector_rotation_plan.md) (fixed before results). Design stage: [sector_design.md](sector_design.md).

Rule run: **R1** (without the holding buffer), chosen on 1927-2005.

## Screen (research and validation, visible data only)

Result: **FAIL**: research: CAGR 8.1% not above buy-and-hold 8.7%; validation: CAGR 11.4% not above buy-and-hold 12.1%

## Research (2007-01-01 to 2019-12-31)

| Strategy | CAGR | Worst fall | Sharpe | Turnover/yr |
|---|---:|---:|---:|---:|
| sector_rotation_mom | +8.1% | -48.4% | 0.52 | 194% |
| *control: equal_weight_sectors* | +8.8% | -53.5% | 0.55 | 17% |
| *control: buy_hold_index* | +8.7% | -55.2% | 0.53 | 4% |

## Validation (2020-01-01 to 2023-12-31)

| Strategy | CAGR | Worst fall | Sharpe | Turnover/yr |
|---|---:|---:|---:|---:|
| sector_rotation_mom | +11.4% | -33.5% | 0.59 | 218% |
| *control: equal_weight_sectors* | +11.5% | -36.7% | 0.60 | 30% |
| *control: buy_hold_index* | +12.1% | -33.7% | 0.62 | 13% |

## Calendar-year returns

### Research

| Year | Rule | Equal sectors | SPY |
|---|---:|---:|---:|
| 2007 | +9.8% | +9.8% | +5.4% |
| 2008 | -33.0% | -35.5% | -36.8% |
| 2009 | +26.2% | +28.2% | +26.4% |
| 2010 | +16.2% | +16.1% | +15.1% |
| 2011 | -1.4% | +3.1% | +1.9% |
| 2012 | +12.3% | +14.7% | +16.0% |
| 2013 | +38.5% | +30.9% | +32.3% |
| 2014 | +9.7% | +13.3% | +13.5% |
| 2015 | +1.6% | -1.3% | +1.2% |
| 2016 | +7.6% | +14.4% | +12.0% |
| 2017 | +16.8% | +19.2% | +21.7% |
| 2018 | -9.1% | -6.3% | -4.6% |
| 2019 | +30.0% | +27.8% | +31.2% |

### Validation

| Year | Rule | Equal sectors | SPY |
|---|---:|---:|---:|
| 2020 | +14.3% | +10.5% | +18.5% |
| 2021 | +15.7% | +29.6% | +28.7% |
| 2022 | +4.4% | -5.2% | -18.2% |
| 2023 | +11.4% | +13.8% | +26.2% |

## Notes

- Survivorship bias: the 19 single stocks are today's large-cap winners picked in 2026 (free data has no delisted stocks), so stock-picking results are biased upwards. The ETF part of the universe has traded continuously since 2006 and is not affected.
- The planner (an LLM) knows general market history after 2023, so a later holdout result is weaker evidence.
- **2007-2023 is not a clean test for this arm:** trials 4 and 9 used the same 12-1 signal on the same nine ETFs (validation +6.2% and +5.3% vs SPY +12.1%), and dropping their SHY slice and market filter was partly motivated by those results.
- In 2007 the 12-1 rank needs a December 2005 close that the data lacks, so the rule holds the 9 sectors equally until a rank exists.
- Pre-2006 data was used only to choose the rule; it is not part of the results below.
- No gate 1 without the owner. No variants of this rule are tested on 2007-2023 afterwards.

Trial logged: 45 (total trials so far: 45)

