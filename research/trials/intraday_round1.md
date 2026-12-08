# Day-trading round 1: four fixed setups on 1-minute bars

Plan and rules: `research/intraday/PLAN.md` (fixed before any result). Runner: `python -m research.run_intraday_round1`.

Universe: 4 ETFs + 100 stocks, the most-traded S&P 500 members of January 2016 (`research/intraday/universe_2016_alpaca.json`). Costs 1 bp fee + 5 bp slippage per side; 25% of the account per trade, at most 4 trades a day; flat by 15:55.

Screen, in both periods: beat buy-and-hold SPY and 5%/yr; a profit in at least 3 of 4 years; beat the exposure-matched intraday hold (the same stocks held 09:30-15:55 every day at the setup's average invested share and costs); above 5%/yr at double cost.

## Verdict

| Setup | Trial | Research | Validation | Passes the screen |
|---|---|---|---|---|
| orb | 32 | -28.6% | -28.2% | no |
| gap_fade | 33 | -10.2% | -16.9% | no |
| vwap_rev | 34 | -24.1% | -21.6% | no |
| intraday_mom | 35 | -27.2% | -28.4% | no |

Buy-and-hold SPY (daily engine, same costs): research +14.7%/yr, validation +12.1%/yr.

## Research (2016-2019)

| Setup | CAGR | Hold (timing benchmark) | Double cost | No cost (info) | SPY/QQQ at 1+1 bp (info) | Worst fall | Sharpe | Trades/yr | Win rate | Avg trade | Invested | Checks failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| orb | -28.6% | -24.0% | -47.2% | -3.5% | -2.1% | -74.1% | -3.22 | 1007 | 41% | -0.132% | 100% | beats_spy_and_5pct, profit_3_of_4_years, beats_exposure_matched_hold, above_5pct_at_double_cost |
| gap_fade | -10.2% | -6.2% | -16.3% | -3.7% | +0.1% | -35.1% | -1.28 | 233 | 44% | -0.179% | 23% | beats_spy_and_5pct, profit_3_of_4_years, beats_exposure_matched_hold, above_5pct_at_double_cost |
| vwap_rev | -24.1% | -24.7% | -42.1% | -0.6% | +0.3% | -68.9% | -3.16 | 901 | 57% | -0.121% | 90% | beats_spy_and_5pct, profit_3_of_4_years, above_5pct_at_double_cost |
| intraday_mom | -27.2% | -23.5% | -46.0% | -1.8% | -3.1% | -72.0% | -10.38 | 996 | 20% | -0.127% | 99% | beats_spy_and_5pct, profit_3_of_4_years, beats_exposure_matched_hold, above_5pct_at_double_cost |

Calendar years:

| Setup | 2016 | 2017 | 2018 | 2019 |
|---|---|---|---|---|
| SPY buy-and-hold | +13.3% | +21.7% | -4.6% | +31.2% |
| orb | -23.2% | -24.0% | -36.3% | -30.1% |
| gap_fade | -3.1% | -12.7% | -12.0% | -12.8% |
| vwap_rev | -17.4% | -22.6% | -33.7% | -21.8% |
| intraday_mom | -24.5% | -27.0% | -29.8% | -27.3% |

- orb: 54241 candidate signals; exits {'forced': 2997, 'stop': 1005, 'forced_lastbar': 22}
- gap_fade: 1569 candidate signals; exits {'forced': 526, 'stop': 271, 'gap_filled': 130, 'forced_lastbar': 5}; trades on corporate-action days: ['UA 2016-04-08: class C share distribution']
- vwap_rev: 16309 candidate signals; exits {'vwap': 2029, 'forced': 852, 'stop': 713, 'forced_lastbar': 8}; trades on corporate-action days: ['UA 2016-04-08: class C share distribution']
- intraday_mom: 52171 candidate signals; exits {'forced': 3971, 'forced_lastbar': 12}

## Validation (2020-2023)

| Setup | CAGR | Hold (timing benchmark) | Double cost | No cost (info) | SPY/QQQ at 1+1 bp (info) | Worst fall | Sharpe | Trades/yr | Win rate | Avg trade | Invested | Checks failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| orb | -28.2% | -21.8% | -46.9% | -2.9% | -1.7% | -74.2% | -2.09 | 1006 | 43% | -0.127% | 100% | beats_spy_and_5pct, profit_3_of_4_years, beats_exposure_matched_hold, above_5pct_at_double_cost |
| gap_fade | -16.9% | -8.5% | -25.0% | -7.9% | -1.2% | -54.5% | -1.63 | 341 | 47% | -0.210% | 34% | beats_spy_and_5pct, profit_3_of_4_years, beats_exposure_matched_hold, above_5pct_at_double_cost |
| vwap_rev | -21.6% | -25.0% | -41.3% | +4.8% | -0.4% | -63.0% | -1.85 | 966 | 60% | -0.097% | 96% | beats_spy_and_5pct, profit_3_of_4_years, above_5pct_at_double_cost |
| intraday_mom | -28.4% | -20.5% | -46.9% | -3.5% | -2.5% | -74.6% | -5.95 | 996 | 28% | -0.134% | 99% | beats_spy_and_5pct, profit_3_of_4_years, beats_exposure_matched_hold, above_5pct_at_double_cost |

Calendar years:

| Setup | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|
| SPY buy-and-hold | +18.5% | +28.7% | -18.2% | +26.2% |
| orb | -29.9% | -28.8% | -25.5% | -28.3% |
| gap_fade | -21.9% | -22.4% | -18.6% | -3.2% |
| vwap_rev | -25.1% | -20.1% | -20.9% | -19.9% |
| intraday_mom | -21.2% | -32.0% | -30.5% | -29.4% |

- orb: 51710 candidate signals; exits {'forced': 2925, 'stop': 1085, 'forced_lastbar': 10}; trades on corporate-action days: ['RTX 2020-04-03: Carrier/Otis spin-off']
- gap_fade: 3736 candidate signals; exits {'forced': 668, 'stop': 432, 'gap_filled': 263, 'forced_lastbar': 1}; trades on corporate-action days: ['RTX 2020-04-03: Carrier/Otis spin-off']
- vwap_rev: 26901 candidate signals; exits {'vwap': 2399, 'stop': 931, 'forced': 528, 'forced_lastbar': 3}
- intraday_mom: 48465 candidate signals; exits {'forced': 3975, 'forced_lastbar': 5}

## Correction (2026-12-08)

The plan said no trades on early-close days, but after-hours bars hid all 15 of them (2016-2023), so they were traded as full days. Fixed in `engine.session_days`. The logged trials and the tables here are unchanged. Re-run without those days (research / validation): orb -28.1% / -27.7%, gap_fade -9.8% / -16.8%, vwap_rev -24.1% / -21.5%, intraday_mom -27.0% / -28.3%. Every setup still fails. vwap_rev no longer beats its hold in research (-24.1% vs -23.9%); it still does in validation.

## Known limits

- Fills at the next minute's open ignore queueing and partial fills; the double-cost column is the margin.
- Minute bars are split-adjusted only: spin-offs, share-class distributions and dividends look like gaps (gap fade only; trades on known event days are listed above).
- Missing (no Alpaca data, reported not dropped): ACE, ANDV, APTV, BBWI, CTRA, DAY, LIN, SKYD, SNDK, STI, TE, TFCF, TFCFA, UAA, VTRS; no minute data in at least one period (acquired or delisted earlier, so they trade only while they existed): AET, APC, BRCM, BXLT, CELG, DOW, EMC, ESRX, TWX, YHOO.
- Universe correction before any result: DOW replaced HON (see `corrections` in the universe file).
- Research covers 4 years (minute data starts in 2016), against 13 for the daily work.

- This round's stock list is point-in-time (the most-traded S&P 500 members of January 2016, later failures and takeovers included where Alpaca has data), so the daily work's survivorship problem is much smaller here. The project-wide note follows.

_Survivorship bias: the 19 single stocks are today's large-cap winners picked in 2026 (free data has no delisted stocks), so stock-picking results are biased upwards. The ETF part of the universe has traded continuously since 2006 and is not affected._
