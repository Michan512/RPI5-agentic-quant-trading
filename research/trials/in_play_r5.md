# Day trading round 5: long and short model on stocks in play

Plan (fixed before any result): `research/intraday/IN_PLAY_R5_PLAN.md`. Runner: `python -m research.run_in_play_r5`.

39,640 rows (rank <= 20 on full trading days), 22 features. Walk-forward XGBoost retrained monthly (2017-2023) on plain `target_0952` (clipped to +/-10%). Trades top 20 long or short with edge > 0.05%, 25% slots, max 4/day.

## inplay_r5_ls_0952 (entry 09:52): does not pass the screen (trial 41)

| | Research 2017-2019 | Validation 2020-2023 |
|---|---|---|
| CAGR after costs | -21.7% | +27.8% |
| Buy-and-hold SPY | +14.8% | +12.1% |
| Matched basket | -28.8% | -24.6% |
| Double cost | -38.9% | -1.2% |
| Before costs | +0.3% | +65.3% |
| Without 10 best trades | -35.3% | +3.3% |
| Long-only leg CAGR | -16.8% | +3.5% |
| Short-only leg CAGR | -5.7% | +23.7% |
| Short-only without stop | +0.1% | +60.9% |
| Worst fall | -63.3% | -46.7% |
| Trades per year | 620 | 515 |
| Long trades / yr | 404 | 206 |
| Short trades / yr | 216 | 309 |
| Stops hit (short) | 36 | 211 |
| Late Rule 201 drops | 45 | 76 |
| ETF/ETN share of shorts (lower bound) | 4.6% | 5.5% |
| Win rate | 47% | 49% |
| Avg trade before costs | +0.033% | +0.466% |
| Avg trade after costs | -0.127% | +0.266% |
| Monthly rank correlation (rank<=20) | +0.045 | +0.051 |
| Profitable years | 1 of 3 | 2 of 4 |
| Exit reasons | {'flat': 1819, 'stop': 36, 'total_loss': 1} | {'flat': 1848, 'stop': 211, 'later_day': 1} |
| Checks failed | beats_spy_and_5pct, profit_2_of_3_years, above_5pct_at_double_cost | profit_3_of_4_years, above_5pct_at_double_cost |

### Research: shortability filter counts (rank <= 20)

| Filter | Rows |
|---|---|
| Total candidate rows | 14,920 |
| Missing 09:36 spread | 738 |
| ADV20 < $20M or missing | 892 |
| Rule 201 prior day (incl. session gap) | 533 |
| Missing prev_adj_close | 8 |
| No 09:30-09:35 minute bars | 0 |
| Rule 201 early (09:30-09:35) | 917 |
| Passed short_ok | 12,189 |
| Late Rule 201 (09:36-09:51) among short_ok | 132 |

Top 10 shorted symbols (research): {'CLVS': 5, 'HMNY': 5, 'ROKU': 5, 'CRON': 5, 'NTNX': 4, 'CBI': 4, 'PTLA': 4, 'BZUN': 4, 'YY': 4, 'AAOI': 4}

### Validation: shortability filter counts (rank <= 20)

| Filter | Rows |
|---|---|
| Total candidate rows | 20,000 |
| Missing 09:36 spread | 926 |
| ADV20 < $20M or missing | 2,130 |
| Rule 201 prior day (incl. session gap) | 1,348 |
| Missing prev_adj_close | 14 |
| No 09:30-09:35 minute bars | 0 |
| Rule 201 early (09:30-09:35) | 2,073 |
| Passed short_ok | 14,669 |
| Late Rule 201 (09:36-09:51) among short_ok | 230 |

Top 10 shorted symbols (validation): {'SPCE': 10, 'VXRT': 9, 'BBBY': 8, 'INO': 8, 'CVNA': 7, 'PTON': 7, 'TLRY': 7, 'AMC': 7, 'YMM': 6, 'AI': 6}

### Research: calendar years

| | 2017 | 2018 | 2019 |
|---|---|---|---|
| Model | +1.7% | -31.6% | -30.9% |
| SPY buy-and-hold | +20.5% | -4.6% | +31.2% |

### Validation: calendar years

| | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|
| Model | -30.4% | +326.2% | +26.6% | -29.0% |
| SPY buy-and-hold | +18.5% | +28.7% | -18.2% | +26.2% |

## Diagnostics (research period only)

### inplay_r5_ls_0952
- Prediction groups (rank <= 20): top 1% -0.106%, top 10% +0.040%, bottom 10% -0.935%, all -0.079%; top-10% share on 10 busiest days: 13%

## Post-mortem (written 2026-12-22, after the result; the plan was not changed)

Round 5 (trial 41, long and short) failed: −21.7%/yr research, +27.8% validation after costs, against SPY's +14.8% / +12.1%.
It failed the profitable-years and double-cost checks in both periods, and SPY in research. Digging uses the **research period
(2017-2019) only**; validation is a yes/no check plus a bug check.

**Long side:** dead. 1,210 research longs made −0.01% each before costs and −0.16% after.

**Short side: the model aimed well, and the stop and the tails took it back.** The 646 research shorts were predicted to fall
0.67% and fell 0.53% on average to 15:55 (before costs, without the stop). With the +10% stop they made only +0.11% each before
costs and −0.06% after: 36 stops (5.6% of shorts) cost about 10.4% each. Without the stop the short side was still only +0.1%/yr
after costs, because a few squeezes on 25% slots dominate the compounded result even when the average trade is positive.

**The short-sale rule removes the best part of the signal.** Half of the lowest-tenth predictions (730 of 1,477 rows) could not be
shorted, mostly because the stock had already fallen 10% (Rule 201). Those fell 1.29% on average by 15:55; the shortable half fell
0.44%. Across all candidates, the unshortable rows fell 0.44% and the shortable ones were flat (+0.005%). The falling stocks are
largely the ones the rules say you can't short.

**Validation (check only):** +27.8%/yr, but 2020 −30%, 2021 +326%, 2022 +27%, 2023 −29%. 2021 came from shorting meme stocks
(CLOV, AMC, SPCE, BBBY and similar) at 367 shorts averaging +1.8%; many of them were hard or costly to borrow at the time, which
the stand-in can't see, so that year is not trustworthy. No accounting bug was found (largest trades checked by hand; short signs
correct). A spot check today: of the 40 most-shorted symbols, 22 of the 30 still active are easy to borrow on Alpaca.

**What it means for the next round:** the only variants suggested here (no stop, smaller short slots) already have their validation
figures in this report (short side without the stop: +60.9%/yr in validation), so validation could no longer test them honestly.
Only the 2024+ holdout could, and a holdout attempt needs the owner's OK.

## Known limits

- Easy-to-borrow stand-in (raw open >= $5, ADV20 >= $20M, valid 09:36 spread) is a rough proxy; no 2016-2023 borrow list exists.
- ETF/ETN share of shorts uses Nasdaq Trader's current listing directory, so delisted ETFs/ETNs are missed (lower bound).
- Rule 201 is applied from daily lows and minute bars; listing markets decide it from their own feeds.
- 2016-2023 has already been used by trials 32-40; gate 1's trial count goes up each time.

_Survivorship bias: the 19 single stocks are today's large-cap winners picked in 2026 (free data has no delisted stocks), so stock-picking results are biased upwards. The ETF part of the universe has traded continuously since 2006 and is not affected._
