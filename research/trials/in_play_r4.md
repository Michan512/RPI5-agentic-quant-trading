# Day trading round 4: cost-aware model on stocks in play

Plan (fixed before any result): `research/intraday/IN_PLAY_R4_PLAN.md`. Runner: `python -m research.run_in_play_r4`.

39,640 rows (rank <= 20 on full trading days), 22 features. Walk-forward XGBoost retrained monthly (2017-2023) on after-cost target; trades top 20 with prediction > 0.05%, 25% slots, max 4/day.

## inplay_r4_net_0952 (entry 09:52): does not pass the screen (trial 40)

| | Research 2017-2019 | Validation 2020-2023 |
|---|---|---|
| CAGR after costs | -10.7% | +5.6% |
| Buy-and-hold SPY | +14.8% | +12.1% |
| Candidate basket | -23.0% | -17.1% |
| Double cost | -24.8% | -5.0% |
| Before costs | +6.0% | +17.5% |
| Without 10 best trades | -21.7% | -10.7% |
| Worst fall | -42.8% | -35.1% |
| Trades per year | 437 | 231 |
| Win rate | 47% | 47% |
| Avg trade before costs | +0.074% | +0.339% |
| Avg trade after costs | -0.083% | +0.155% |
| Avg measured half-spread (bp) | 7.9 | 10.8 |
| Fallback spread share | 5% | 5% |
| Missing 09:36 spread (rows) | 4.9% | 4.6% |
| Monthly rank correlation (rank<=20) | +0.053 | +0.065 |
| Profitable years | 1 of 3 | 2 of 4 |
| Exit kinds | {'flat': 1310} | {'flat': 924} |
| Checks failed | beats_spy_and_5pct, profit_2_of_3_years, above_5pct_at_double_cost | beats_spy_and_5pct, profit_3_of_4_years, above_5pct_at_double_cost |

### Research: trades by 09:52 half-spread

| Half-spread (bp) | Trades | Share | Mean net return |
|---|---|---|---|
| <=5 | 560 | 43% | +0.012% |
| 5-10 | 423 | 32% | -0.047% |
| 10-20 | 274 | 21% | -0.222% |
| >20 | 53 | 4% | -0.670% |

### Validation: trades by 09:52 half-spread

| Half-spread (bp) | Trades | Share | Mean net return |
|---|---|---|---|
| <=5 | 299 | 32% | -0.007% |
| 5-10 | 257 | 28% | +0.173% |
| 10-20 | 265 | 29% | +0.214% |
| >20 | 103 | 11% | +0.428% |

### Research: calendar years

| | 2017 | 2018 | 2019 |
|---|---|---|---|
| Model | +1.0% | -11.0% | -20.8% |
| SPY buy-and-hold | +20.5% | -4.6% | +31.2% |

### Validation: calendar years

| | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|
| Model | +0.4% | -3.7% | +32.9% | -3.1% |
| SPY buy-and-hold | +18.5% | +28.7% | -18.2% | +26.2% |

## Diagnostics (research period only)

### inplay_r4_net_0952
- Prediction groups (rank <= 20): top 1% -0.234%, top 10% -0.096%, bottom 10% -1.180%, all -0.264%; top-10% share on 10 busiest days: 13%
- Most traded symbols: {'JDST': 7, 'UVXY': 7, 'FNSR': 7, 'THC': 7, 'SE': 7, 'EXAS': 6, 'SKX': 6, 'AAOI': 6}

## Post-mortem (written 2026-12-22, after the result; the plan was not changed)

Round 4 (trial 40) failed: −10.7%/yr research, +5.6% validation after costs, against SPY's +14.8% / +12.1%. The digging
below uses the **research period (2017-2019) only**. Validation is a yes/no check.

**Did seeing the spread help?** A little. The average trade made +0.074% before costs (round 3 at 09:52: +0.06%), and its
round trip cost 0.157% (round 3: 0.174%). Costs are still twice the edge. Even the tightest trades (half-spread ≤5 bp, 43% of
trades) made +0.13% before costs and only +0.01% after. Wider spreads still predicted bad trades before costs (>20 bp: −0.31%).

**Was the after-cost target learnable?** Only on the losing side, as in round 3. Across all top-20 candidates, the lowest tenth
of predictions each day lost 1.14% after costs. The top 5% lost 0.01%, and the 90th-95th percentile lost 0.26%. The model knows
which in-play stocks to avoid, but not which ones will pay for a long trade.

**Did it fade?** Yes, again: before costs +0.18% a trade in 2017, +0.08% in 2018, −0.12% in 2019.

**Calm vs volatile days (report only, small sample):** on days after a VIX close ≥20, the 192 research trades made +0.25%
before costs and +0.09% after; on calmer days the 1,118 trades made +0.04% and −0.11%. A caution: validation's best year was
2022, a high-VIX year, and that result has now been seen twice (rounds 3 and 4). A rule built on this split would be partly
fitted to validation, so it is a weak reason for a new round.

**Validation, as a check:** better before costs again (+0.34% a trade), but it still failed SPY, the profitable-years check and
double cost. 2022 (+32.9% vs SPY −18.2%) did most of it.

**What four rounds of the stocks-in-play long side show:** a small edge before costs that fades within research, and costs of
0.15-0.20% a round trip that are about twice that edge. The signal that is clearly there is on the losing side, which a
long-only account can't trade.

**Options for the next round (owner's choice):**
1. *Short side.* The only strong signal. Needs an owner decision: borrow fees, short-sale rules, losses that aren't capped
   at the position size, and the $5,000 limit.
2. *High-volatility days only, long side.* Weak, for the reason above; it would mostly test what validation already showed.
3. *Pause intraday research.* Trials 32-40 are all intraday failures, and gate 1's trial count rises with each one.

## Known limits

- 09:36 spread stands in for the 09:52 one in training; scoring uses the measured 09:52 spread.
- Minute bars do not model order-book queueing or halts exactly; double-cost runs provide the margin of safety.
- 2016-2023 has already been used by trials 32-38; gate 1's trial count goes up each time.

_Survivorship bias: the 19 single stocks are today's large-cap winners picked in 2026 (free data has no delisted stocks), so stock-picking results are biased upwards. The ETF part of the universe has traded continuously since 2006 and is not affected._
