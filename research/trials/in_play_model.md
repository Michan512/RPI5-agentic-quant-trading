# Day-trading model on stocks in play (round 3)

Plan (fixed before any result): `research/intraday/IN_PLAY_PLAN.md`. Runner: `python -m research.run_in_play_model`.

99,100 rows (rank <= 50 on full trading days), 20 features. Walk-forward XGBoost retrained monthly (2017-2023); trades top 20 with prediction > 0.25%, 25% slots, max 4/day.

## inplay_xgb_0936 (entry 09:36): does not pass the screen (not logged)

| | Research 2017-2019 | Validation 2020-2023 |
|---|---|---|
| CAGR after costs | -9.3% | +0.1% |
| Buy-and-hold SPY | +14.8% | +12.1% |
| Candidate basket | -19.4% | -15.8% |
| Double cost | -19.4% | -10.3% |
| Before costs | +2.1% | +11.7% |
| Without 10 best trades | -18.7% | -12.1% |
| Paid-data CAGR ($5k, $99/mo) | -42.4% | -100.0% |
| Worst fall | -40.0% | -38.4% |
| Trades per year | 236 | 186 |
| Win rate | 46% | 46% |
| Avg trade before costs | +0.056% | +0.303% |
| Avg trade after costs | -0.144% | +0.067% |
| Avg measured half-spread (bp) | 12.5 | 16.1 |
| Fallback spread share | 5% | 4% |
| Monthly rank correlation (rank<=20) | +0.084 | +0.064 |
| Profitable years | 1 of 3 | 2 of 4 |
| Exit kinds | {'flat': 706} | {'flat': 744} |
| Checks failed | beats_spy_and_5pct, profit_2_of_3_years, above_5pct_at_double_cost | beats_spy_and_5pct, profit_3_of_4_years, above_5pct_at_double_cost |

### inplay_xgb_0936 — Research: calendar years

| | 2017 | 2018 | 2019 |
|---|---|---|---|
| Model | +1.6% | -15.2% | -13.3% |
| SPY buy-and-hold | +20.5% | -4.6% | +31.2% |

### inplay_xgb_0936 — Validation: calendar years

| | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|
| Model | +6.5% | -21.0% | +31.9% | -9.6% |
| SPY buy-and-hold | +18.5% | +28.7% | -18.2% | +26.2% |

## inplay_xgb_0952 (entry 09:52): does not pass the screen (not logged)

| | Research 2017-2019 | Validation 2020-2023 |
|---|---|---|
| CAGR after costs | -9.6% | +6.3% |
| Buy-and-hold SPY | +14.8% | +12.1% |
| Candidate basket | -16.8% | -16.4% |
| Double cost | -20.3% | -4.3% |
| Before costs | +2.5% | +18.0% |
| Without 10 best trades | -21.1% | -5.6% |
| Worst fall | -43.9% | -36.4% |
| Trades per year | 290 | 212 |
| Win rate | 47% | 49% |
| Avg trade before costs | +0.060% | +0.365% |
| Avg trade after costs | -0.114% | +0.168% |
| Avg measured half-spread (bp) | 9.7 | 12.2 |
| Fallback spread share | 6% | 6% |
| Monthly rank correlation (rank<=20) | +0.044 | +0.049 |
| Profitable years | 1 of 3 | 3 of 4 |
| Exit kinds | {'flat': 868} | {'flat': 847} |
| Checks failed | beats_spy_and_5pct, profit_2_of_3_years, above_5pct_at_double_cost | beats_spy_and_5pct, above_5pct_at_double_cost |

### inplay_xgb_0952 — Research: calendar years

| | 2017 | 2018 | 2019 |
|---|---|---|---|
| Model | +1.8% | -16.6% | -12.9% |
| SPY buy-and-hold | +20.5% | -4.6% | +31.2% |

### inplay_xgb_0952 — Validation: calendar years

| | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|
| Model | +11.2% | -13.1% | +26.8% | +4.0% |
| SPY buy-and-hold | +18.5% | +28.7% | -18.2% | +26.2% |

## Diagnostics (research period only)

### inplay_xgb_0936
- Prediction groups (rank <= 20): top 1% -0.011%, top 10% +0.110%, bottom 10% -1.488%, all -0.165%; top-10% share on 10 busiest days: 13%
- Most traded symbols: {'RH': 5, 'ETSY': 5, 'SEAS': 5, 'HTZ': 5, 'DRIP': 5, 'PRTY': 4, 'GOOS': 4, 'SKX': 4}

### inplay_xgb_0952
- Prediction groups (rank <= 20): top 1% +0.176%, top 10% +0.079%, bottom 10% -0.984%, all -0.079%; top-10% share on 10 busiest days: 13%
- Most traded symbols: {'EXAS': 8, 'THC': 7, 'SEAS': 7, 'AMC': 6, 'TWLO': 6, 'UVXY': 6, 'RH': 5, 'SKX': 5}

## Post-mortem (written 2026-12-13, after the result; the plan was not changed)

Both versions failed. The digging below uses the **research period (2017-2019) only**, as the plan requires.
Validation is used as a yes/no check. Numbers: `python -m research.run_in_play_postmortem`.

**Was there a signal before costs?** A weak one, and almost all of it is on the wrong side for us. The model's
monthly rank correlation is positive (+0.08 at 09:36, +0.04 at 09:52, against ~0.02 in round 2). But across all
top-20 candidates, the lowest tenth of predictions lost 1.5% (09:36) and 1.0% (09:52) by 15:55, while the other
nine tenths were all within about 0.15% of zero. The top tenth made +0.11% and +0.08%. **The model is good at
spotting the stocks that will fall, and nearly blind about the ones that will rise.** A long-only account can only
use the rise side. Among the trades actually taken, the prediction quartiles do not line up (the highest quartile
did worse than the third), so above the 0.25% bar the size of the prediction means little.

**Did costs remove it?** Yes. The average trade made +0.06% before costs, and a round trip cost 20.0 bp (09:36) and
17.4 bp (09:52). That is about three times the edge. About 8 bp and 5 bp of that is the spread above the flat 5 bp:
measuring the spread mattered.

**Spread split (research only):** trades with a half-spread of 5 bp or less made +0.23% before costs and +0.11%
after (203 trades at 09:36, 292 at 09:52). Trades with a half-spread over 20 bp lost 0.6% and 0.25% *before*
costs. A wide spread at the entry predicts a bad trade, not just a costlier one. This is from about 200-300 trades
in a period that has been looked at, so it is a reason for the next plan, not a result.

**Was it a few days or stocks?** Not a few days: the 10 busiest days hold 13% of the top-tenth predictions. But it
is a few trades: without the 10 best trades, research falls from −9.3% to −18.7%/yr (09:36) and from −9.6% to
−21.1% (09:52). The best trades are +10% to +25% moves in small biotech, shipping, crypto-linked and volatility
products (NKTR, PYX, RIOT, TVIX).

**Did it fade over time?** Within research, yes: the average trade before costs was +0.24% in 2017, 0.00% in 2018
and −0.33% in 2019 (09:36); the 09:52 version's rank correlation was −0.01 in 2019. Validation (2020-2023) was much
better before costs (+11.7% and +18.0%/yr), but still failed after costs and at double cost, and +32% in 2022 against
SPY's −18% did most of it. A model that is good in one period and poor in the other isn't stable enough to trust.

**The in-play stocks themselves lose money after the first minutes.** The average top-20 candidate lost about 0.15%
(09:36) and 0.08% (09:52) by 15:55 in research, before costs, and the equal-weight candidate basket lost 16-19%/yr
after costs. Buying stocks in play is a headwind the model has to beat before it starts.

**Other numbers the plan asks for:** ETFs were 10.6% of the top-50 rows in research and 12.9% in validation, and
3.5-4.4% of the trades. That's a lower bound, because delisted ETFs and ETNs such as TVIX aren't flagged. The
"paid data" row for 09:36 shows −100% in validation because $99 a month plus the trading losses use up a $5,000
account before the end of 2023.

**What the next model could build on (each needs its own plan, fixed before results, and the owner's OK):**
1. *Spread as information.* The entry spread is known at the entry. A model that uses it (as a feature, or trades
   only tight-spread names) follows directly from the split above. The free data plan sees the full market 15
   minutes late, so a 09:52 entry could use the 09:36 spread. That needs quotes for every top-20 candidate, not just
   the picks: roughly 8 hours on the Pi.
2. *Cost-aware target.* Train on the return after that trade's own cost, instead of the raw return with a fixed
   0.25% bar.
3. *Use the loser signal without shorting:* for example, as a filter that keeps a longer-horizon rule out of a
   stock on a bad day. Shorting is not an option without an owner decision (borrow costs, unlimited loss, and the
   $5,000 limit).

Each new round reuses 2016-2023 for the fifth time or more, and the trial count rises (38 after this round).
A pass would be weaker evidence each time, so the holdout and the paper period would carry the real weight.

## Known limits

- Minute bars do not model order-book queueing or halts exactly; double-cost runs provide the margin of safety.
- 5-letter delisted tickers not in the asset list may be missing.
- This round includes delisted stocks from the full market sweep, so the survivorship problem noted below is much smaller here.

_Survivorship bias: the 19 single stocks are today's large-cap winners picked in 2026 (free data has no delisted stocks), so stock-picking results are biased upwards. The ETF part of the universe has traded continuously since 2006 and is not affected._
