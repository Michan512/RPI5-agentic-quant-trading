# Day-trading model on stocks in play (round 3): plan

**Status: approved by the owner 2026-12-08, before any data was downloaded.** The owner agreed to the measured
entry cost and to two versions logged as two trials, and replaced the proposed stop rule with "If it fails" below.
Every rule here is fixed; any change after a result is a new trial.

**Question:** rounds 1 and 2 looked at the same ~100 most-traded stocks every day. Does a model do better when
it looks only at the stocks with unusual volume that morning, chosen from the whole US market?

Claude's expectation: more likely to fail than pass. It is still a fair test, because the information (which
stocks are in play today) is new, not a re-tune of round 2.

## Where the idea comes from, and its weak spot

Zarattini, Barbon & Aziz (2024), "A Profitable Day Trading Strategy For The U.S. Equity Market" (SSRN 4729284):
5-minute opening-range breakout on the 20 stocks with the highest opening relative volume, 2016-2023. Reported:
41.6%/yr, Sharpe 2.81. Without the relative-volume filter: 3.2%/yr, Sharpe 0.48.

- **No slippage or spread is charged**, only $0.0035 a share commission. The word slippage isn't in the paper.
- Stops are very tight (10% of the daily range), so small extra costs take a large part of each trade's result.
- It goes long and short with up to 4x leverage. We do neither.
- The edge shrinks fast with a later start: 41.6%/yr for the 5-minute version, 17.4% for 15, 2.3% for 30.

We take its stock selection, not its breakout rule.

## Feasibility check (2026-12-08, read-only, on the Pi)

- **Delisted stocks:** Alpaca has bars for 11 of 12 delisted or bankrupt names tried (TWTR, SIVB, FRC, BBBY...;
  the old HTZ only with symbol mapping off). Most are not in its asset list, so the list alone would leave out the losers.
  Fix: ask for every possible 1-4 letter ticker. Tested on "T": 18,279 tickers in 77 s, 733 with data, 269 of them
  not in the list. The full sweep is about 35 minutes. (5-letter tickers come from the asset list only.)
- **Eligible stocks** (price > $5, > 1M shares that day): about 950-1,400 on three sample days.
- **Spreads at 09:35**, 10 names on one day (2022-06-01): half-spread 0.7 to 19.7 bp. Our flat 5 bp is too low for
  some of them, so this round measures it.
- **News:** the news requests returned nothing for 2016, 2019 and 2022, so there are no news features.
- **Live data:** the free plan has full-market data only after 15 minutes; real time is $99 a month, about 24% a
  year of a $5,000 account. Hence the two versions below.

## Data

- 2016-01-01 to 2023-12-31 only. **2024+ is not downloaded.**
- Steps, all on the Pi with the data API only (plus one read of Alpaca's asset list for 5-letter tickers): ticker sweep; daily bars; the 09:30-09:34 bars of every eligible
  stock; 1-minute bars of each day's top 50; quotes for the picked trades. Estimate: 6-8 hours and about 1 GB.
- Bars are requested with symbol mapping off (`asof='-'`), so each day is stored under the ticker used that day (this
  also recovers the old HTZ). A renamed company starts a new 14-day history.
- Alpaca fills days without trading with zero-volume rows that repeat the last price (EMC 2016-2023). They are dropped.
- A ticker with a gap of more than 30 days is treated as a new company from then on (reused tickers).
- Exchange test tickers are removed. ETFs are kept (delisted ones can't be identified); their share is reported.
- Price and volume filters use raw values; returns and volume ratios use split-adjusted ones.

## Stocks in play, each day

Known before the open: average volume over the previous 14 days >= 1M shares; 14-day average true range > $0.50.
Known at 09:35: open > $5; relative volume = 09:30-09:34 volume / its average over the previous 14 days, >= 1.
Sort by relative volume. **The model trains on the top 50 and may trade only the top 20.** No early-close days.

## The model

- One row per (stock, day). **Features, all known at 09:35:** relative volume and its rank; overnight gap; opening
  5-minute return, range, position in that range and VWAP distance; gap and opening range divided by the 14-day
  range; returns over the previous 1, 5 and 20 days; distance from the 20-day high; 20-day volatility; log average
  dollar volume; log price; SPY's gap and opening 5-minute return; the top 50's average gap and opening return.
- **Target:** return from the entry to the 15:55 flat, clipped to +/-10% for training only.
- XGBoost regressor: 200 trees, depth 3, learning rate 0.03, subsample 0.8, column sample 0.8, min child weight
  100, seed 0. No tuning. Retrained monthly on all earlier months, at least 12, so predictions start in 2017.

## Two versions = two trials, both logged whatever happens

| | Entry | Live data needed |
|---|---|---|
| **A** `inplay_xgb_0936` | open of the 09:36 bar | real-time ($99 a month) |
| **B** `inplay_xgb_0952` | open of the 09:52 bar | free (15 minutes delayed) |

Same features, each with its own target. B is the one a $5,000 account could run. If only A passes, it must pass
again with $1,188 a year taken off a $5,000 account before anything else happens.

## Trading and costs

- Long only, no leverage, 25% slots, at most 4 a day, each dollar once a day, flat at 15:55 (as rounds 1 and 2).
- Buy up to 4 of the top 20 with the highest predictions, only where the prediction is above 0.25% (as round 2).
- If the entry bar is missing, there is no trade. If a stock stops trading, exit at its next available price, even
  on a later day; if there is none, count the position as a total loss.
- **Entry cost: 1 bp + the larger of 5 bp and the stock's own half-spread**, the median over the 10 seconds before the
  entry. If there are no valid quotes, 20 bp. **Exit cost: 1 + 5 bp.** Also shown at double cost.
  Picks are fixed before quotes are downloaded, and no profit figure is computed until the costs are in.

## Screen (research 2017-2019 and validation 2020-2023, after costs)

- CAGR above buy-and-hold SPY and above 5%/yr;
- a profit in at least 2 of 3 research years and 3 of 4 validation years;
- above an equal-weight basket of that day's 20 candidates, at the model's average invested share and with the model's
  average cost per trade (does the model add anything beyond being in these stocks?);
- above 5%/yr at double cost.

Reported, not judged: monthly rank correlation; return by prediction group, with the share from the 10 busiest days;
before-cost results; results without the 10 best trades.

A pass allows one gate-1 attempt on the holdout, only with the owner's OK, then at least 3 months on paper.

## If it fails (owner, 2026-12-08)

No automatic stop. We work out why it failed and use that for the next model:

- Write a short post-mortem in the report: was there a signal before costs, did costs remove it, was it a few days or
  stocks, did it fade over time?
- The detailed digging uses the **research period only** (2017-2019). Validation stays a yes/no check as far as
  possible: each time a model is designed around what validation showed, it stops being an independent test.
- The next model needs a stated reason from the post-mortem and its own plan, fixed before its results. Changing a
  threshold or setting until something passes doesn't count.
- Every model is logged as a trial, so the number of attempts is always visible.

## Known limits

- The 2016-2023 period has been used for earlier trials, and the idea comes from a paper on the same years, so a
  pass here is weaker evidence than usual. Only the holdout and paper trading would be new.
- Tickers with no Alpaca history stay missing. 5-letter delisted tickers may be missing.
- Minute bars don't show queueing or halts exactly; the double-cost run is the margin of safety.
