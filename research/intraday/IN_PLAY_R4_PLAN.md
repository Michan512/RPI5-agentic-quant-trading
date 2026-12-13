# Day trading round 4: cost-aware model on stocks in play (plan)

**Status: fixed 2026-12-13, before any round 4 data was downloaded.** The owner asked (2026-12-13) for round 4,
then rounds 5 and 6 if needed, with the goal of beating buy-and-hold SPY by day trading. The owner delegated each
round's plan to Claude, so this plan is fixed by being committed before the data and before any result. Every
rule here is fixed; a change after a result is a new trial. The trial is logged whatever happens.

**Reason (from round 3's post-mortem, `IN_PLAY_POSTMORTEM.md`, research period only):** costs were about three times the
edge per trade, and a wide spread at the entry predicted a bad trade even before costs. Round 3's model never saw the
spread, and it was trained on the raw return, with a fixed 0.25% bar standing in for costs.

**Question:** does the same in-play setup do better when the model sees each stock's spread and is trained on the return
*after that trade's own cost*?

Claude's expectation: more likely to fail than pass. A structural reason, measured on visible data only: most of SPY's
return comes overnight (2016-2019: +10.6%/yr close to open vs +3.8%/yr open to close; 2006-2015: +6.2% vs +1.0%). A
strategy that is flat every night gives that up, so it has to beat SPY's whole return during market hours alone.

## One version = one trial

`inplay_r4_net_0952`: entry at the open of the 09:52 bar, the version a $5,000 account can run on the free data plan.
The 09:36 version is dropped: $99 a month of real-time data used up the account in round 3's test.

## Data (new)

- SIP quotes for **every top-20 stock-day** (rank <= 20 on full trading days, 2016-2023; about 39,600 stock-days) in the
  10 seconds before 09:36:00. Same downloader and quote rule as round 3 (`deploy/fetch_in_play.py --stage quotes`),
  stored in a separate folder (`~/in_play_r4/`, copied to `research/data/raw/in_play/r4/`).
- On the free plan the full-market data is 15 minutes late, so the 09:36 quotes are visible from 09:51, before the
  09:52 entry. The 09:30-09:34 bars used by the features are visible from 09:50.
- After picks are fixed: SIP quotes before 09:52:00 for the picked trades only, as in round 3. These set the entry cost
  used for scoring.

## The model

- **Rows:** the top 20 by relative volume each full trading day (not the top 50 as in round 3): the cost-aware target
  needs a measured spread, and only the top 20 can be traded.
- **Features:** round 3's 20 features, plus `half_spread_0936` (median half-spread in bp, 09:35:50-09:36:00; missing if
  there are no valid quotes, left as missing for XGBoost) and `log_quotes_0936` (log of 1 + the number of valid quotes).
- **Target:** the return from the 09:52 entry to the 15:55 flat after costs:
  `exit / entry * (1 - exit_cost) / (1 + entry_cost) - 1`, with exit cost 1 + 5 bp and entry cost
  1 bp + max(5 bp, half_spread_0936), or 1 + 20 bp when the 09:36 spread is missing. Clipped to +/-10% for training only.
- XGBoost: the same settings as round 3 (200 trees, depth 3, learning rate 0.03, subsample 0.8, column sample 0.8,
  min child weight 100, seed 0). No tuning. Retrained monthly on all earlier months, at least 12, so predictions
  start in 2017.

## Trading and costs

- Long only, no leverage, 25% slots, at most 4 a day, flat at 15:55, the same exit rules as round 3.
- Buy up to 4 with the highest predictions, only where the predicted **after-cost** return is above **0.05%**. (Round
  3's 0.25% bar minus its average round-trip cost of about 0.2%: the same selectivity, now on the net scale.)
- **Scoring cost:** entry 1 bp + max(5 bp, the measured half-spread before 09:52), or 20 bp without valid quotes;
  exit 1 + 5 bp. Also shown at double cost. Picks are fixed before their 09:52 quotes are downloaded.

## Screen (research 2017-2019 and validation 2020-2023, after costs): unchanged from round 3

- CAGR above buy-and-hold SPY and above 5%/yr;
- a profit in at least 2 of 3 research years and 3 of 4 validation years;
- above the equal-weight basket of that day's 20 candidates, at the model's invested share and cost per trade;
- above 5%/yr at double cost.

Reported, not judged: monthly rank correlation (now on the net target), return by prediction group, before-cost results,
results without the 10 best trades, and the share of trades by spread group.

A pass allows one gate-1 attempt on the holdout, only with the owner's OK, then at least 3 months on paper.

## If it fails

The same rule as round 3: a short post-mortem using the research period only, and the next round needs a stated reason
from it and its own plan, fixed before its data and results.

## Known limits

- 2016-2023 has already been used by trials 32-38, and this is trial 39. Gate 1's trial count goes up each time,
  so a pass is weaker evidence than usual. Only the holdout and paper trading would be new.
- The training cost uses the 09:36 spread as a stand-in for the 09:52 one. Scoring uses the measured 09:52 spread.
