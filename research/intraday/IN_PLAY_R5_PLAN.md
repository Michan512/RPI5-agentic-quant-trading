# Day trading round 5: long and short model on stocks in play (plan)

**Status: fixed 2026-12-22, before round 5's data and results. Reviewed by Gemini 4 Neon in two rounds (6 + 3 changes, all accepted).** The owner decided (2026-12-22)
that day trading includes short selling and asked for this round. The plan is fixed by committing it before its data and
results; every rule here is fixed, and a change after a result is a new trial. The trial is logged whatever happens.

**Reason (from round 4's post-mortem, research period 2017-2019 only, `IN_PLAY_R4_POSTMORTEM.md`):** the model's only strong
signal is on the losing side: the lowest tenth of each day's predictions lost 1.14% after costs (round 3: 1.0-1.5% before
costs), while its top picks were about flat after costs. A long-only account can't use that. Validation results for the short
side have never been computed.

**Claude's expectation:** better than rounds 3-4, still more likely to fail than pass. The losers are often hard to borrow or
under the short-sale price test, and the rules below remove those trades.

## One version = one trial: `inplay_r5_ls_0952`

## The model

- Rows, features and timing: as round 4 (top 20 by relative volume on full trading days, 2016-2023; round 3's 20 features plus
  `half_spread_0936` and `log_quotes_0936`; entry at the open of the 09:52 bar; the free 15-minute-delayed data is enough).
- **Target:** the plain return from the 09:52 entry to the 15:55 flat (round 3's `target_0952`), clipped to +/-10% for
  training. One model serves both sides. XGBoost settings as rounds 3-4, no tuning; retrained monthly on all earlier months,
  at least 12, so predictions start in 2017.
- **Expected cost** of a round trip, known at 09:51: c = (1 + max(5, half_spread_0936)) + (1 + 5) bp, or 1 + 20 + 6 bp when the
  09:36 spread is missing.
- **Long edge** = prediction - c. **Short edge** = -prediction - c.

## Which stocks may be shorted

On the free plan at 09:51 the latest visible minute bar is 09:35 (15-minute delay). So:

- **Stand-in for "easy to borrow"** (Alpaca only shorts easy-to-borrow stocks, and there is no list for 2016-2023): the raw
  09:30 open >= $5 (already required of every candidate) and the average of close x volume over the 20 previous trading days
  >= $20 million (exactly 20 prior sessions needed, all within the ticker's current history segment, so a reused ticker never mixes two
  companies; otherwise no short). No short if the 09:36 spread is missing.
  ETFs and ETNs follow the same test.
- **Short-sale rule (SEC Rule 201), split-adjusted prices on both sides:** no short if yesterday's adjusted low <= 0.90 x the
  adjusted close of the session before it (yesterday must be the immediately preceding NYSE session, half days included, with a daily bar;
  else no short), or if any minute bar from 09:30 to 09:35 today has low <= 0.90 x yesterday's adjusted close. "Missing" means no
  minute bars at all in 09:30-09:35, which also means no short.
- These filters decide which shorts are ranked. After the 4 picks are fixed, a picked short is **dropped (not replaced)** if a
  minute bar from 09:36 to 09:51 has low <= 0.90 x yesterday's adjusted close: live, the broker would refuse the short at the
  bid, and nobody could see that bar before ranking.
- None of this applies to longs.

## Trading

- Each day, take up to 4 trades with the largest edge above **0.05%**, long or short, from the top 20. 25% slots, no leverage,
  at most 100% of equity long plus short (the owner-set account rules: each dollar used once a day).
- **Long exits:** as rounds 3-4 (flat at 15:55; if a stock stops trading, the next available price, even on a later day; if none,
  a total loss). No stop.
- **Short exits:** flat at 15:55, or a **broker-side stop order** at 1.10 x the entry price (needs no live data): from the bar
  after the entry bar up to the 15:54 bar, the first minute bar whose high >= the stop fills at max(stop, that bar's open). If a stock stops trading,
  buy back at the next available price, even on a later day; if there is none, the short loses 100% of its slot (return -1).
  One short then risks about 2.5% of the account plus any gap.
- The account value can't go below zero: if a day's return is -100% or worse, the account is at zero from then on (CAGR -100%; that day's return counts as -100% and every later day as 0, so no later year counts as profitable).
- **Costs:** entry 1 bp + max(5 bp, the measured half-spread before 09:52), or 20 bp without valid quotes; exit 1 + 5 bp, except
  that a short bought back on its stop or on a later day pays the same cost as its entry (1 bp + max(5 bp, measured
  half-spread), or 1 + 20 bp without valid quotes).
  Short return = (1 - entry cost) - exit/entry x (1 + exit cost). No borrow fee (Alpaca charges none on easy-to-borrow shares).
  Also shown at double cost.
- Picks are fixed before their 09:52 quotes are downloaded (only picks without a 09:52 quote from round 3 or 4 are fetched).

## Screen (research 2017-2019 and validation 2020-2023, after costs): as rounds 3-4

- CAGR above buy-and-hold SPY and above 5%/yr;
- a profit in at least 2 of 3 research years and 3 of 4 validation years;
- above the matched candidate basket: every day, the equal-weight long basket of the 20 candidates at the model's period-average
  long share (0.25 x average long trades a day), plus the equal-weight short basket of that day's shortable candidates (the
  same filters, the same late Rule 201 drop, the same stop and missing-exit rules) at the model's period-average short share;
  each side at that side's average entry and exit cost in the model's trades;
- above 5%/yr at double cost.

Reported, not judged: the long and short sides separately; shorts removed by each filter (and dropped late); stops hit; the short
side without the stop; the most-shorted symbols and the ETF/ETN share of shorts; a spot check of whether Alpaca lists today's
most-shorted surviving symbols as easy to borrow (read-only, on the Pi; current status only, so a rough check); monthly rank correlation; return by prediction group; before-cost results; results without the 10 best trades.

A pass allows one gate-1 attempt on the holdout, only with the owner's OK, then at least 3 months on paper.

## Before any paper trading (not part of the backtest)

- Shorting needs a margin account with at least $2,000 equity. Under the old pattern-day-trader rule an account under $25,000
  could make only 3 day trades in 5 days. FINRA replaced that rule with intraday margin standards effective 4 June 2026, but
  brokers may switch later; Alpaca's status must be checked.
- Alpaca doesn't short fractional shares, so a $1,250 slot can't short a stock above $1,250 and sizing is lumpy.
- The live risk layer would need short positions, a per-trade stop and the $5,000 limit worked out; none of that exists today.

## Known limits

- The easy-to-borrow stand-in is a guess; some stocks that pass it couldn't be borrowed, and some that fail it could.
- Rule 201 is applied from daily lows and minute bars; listing markets decide it from their own feeds.
- 2016-2023 has been used by trials 32-40; this is trial 41. A pass is weaker evidence than usual.
