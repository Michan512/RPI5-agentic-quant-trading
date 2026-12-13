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
