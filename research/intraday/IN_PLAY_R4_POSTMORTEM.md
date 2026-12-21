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
