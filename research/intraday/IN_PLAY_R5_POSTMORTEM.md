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
