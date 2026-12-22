# Daily strategies: why trials 1-31 failed, and what to change

**Status:** reviewed by Gemini 4 Neon on 2026-12-22 (verdict CHANGES; all 8 changes accepted and included below). Part A waits for owner decisions. **This file names holdout outcomes, so it must never be put into an agent prompt.**

Written 2026-12-22 from the trial log (`research/trials/trials.jsonl`), gate log (`research/gates/gate_log.jsonl`), reports in
`research/trials/` and each trial's lesson. Research = 2007-2019, validation = 2020-2023, holdout 2024+ (3 attempts used).
SPY: research +8.7%/yr, worst fall −55.2%; validation +12.1%, −33.7%; gate-1 holdout bar +17.3%/yr, worst fall −18.8%.

## What happened

**1. Stock-holding rules (trials 1, 12-18) looked strong only because of the universe.** The 19 stocks are today's winners, so
equal-weighting them made +21.7%/yr in research. Momentum on them made +22-30%. This is hindsight, and new agent ideas have been
ETF-only since 2026-11-30. Two of them (13, 18) still reached gate 1 and beat SPY on the holdout (+30.9%, +33.6% vs +17.3%), but
failed on a worst fall deeper than SPY's (−23.8%, −22.4% vs −18.8%) and a deflated Sharpe just under 0.95 (0.937, 0.949). PBO:
across all trials 14%, but that ranking is held up by the same survivorship bias in every period.

**2. ETF/SPY timing rules (23 trials) traded return for smaller falls, and the falls they avoided were mostly 2008.**
- Median excess over SPY: 0.0%/yr in research, **−5.4%/yr in validation**. Only 3 of 23 beat SPY in both periods, by 0.2-1.3
  points (19, 22, 23); trial 22 then failed gate 1 (14.3% vs 17.5% on the holdout).
- Median cut in the worst fall: 29 points in research (2008) but only 7 in validation. Trend and stop signals were too slow for
  the 2020 crash and rebound, and in 2022 stocks and bonds fell together, so bonds, the usual "safe" holding, didn't protect.
- Median Sharpe 0.67 in research (SPY 0.53) but 0.55 in validation (SPY 0.62).
- The 1962-2005 deep history (report only, unseen by the screen) agrees: the best timing rules (27, 29-31) made +10.6-11.8%/yr vs
  buy-and-hold +10.2%, with worst falls of −33% vs −47% and Sharpe 0.88-0.93 vs 0.73. That is a real risk-adjusted edge from slow
  bear markets (1973-74, 2000-02), but a small return edge.
- PBO for the ETF-only trials is 51%: the research-period winner was no better than a random pick in the other half.

**3. Why this structure can't pass the bar.** Gate 1 needs, on 2024+ (a strong bull market), a CAGR above SPY's AND a worst fall no
deeper than SPY's. A timing rule that holds bonds or cash part of the time earns less than SPY in a bull market almost by
construction. Its edge is a better return per unit of risk, and without leverage a better ratio can't become a higher return.
Lesson 31 says the same: reshaping the exit signal is a tweak of a lagging trend parameter and has been exhausted.

**4. Process notes.** Many agent ideas were variants of one family (trend or stop exits). Their own falsification tests often
weren't reported (21: no static-mix control; 22: no 50/50 control). Holdout attempts went to ideas with thin margins.

## Proposal

**A. A different idea, needing two owner decisions: turn the timing edge into return with modest leverage while calm.** Literature:
volatility-managed portfolios (Moreira & Muir 2017) and leverage-with-trend (Gayed & Bilello 2016, "Leverage for the Long Run").
One pre-registered rule, `spy_vol_managed_lev`:
- Exposure E = clip(0.16 / sigma20, 0, 1.5), where sigma20 is SPY's annualized volatility over the last 20 trading days. If SPY
  closes below its 200-day average, E = min(E, 1.0).
- E <= 1: hold E in SPY and the rest in SHY. E > 1: hold (E - 1) in SSO (2x S&P 500, trading since June 2006) and (2 - E) in SPY,
  so the weights sum to 1 and the exposure equals E.
- Weekly decisions. E is rounded to the nearest 0.25 so it changes only in steps, with no memory needed (the strategy sees only
  prices, and the Pi keeps 3 years). Weights drift between steps and are traded back weekly; turnover is reported against the
  300%/yr cap. sigma20 = standard deviation (ddof 1) of the last 20 daily SPY returns x sqrt(252). Before SSO has prices (June 2006)
  or if it is missing, E is capped at 1.0. No parameter search; 0.16 is about SPY's long-run volatility.
- Evidence: `research.agent.rules.screen` on research and validation (beats SPY and 5%, worst fall no deeper, turnover <= 300%,
  both periods), plus the 1962-2005 deep history. That needs a synthetic 2x series in `research/data/deep_history.py` (2x daily
  total return minus the T-bill rate and 0.9%/yr), a new cache key for its snapshot, updated `tests/test_deep_history.py`, and a
  cross-check of the synthetic formula against real SSO on 2007-2023 before the 1962-2005 numbers are trusted.
- Control: the same rule with the cap at 1.0, run on all three periods and reported beside the trial (trial 8, vol_target_15,
  differs in four other ways, so it is only a secondary reference).
- **Owner decisions first:** (1) add SSO under its own cap, `MAX_WEIGHT_LEVERAGED_ETF = 0.50` in `shared/limits.py`, enforced in
  `validate_weights()`, so no strategy can go above 1.5x; keep SSO out of the agent's `ETF_ROLES` for this first, manual trial (like
  trial 23), and tell the gate-2 reviewers about the cap only if it later reaches them. (2) Accept effective exposure up to 1.5x.
- **Not safe live yet:** the 3% daily-loss halt skips all orders that day, and the 15% drawdown pause stops trading without
  selling, so at 1.5x a fall could block the very trade that cuts exposure while SSO is still held. Before any paper or live use,
  the risk layer would need to allow risk-reducing orders during a halt or pause (an owner decision on `live/risk/`).
- Expected weak spots: sudden crashes start in calm markets (Feb 2020, Aug 2015, the 1987 one-day crash) when E is at its highest,
  so its worst fall could exceed SPY's; leveraged-ETF decay in choppy markets; 2x shares cost about 0.9%/yr.

**B. Process changes that need no new trial:**
- Rewrite the agent's SPY-timing brief (`knowledge.FOCUS_TEXT`) with these lessons, stated generally and saying nothing about the
  holdout: no more exit-signal reshaping; the validation years have no slow bear market, and in 2022 bonds fell with stocks;
  holding bonds or cash drags return below buy-and-hold in long rising markets; and test claims against what the harness
  reports (buy-and-hold, the logged benchmarks, the deep history), since it runs no custom controls. **Done 2026-12-22.**
- A deep-history pre-gate check (deep result must beat buy-and-hold on return and worst fall before a gate-1 attempt) needs the owner,
  must say what happens when a rule uses assets or signals absent from 1962-2005 (their weight drops to cash today), and would have
  to be wired into the automatic submission path (`research/agent/rules.py` or `session.py`), or autonomous sessions skip it.

## Verification
Run the trial through the normal screen (research + validation), log it whatever happens, write its deep-history result into the
report, and compare it with vol_target_15 (trial 8, the same rule capped at 1x) to see what the leverage added.

## Result of part A (2026-12-22): trial 42 `spy_vol_managed_lev` FAILED

Panel: Claude Opus 5.6 (high) and Gemini 4 Carbon (high); round 1 both CHANGES, round 2 both AGREE. Plan committed before data
(`vol_managed_lev_plan.md`); code by Gemini Helium, reviewed; 344 tests pass; adding SSO changed no earlier figure. Report:
`vol_managed_lev.md`.

| | Rule | SPY | Cap 1.0x control | Constant-E control |
|---|---:|---:|---:|---:|
| Research 2007-2019 CAGR / worst fall | +9.7% / −37.4% | +8.7% / −55.2% | +9.4% / −36.7% | +9.3% / −61.7% |
| Validation 2020-2023 | +8.7% / −25.8% | +12.1% / −33.7% | +8.8% / −23.3% | +12.2% / −34.5% |
| Deep 1962-2005 (unverified) | +10.2% / −47.0% | +10.2% / −47.4% | +9.6% / −44.9% | +10.7% / −55.6% |

**What it shows (research period for the digging; validation as yes/no):**
- Leverage added almost nothing. In research the rule beat its own 1x version by only 0.3%/yr, with three times the turnover
  (278% vs 88%, near the 300% cap) and a lower Sharpe (0.64 vs 0.71). It spent 44% of the time at 1.5x.
- Calm-then-crash years cost it, as feared: 2015 −9.2 points vs SPY (1.5x into August), 2011 −4.1. Calm bull years paid
  (2017 +10.9, 2010 +4.0, 2013 +3.9). Net: about a wash.
- Validation: the timing itself cost about 3.5%/yr. The constant-exposure control (1.03x) matched SPY; the rule made 8.7%.
  The loss is 2020 (−15.5 points): it cut to 0.25x by 20 March, correctly, but volatility stayed high, so it was back to
  only 0.5x by late May and missed the rebound. Lesson 31's "V-shaped crash" problem again, from the volatility side.
- The 2x cross-check failed (the formula ran 0.73%/yr above real SSO, limit 0.5%; correlation 0.995), so the deep result is
  unverified; even taken as is, it ties buy-and-hold with a lower Sharpe.
- This matches published out-of-sample work that found volatility-managed portfolios rarely beat holding the market once
  they can't use hindsight (Cederburg et al., 2020).

**Overall lesson for daily rules:** on SPY, any rule that cuts exposure after a fall and adds it back only after things calm
down misses V-shaped rebounds. Leverage in calm times doesn't pay for that. Trend, stop, credit, VIX and volatility
signals all share this lag. Since 2026-12-22 the agent brief says not to reshape exit signals.

## Change of direction (2026-12-22): designed on pre-2006 data, trial 45 FAILED

Owner: "keep thinking and figure a way out ... change the direction if you want". Panel: Claude Opus 5.6 and Gemini Carbon
(round 1), then two independent Opus 5.6 reviewers after Gemini's quota ran out (owner: "use opus as the second reviewer").
Leveraged trend was rejected (its 2007-2023 failure was predictable from trend_sma200); stacking SSO with Treasuries was
dropped (passive 2020-2023 prices already showed ~8%/yr vs SPY 12%). The surviving arm: industry momentum, always 100% in
4 of the 9 sector ETFs, **designed on Ken French data 1927-2005** that no trial had touched (plan `sector_rotation_plan.md`,
design `sector_design.md`, trial `sector_rotation.md`). Design rows are trials 43-44 (`kind: design`).

| | Rule (R1, 12-1 momentum, top 4) | Equal-weight 9 sectors | Market / SPY |
|---|---:|---:|---:|
| Design 1927-2005 | +12.6%/yr, −74.6%, Sharpe 0.75 | – | +10.0%, −83.7%, 0.60 |
| Research 2007-2019 | +8.1%, −48.4% | +8.8%, −53.5% | +8.7%, −55.2% |
| Validation 2020-2023 | +11.4%, −33.5% | +11.5%, −36.7% | +12.1%, −33.7% |

**Lesson:** an edge of +2.6%/yr that held in both halves of 1927-2005 was gone in 2007-2019 (−0.7%/yr against simply holding
the 9 sectors). Industry momentum is known to have weakened after 2000; with only 9 broad sectors there is little spread to
rank. The 2022 result (+4.4% vs SPY −18.2%) shows the rotation can help in a slow, sector-led bear market, but not enough to
lift the whole period. Equal-weight sectors themselves track SPY closely, so sector ETFs give little room to beat it.

**Where this leaves daily rules (both Opus reviewers' stopping rule, agreed before results):** the one candidate designed on
untouched data failed on 2007-2023, so more SPY/ETF rules tested on 2007-2023 would add little evidence. Honest options are in
PROGRESS.md.

## Stock selection on a survivorship-free universe (trials 46-48, 2026-12-22)

Plan `research/stocks/PLAN.md` (fixed before data, panel-agreed). Top 500 US stocks by dollar volume each month, delisted
included (1,959 hand-labelled securities, 87 reviewed joins, 350 endings), dividend-adjusted Alpaca bars, top 25 equal weight
with a hold band of 150 (fixed by turnover only), next-open fills, 6 bp per side. Report: `research/stocks/results.md`.

| Trial | Research CAGR (SPY, equal weight) | Validation CAGR (SPY, EW) | IC | Result |
|---|---|---|---|---|
| 46 design: big-cap momentum + low variance, Ken French 1963-2005 | +14.5% / +11.0% vs market +10.7% | | | B kept |
| 47 B: momentum + 52-week high + low vol | +12.0% (+14.5%, +11.7%) | +8.7% (+12.0%, +10.8%) | +0.025 (t 0.9) | FAIL |
| 48 A: walk-forward XGBoost on 7 price features | −4.1% (+9.2%, +7.1%), 522% turnover | +14.8% (+12.0%, +10.8%), worst fall −40.7% vs −33.8%, 427% turnover | −0.024 (t −1.7) | FAIL |

Lessons:
- **The universe itself lost to SPY.** Equal weight over the same 500 names trailed SPY by ~3 points a year in research and ~1 in
  validation: 2017-2023 was a mega-cap market, so any rule that spreads money across the top 500 starts behind.
- **B did what the factor literature says, but the edge was small and the period hostile.** It cut drawdowns (2018 −2.0% vs
  −5.0%, 2022 −5.9% vs −18.2%) and beat equal weight in research, but missed the 2019 and 2023 rallies. Its IC (+0.025) is
  in line with published momentum/low-vol ICs, which is too weak to beat a cap-weighted index over 7 years after costs.
- **The ML model learned noise.** Price-only features with ~6 years of labels gave a negative IC and 400-500% turnover. Its
  validation CAGR (+14.8%) came from 2020 (+50.8%) with a deeper worst fall than SPY: not skill.
- With the timing (trials 2-31, 39, 42), sector (43-45) and stock-selection (46-48) results, the evidence is consistent: on free
  daily data, simple rules don't beat buy-and-hold SPY after costs. Their real gain was smaller falls, not more return.

## Research meeting and design round (design rows 49-52, 2026-12-22)

Three colleagues (Gemini 4 Neon, two Claude Opus 5.6) and the planner proposed 13 ideas, swapped and ranked them; two designs
were fixed in `research/design_round/PLAN.md` (two review rounds) and run on pre-2006 data only. **Neither passed its kill tests,
so no 2007-2023 run was spent.**

- **D1 return stacking** (50% synthetic SSO + 25% trend gold + 25% trend 10y Treasury, 1973-2005): V2 (with a 200-day brake)
  beat the market in 1973-89, 1990-2005 and 1975-2005, cut the worst fall from −45% to −27% and lifted Sharpe 0.75 -> 0.92,
  but over 1981-2005 it made 12.459%/yr vs the market's 12.461%: fail (test 1). Gold added +6.2%/yr over bills in 1973-2005 but
  only +0.3% from 1981: the 1970s carried it. Report `research/design_round/stacking_design.md`.
- **D2 neural style/sector tilt** (numpy MLP, 20 seeds, vs a ridge twin and plain 12-month momentum; 60% market + 40% top 4 of
  13): 1990-2005 NN +12.37%, twin +12.54%, plain momentum +12.96%, market +10.67%. The network added nothing over a linear model
  or over momentum, and neither beat the random-portfolio 95th percentile. Report `research/design_round/nn_tilt_design.md`.
- Lessons: leverage through a 2x ETF costs ~1.6%/yr over bills, which eats most of what a diversifying sleeve earns outside the
  1970s; a small network on 13 monthly assets has too little independent data to beat a simple sort (its IC was no higher).

## Night of 2026-12-22/23: recovery leverage (D3, failed) and a data meeting -> "Clean SPY" proxy (D4, passed design)

- **D3, leverage only in recoveries** (`research/design_round2/`, design row 53): 1.5x (50% SSO) only after a >= 20% fall from the
  2-year high once back above the 200-day average; Ken French daily 1927-2005 + S&P 1962-2005. Failed kill tests 1-3: lost to the
  market 1927-1949 (4.9% vs 5.4%; the 1930s bear-market rallies), slightly deeper worst falls (e.g. -52.0% vs -49.2% 1980-2005),
  Sharpe below plain trend leverage. After 1950 it added ~1%/yr, but the plan was fixed and nothing is tuned.
- **Data meeting** (Gemini Neon + Carbon, clean context; `research/design_round3/MEETING.md`): the right data is slow, point-in-time
  fundamentals (profitability, asset growth, net share issuance; later insider buying); the right investment is cap-weighted US
  large caps, annual rebalancing, > 12-month holds (Australian CGT discount). Drop leverage. The binding constraint is data:
  survivorship-free stock prices here start in 2016, so the next stock trial waits for pre-2016 data.
- **D4 "Clean SPY" proxy** (design row 54): 1/3 each of large-cap high-profitability, large-cap low-asset-growth and low-net-issuance
  Ken French portfolios, cap-weighted, June resets, 1963-2005. **Passed all 7 kill tests**: 11.43%/yr vs market 10.67% and large-cap
  universe 10.53%, ahead in all three sub-periods, worst fall -42.5% vs -46.5% (1992-2005: -30% vs -45%), above all 1,000 random
  exclusions, junk mirror -1.6%/yr, every sleeve beats its own universe, survives 3x costs. Caveat: these anomalies were found on
  roughly this data, so this is necessary, not sufficient; only a stock-level 2007-2023 test can show they survived publication.
- Lesson: after 50+ price-only failures, the first design that passes uses information prices don't contain. Effort should now
  go into data (pre-2016 stock prices + point-in-time fundamentals), not more rules on prices.
- Side note: `research/data/french_style.py` (D2) weighted its IWM proxy with `cap.shift(1)`, a one-month double lag (French rows
  already hold beginning-of-month caps, confirmed again by D4's timing assertion). D2 failed on other grounds; not re-run.
