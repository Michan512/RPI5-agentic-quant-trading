# Progress log

**Read this first at the start of every session**, then `CLAUDE.md` (rules and commands). At the end of every session, update "Where we are" and "Next step" and add a dated entry to the history. Newest entries first.

Source of truth: `Pi 5 LLM Trading System — Proposal.pdf`.

## Core goal (from the proposal)

- Net return **above 5%/yr after all costs AND above buy-and-hold of an index ETF**.
- Hard limit: total loss never exceeds **$5,000** of deposited money.
- LLMs write and test strategy code; they **never** make a trade decision. The Pi runs approved code inside a fixed risk layer.
- Biggest risk is overfitting, so: a locked holdout, every trial counted, deflated Sharpe, then a 6-month paper period before the first go-live.
- Stages: **E** (published benchmarks, platform, paper trading on the Pi) → **D** (own research + gate 1) → **B** (autonomous agent). If nothing beats buy-and-hold out-of-sample after D, decide whether B is worth its cost before building it.

## Where we are (2026-12-22)

| Stage | Exit checkpoint | Status |
|---|---|---|
| E | 4 weeks of unattended paper trading on the Pi; ledger = broker; Pi weights = backtest weights | **Pi on `live-v5`, timers on:** 59/59 Pi tests, email alerts delivered, Alpaca PAPER $5,000 / 0 positions. First real run Tue 1 Dec 8:45 am AEDT filled $3,000 SPY (4.0776 sh, turnover-capped). Gmail app password and Alpaca paper keys rotated (2026-11-30). healthchecks.io heartbeat set up (2026-11-30). |
| D | ≥10 logged trials + gate 1 rejects a planted peeker and a planted overfit | **Met.** |
| B | Planted bad strategies rejected by reviewer agents over 3 rounds | **Met (2026-11-29, after recalibration).** Reviewers gpt-6.2-sol (effort high) + deepseek-flash; 3 clean rounds with every reply readable; both approve 60/40. Autonomous mode is on: monthly task "Quant research session" (1st of the month 09:00, 10 ideas, $5). |

- **Holdout: one attempt used.** Trial 13 `vol_scaled_momentum_buffer` failed gate 1 (owner-delegated decision): 30.9%/yr vs SPY 17.3% and equal-weight 21.9%, but its worst fall was −23.8% vs SPY's −18.8%, and its deflated Sharpe was 0.937 < 0.95. That version is retired. Agent sessions now submit screen-passers automatically (owner's choice, 2026-11-29).
- Round 2 (trials 6–10): **vol_target_15** and **sector_low_vol** met the pre-set round rule (beat 60/40 and 5%, worst fall ≤ SPY's, turnover ≤300%, in both periods). **But neither beat SPY in validation** (8.8% and 8.7% vs 12.1%), and gate 1 requires beating buy-and-hold on the holdout.
- No strategy so far beats buy-and-hold SPY in both periods.

## Next step

**Day trading: rounds 1 and 2 done (2026-12-07), nothing passed** (`research/trials/intraday_round1.md`, trials 32-35; `research/trials/intraday_model.md`, trial 36). Open:
1. ~~Gate 1 luck spread~~ **owner approved 2026-12-07:** intraday trials still count in n_trials (35) but are left out of the Sharpe spread (`gate1._trial_sharpes_daily`, test in `tests/test_gate1.py`). Luck bar 0.49 at 35 trials (was ~0.48 at 31; would have been 3.70). The 19 Dec session can submit to gate 1 as before.
2. ~~Round 2, one ML model~~ **done, failed, logged as trial 36** (details in the history). Claude recommends stopping day trading at this cost level and not tuning the model to pass; the owner wants another model tried (2026-12-08).
2a. **Round 3, a model on stocks in play: plan approved and fixed 2026-12-08** (`research/intraday/IN_PLAY_PLAN.md`). Owner: no stop rule; after a failure, work out why and use that for the next model. The download finished on the Pi (Tue 8 Dec 23:05 AEDT, 0 errors; code in `~/in_play_code/`, outside the trading repo). The model code was committed before any data was seen. Then, in order:
   1. ~~copy `~/in_play/` to `research/data/raw/in_play/`, compare checksums, check the data~~ **done 2026-12-09**;
   2. `python -m research.run_in_play_model picks` (counts only, no profit figures): **done 2026-12-10** (the owner ran it after a low-memory stop on 2026-12-09);
   3. copy its `picks.csv` (`research/trials/runs/in_play_model/`) to the Pi, run `--stage quotes --picks`, copy `quotes.csv` back: **done 2026-12-10**;
   4. ~~score~~ **done 2026-12-13: both versions failed**, logged as **trials 37-38** with the owner's OK (report `research/trials/in_play_model.md`, post-mortem included).
2c. **Rounds 4, 5, 6... (owner 2026-12-13):** keep going until day trading beats buy-and-hold SPY; the owner delegated each round's plan to Claude (fixed by committing it before its data and results; each round logged whatever happens; a gate-1 attempt still needs the owner's OK). **Round 4** plan `research/intraday/IN_PLAY_R4_PLAN.md` (committed 1a9683c): one trial `inplay_r4_net_0952`, the entry spread as a feature, trained on the after-cost return. Steps: (1) 09:36 quotes for all 39,640 top-20 stock-days, **running on the Pi since the afternoon of 2026-12-13 AEDT** (`~/in_play_code/run_quotes_r4.sh` -> `~/in_play_r4/`, log `~/in_play_r4/log.txt`, ~8 h); (2) when `~/in_play_r4/log.txt` ends with `QUOTES DONE` (if it says `GAVE UP`, re-run `~/in_play_code/run_quotes_r4.sh` with nohup; it resumes), copy `~/in_play_r4/quotes.csv` to `research/data/raw/in_play/r4/` and compare sha256 (expect ~39,640 rows at 09:36); (3) `python -m research.run_in_play_r4 picks`; (4) copy its `picks.csv` to the Pi, fetch the 09:52 quotes into the same folder, copy back; (5) `score --log`; (6) post-mortem, then the round 5 plan.
2d. **2026-12-22:** the round 4 download had died on 13 Dec (Pi restart, 2,672 of 39,640 rows); resumed 01:49 AEDT, same command, about 9 h. Round 4 will be logged as **trial 40** (its plan says 39). A separate idea, the SPY intraday step-out overlay (`research/intraday/SPY_STEPOUT_PLAN.md`), was planned, tested and **failed as trial 39**.
2b. Round 1's setups: closed unless the owner wants a different idea family (e.g. fewer, rarer trades; the cost per round trip is the wall). The intraday paper phase is not needed.
3. The downloader fixes reach the Pi with the next `live-v*` tag; not urgent.

**Owner decisions, 2026-11-28:**
1. Build stage B fully. The owner's view: LLM agents are the quants. They research, write code, backtest and trade actively, including deciding when to sell even if the base case is buy-and-hold.
2. Use a custom loop that borrows RD-Agent's design.
3. "Do what's most beneficial" (I skipped the RD-Agent trial run, since it needs keys and spend).

Kept from the proposal: the LLM writes and improves the trading *rules*, and the Pi executes them. No live LLM trade calls; that protects the $5k limit. Frequency is limited only by owner-set limits (gate 1 turnover <=300%/yr, 30%/rebalance on the Pi).

**To do, in order (updated 2026-11-29):**
00. **Owner:** after the first run, check `journalctl -u trading-daily --since today` and the healthchecks.io ping.
01. ~~Re-run the session~~ **done** (trials 15–19). ~~Owner questions~~ **answered and built (2026-11-29):** 2 holdout attempts per idea family per quarter; a stock bar scaled by stock share (matched passive mix). **Open owner question:** a fixed mix (e.g. T16, 75% equal-weight stocks + 25% gold) *is* its own matched mix, so it can only tie. Should fixed allocations be exempt from the stock bar (they'd still need to beat SPY and 5%, with a shallower fall)? The risk is that the stock part is today's winners, so they'd pass on hindsight.
00b. Pi live: timers on (checked 2026-11-29). First run Tue 1 Dec 8:45 am AEDT.
02. Commit today's uncommitted changes (DeepSeek → deepseek-flash, 300 s reviewer timeout, scheduler quoting fix, docs).
0. ~~Pi `.env` + install~~ `.env` done, broker check + dry run done; only `--enable` is left (above).
1. ~~Keys~~ **done**: Anthropic, OpenAI and DeepSeek are set as user-level variables. Claude Code's own process may hold stale values, so runs load them inline: `foreach ($n in 'ANTHROPIC_API_KEY','OPENAI_API_KEY','DEEPSEEK_API_KEY') { Set-Item "env:$n" ([Environment]::GetEnvironmentVariable($n,'User')) }`.
2. ~~First real session~~ **done** (trials 11–13). ~~Drill checkpoint~~ **met**. **Owner decision:** whether trial 13 (`vol_scaled_momentum_buffer`) gets its one gate-1 attempt (thin margins, see the history). Gate 2 can now run, so a pass could reach the paper books.
2b. Suggested check (~1 cent): run the reviewers on a known-honest strategy (e.g. vol_target_15). The drill only shows that they reject bad code, not that they'd pass good code.
2c. Next session: about `--ideas 5 --budget-usd 3`, with submit on if the owner is happy for gate-1 attempts to be spent automatically.
3. ~~Pi-side automatic promotion~~ **done** (`live/promotion.py`). ~~Drill~~ **done** (`research/agent/drill.py`). ~~Scheduler~~ **done** (`deploy/windows/schedule_research.ps1`, owner runs it). Next: the stage B checkpoint needs 3 clean drill rounds, which needs the 2 reviewer providers' keys.
4. When back with the Pi: `deploy/README.md`, 4 weeks unattended. Shadow books start recording on the first run.
5. Small: `requirements.txt` refresh (add `anthropic` for the research machine; drop torch); trend's 100% flips vs the 30% cap.

Still owner-only: live broker cash account + W-8BEN; tax agent; Telegram bot (optional, email alerts work).

## History

### 2026-12-22 (session 18, owner asleep): SPY step-out overlay failed (trial 39); round 4 download resumed
- Owner OK'd: commits and pushes to `main` for the round 4/5 work, extra historical downloads on the Pi (free Alpaca paper keys, separate folder), and shutting WSL down if memory runs short. Not OK'd: any gate-1 attempt. Review mode is on.
- **Overlay `spy_stepout_v1`:** hold SPY, step out when price breaks a volatility band with VIX >= 20, back in by 15:55. Plan reviewed by Gemini 4 Neon (5 changes, all accepted) and committed before code; code by Gemini Helium, reviewed, 13 tests, five planted rule breaks all caught.
- **After costs +14.0%/yr research (SPY +14.3%) and +6.1% validation (SPY +12.0%)**; before costs +15.1% / +11.9%. 31 and 177 step-outs. All four checks failed in both periods. All 208 trades reproduced by an independent implementation. Post-mortem: `research/intraday/SPY_STEPOUT_POSTMORTEM.md`.

### 2026-12-13 (session 17): round 3 scored: both versions failed (owner away; not logged yet)
- `score` (no `--log`): **inplay_xgb_0936** −9.3%/yr research, +0.1% validation after costs; **inplay_xgb_0952** −9.6% / +6.3%. SPY +14.8% / +12.1%. Before costs +2.1%/+11.7% and +2.5%/+18.0%. Both beat the candidate basket (−16% to −19%/yr) but failed SPY+5%, profitable years (except 0952 validation, 3 of 4) and double cost. Rank correlation +0.04 to +0.08, against ~0.02 in round 2. 09:36 with paid data: −42%/yr research; validation −100%, because $99 a month plus the losses use up $5,000.
- **Post-mortem** (`research/intraday/IN_PLAY_POSTMORTEM.md`, research period only, numbers from `python -m research.run_in_play_postmortem`; the report writer now includes the file). The signal is mostly on the loser side: the lowest prediction tenth lost 1.0-1.5% by 15:55, and the rest were close to zero. Costs (17-20 bp a round trip) are about 3x the +0.06% average edge. Tight-spread trades (≤5 bp) made +0.11% after costs, and wide-spread ones (>20 bp) lost even before costs. Not concentrated in a few days, but it is in a few trades (without the best 10: −19%/−21%). Faded within research (2017 positive, 2018-19 negative).
- ETF share (the plan says it is reported): 10.6%/12.9% of top-50 rows, 3.5-4.4% of trades. Flagged from Nasdaq Trader's current symbol directory (`research/data/raw/in_play/nasdaqtraded_2026-12-13.txt`), so it is a lower bound: delisted ETNs such as TVIX are missing.
- Pi check (read-only): live-v7, running normally, SPY 6.75 sh, equity $4,788 (−4.2%, SPY's own fall). The 2026-12-09 run started 4 h late (12:57 AEDT, probably after a restart) and refused to trade on stale data. It wasn't a rebalance day, so there was no effect. The Pi restarted again on 2026-12-13, and its journal isn't kept across restarts, so the cause can't be traced. **Owner option:** `sudo mkdir -p /var/log/journal && sudo systemctl restart systemd-journald` keeps logs across restarts.
- Laptop kept awake with a timed `SetThreadExecutionState` process while the owner was away.
- **Owner (later the same day):** OK'd logging round 3 (**trials 37-38**), and asked for rounds 4, 5, 6... until day trading beats buy-and-hold SPY, with round plans delegated to Claude. **Round 4** plan committed before its data (1a9683c); code by Gemini 4 Hydrogen from Claude's spec, reviewed (200c608; `research/intraday/in_play_r4.py`, `research/run_in_play_r4.py`, `tests/test_in_play_r4.py`; 22 tests OK with round 3 + holdout lock; a test pins round 3's module sha 0f85cb5198d7). Pi download of 38,168 09:36 quotes started 13:48 AEDT (1,472 seeded from round 3, same rule); about 8-14 h. It pauses itself 08:35-09:15 for the trading run.
- Measured on visible data, for the owner's goal: most of SPY's return comes overnight (2016-19: +10.6%/yr close to open vs +3.8% open to close; 2006-15: +6.2% vs +1.0%; 2020-23: +5.3% vs +6.2%). A day trader gives up the overnight part, which is the structural wall in every round so far.
- Session paused: the owner took the laptop. The keep-awake process was stopped; the Pi download carries on by itself.

### 2026-12-09 (session 16): round 3 data copied and checked
- 400 files, 981 MB, checksums identical to the Pi's. Daily: 10.96M rows, 8,882 tickers (3,237 not in Alpaca's current list), no duplicates or bad prices. Minute: 37.8M rows, none missing for the 99,100 top-50 stock-days on full sessions. The top-50 list recomputed on the PC is identical. Nothing after 2023-12-29.
- Opening bars are missing for 0.08% of eligible stock-days, mostly 2020-03-16 (market-wide halt at the open).
- **Known limit, left in (rules are fixed):** about 10 top-50 stock-days have a false overnight gap from spin-offs, reused tickers with a short gap, or bad split records (e.g. GOLD 2019-01-02, BHVN 2022-10-04, IAC 2020-07-01, DB 2017-03-21, TGNA 2017-06-01). They distort the gap and past-return features, not the same-day target.
- `picks` was stopped by low memory on the PC on 2026-12-09; the owner re-ran it on 2026-12-10 (297 s): 99,100 rows, 1,982 days, 4,445 symbols. Picks: 1,472 (09:36) and 1,735 (09:52), fewest in 2019 and 2023; 22/20 picks have no entry bar (no trade). Exits: 99,078 flat, 21 later day, 1 total loss (LFIN 2018-04-06, SEC suspension; never picked).
- Quotes fetched on the Pi (`~/in_play_code/run_quotes.sh`, 41 min, 0 errors), checksums identical. Valid quotes for 94.8% (09:36) and 93.8% (09:52) of picks; the rest take the 20 bp fallback. Median half-spread 10.0 bp at 09:36 and 7.5 bp at 09:52 (mean 14.4 / 10.4; 90th percentile 31 / 22), so the flat 5 bp of rounds 1-2 would have been too low for about 70% of these trades. Spreads widen from 2021. No profit figure computed yet.

### 2026-12-08 (session 15): round 3 plan (stocks in play), draft
- Owner: surely a model can work; asked for another. Read the stocks-in-play paper's rules, costs and results (full text searched for slippage): it charges no slippage or spread, and uses shorts and 4x leverage.
- Read-only check on the Pi (no files written, no orders): Alpaca has most delisted stocks, but a ticker sweep is needed to find them; half-spreads at 09:35 were 0.7-19.7 bp on 10 names; news requests returned nothing; real-time full-market data costs $99 a month, so version B decides on the free 15-minute-delayed data.
- Owner approved the costs and the two versions; no stop rule: learn from each failure. Plan fixed, then downloader and model built by Gemini 4 Hydrogen, reviewed and fixed by Claude (row alignment across symbols, ticker NA, a duplicated feature). Seven deliberate look-ahead/rule breaks were all caught by the tests.
- Alpaca data facts: `asof='-'` stores each day under the ticker used that day; days without trading come as zero-volume filler rows.
- **Bug in rounds 1 and 2:** 15 half days were traded as full days (MISTAKES #21). Fixed, re-measured, all verdicts unchanged; correction notes are in both reports.
- Correction to round 1's summary: before costs vwap_rev made +4.8%/yr in validation (−0.6% in research). Still below 5%/yr and SPY.

### 2026-12-07 (session 14e): day-trading model result (trial 36): failed
- The owner ran `python -m research.run_intraday_model` in their own PowerShell window; it finished. Results were shown to the owner before logging; owner OK'd logging.
- **After costs −9.6%/yr research (2017-19), −15.1% validation (2020-23)**, vs SPY +14.8%/+12.1% and the exposure-matched hold −12.3%/−12.2%. Before costs +1.6%/−4.0%. Profitable years 0 of 3 and 1 of 4; worst fall −54.3%. 1 of 8 checks passed (beat the hold in research).
- Rank correlation +0.022/+0.016: close to nothing. Edge per trade before costs +0.025%/−0.024% vs a 0.12% round trip.
- Checked: the top 1% of predictions gained +0.82% in validation while the trades lost money. Not a selection bug (every trade matches its row, price and prediction): 57% of those rows fall on 10 days, 8 of them in March 2020, and the 40 trades on those days averaged −0.42%. Report-only rows added. Don't build a crash-day rule from this; it would be fitted to days already seen.
- Full suite 274 OK (before the report-only rows were added).

### 2026-12-07 (session 14d): day-trading model (round 2) built, not yet run to the end
- Plan committed before any code. Features + walk-forward XGBoost + trading rule built by Gemini 4 Hydrogen from Claude's spec, reviewed by Claude; runner by Claude. Tests on synthetic data (causality, no training on the predicted month, a planted signal is learned).
- Two full runs were stopped by Claude Code because the laptop was low on memory: the first after 53 of 84 monthly models, the second after 80+ of 104 symbols. Neither had saved anything, and no results were seen. The runner now saves every symbol and every month (tests: a resumed run equals an uninterrupted one). Building rows peaks at ~1 GB for one symbol; the training stage's peak is not measured.

### 2026-12-07 (session 14c): day-trading round 1 (owner: run it)
- Owner chose the exposure-matched intraday hold as the timing benchmark (built + tested; PLAN.md screen updated). Dry run first, then logged: **trials 32 orb, 33 gap_fade, 34 vwap_rev, 35 intraday_mom. None passed; every check failed in both periods** except that vwap_rev beat its hold.
- After costs: orb −28.6%/−28.2%, gap_fade −10.2%/−16.9%, vwap_rev −24.1%/−21.6%, intraday_mom −27.2%/−28.4% (research 2016-19 / validation 2020-23), vs SPY +14.7%/+12.1%. Before costs: −0.6% to −3.7%/yr in research, so the edge before costs is about zero, and the 0.12% round-trip cost several times a day costs ~7-30%/yr. Not one profitable calendar year for any setup. SPY/QQQ only at 1+1 bp: −3.1% to +0.3%. Intraday momentum (Gao et al. 2018) wasn't there in 2016-2023 even at minimal cost.
- Runner: `python -m research.run_intraday_round1` (loads one symbol at a time, ~150 MB RAM, ~15 min; skips trials already logged). `run_overfit` skips intraday trials (different data). The agent prompt (`knowledge._fmt`) crashed on intraday trials (no turnover field): fixed, and intraday trials are labelled there.
- Found: intraday Sharpes inflated gate 1's luck bar 7x (0.49 -> 3.70). Owner approved leaving them out of the Sharpe spread while still counting them as trials; done, with a test.

### 2026-12-07 (session 14b): minute data checked and cleaned
- Scan of all symbols, 2016-2023 (trading gaps > 5 days, overnight jumps outside 0.6-1.6x, thin days). Found: **EMC** reused ticker (original bought by Dell 2016-09-07; data again from 2023 for a different company). OXY 2020-03-09 −42% is real (oil price war). RTX 2020-04-03 (−70%, Carrier/Otis spin-off) and UA 2016-04-08 (−47%, class C shares) are corporate actions the split adjustment misses: a known limit for the gap fade only (PLAN.md). BKNG/CMG have many minutes with no trades (high-priced in 2016); normal.
- **Guards:** downloader stops a symbol at its first empty year after data; loader ignores files after the first gap year in `missing.json`. EMC 2023-2025 moved to `research/data/raw/minute_quarantine/` (not deleted).
- **Ranker bug:** Alpaca's multi-symbol request returned no rows for some symbols that single requests return. All 16 "missing" names were checked one by one under their 2016 tickers: only **DOW** (Dow Chemical, $508M/day) is above the #100 cutoff (HON, $415M), so **DOW replaces HON** (recorded in the list's `corrections`; no results existed yet). DOW downloaded on the Pi for 2016-2018 only (data ends 2017-08-31, the DowDuPont merger; the 2019+ DOW is Dow Inc.). The ranker now retries batch-missing symbols one at a time (test added). 15 names reported as missing (STI, SNDK, TE have no data under any ticker).
- Pi: `~/minute_bars` and the DOW download deleted after checksum checks (972 + 2 files identical). The trading timers were untouched.

### 2026-12-07 (session 14): Pi side of day trading (over SSH, owner gave full rights)
- The Pi had already switched to `live-v7` at 04:00 (64/64 Pi tests). Downloader runs as `python -m deploy.fetch_minute_bars` (running the file by path can't import `live`; usage note fixed in the repo, not yet released).
- Alpaca ranked all 509 candidates on the first 20 trading days of Jan 2016 (it has no 2015 bars); 16 candidates have no Alpaca data (vs 113 missing on Yahoo). Top 5: AAPL, META, AMZN, MSFT, NFLX.
- Full download: 104 symbols, 968 files, 107M rows, 1.8 GB, 0 errors, ~4 h. 11 symbols are partial because they were acquired or delisted (BRCM, BXLT, YHOO, TWX, AET, ESRX, APC, CELG, AGN, PXD, EMC). Copied to `research/data/raw/minute/` (1.4 MB/s over Tailscale); checksums identical. Loader check: SPY 2,012 days x 390 bars; holdout lock holds (data stops 2023-12-29).
- Paper account (read-only check): **margin** (multiplier 2, shorting on). The Alpaca SDK says the pattern-day-trader fields were removed from Alpaca's responses on 2026-07-06 after FINRA's intraday-margin migration. The backtest keeps cash-account discipline anyway.
- Found: reused ticker EMC (see Next step). Paused at the owner's request before the full data scan finished.

### 2026-12-06 (session 13): day trading phase 0 + phase 2 (engine)
- **Owner confirmed phase 0:** costs 1 bp + 5 bp per side decide pass/fail (double cost also shown); a SPY/QQQ-only line at 1+1 bp is information only. Screen unchanged (but see the open question below). Alpaca cash-vs-margin / under-$25k rules: still the owner's check.
- **Released `live-v7`** (payout + dividends + minute-bar downloader), after 244/244 tests passed. (The remote had a LICENSE edit made on GitHub; rebased onto it.) **Owner on the Pi:** after the update, run `deploy/fetch_minute_bars.py` in tmux (first `--symbols SPY --years 2016` as a smoke test), then copy `~/minute_bars/` to `research/data/raw/minute/` along with `universe_2016_alpaca.json`.
- **Phase 2 built** (Gemini 4 Hydrogen from Claude's spec; Claude reviewed and fixed): `research/intraday/settings.py` (25% slots, max 4 a day, flat 15:55), `setups.py` (ORB, gap-down fade, VWAP reversion, intraday momentum; each `decide()` sees only bars up to the decision), `engine.py` (session calendar from SPY's bars; no trades on early-close days; next-bar-open fills; slot allocation by entry time then 2015-volume rank; per-side costs; matched plain trade; yearly summary), 14 tests. Rules settled before any data: momentum exits at 15:55 (the global flat rule wins over "sell at the close"); gap fade and momentum decide at the first bar at or after 09:34 / 15:29. Claude's spec said "last bar <= 09:34", which peeks (it needs the next bar to know); the executor's exact-bar version was causal but skipped minutes with no trades, so Claude changed it. Fixed a wrong test (the VWAP hand case's price snapped back above VWAP). Mutation check: the look-ahead test catches both the "last bar <= 09:34" peek and a final-close peeker. Speed: ~0.7 s per setup for 10 symbols x 250 days.
- **Found on synthetic noise (open owner question):** the matched plain trade (buy the same stock at 09:30 on the same days) has look-ahead for setups that pick days by intraday moves. On random prices ORB's matched trade made +134%/yr and VWAP's −95%. It's only fair for gap fade. Claude's recommendation: replace it with an **exposure-matched intraday hold** (the same symbols' open->15:55 return on every session day, scaled to the setup's average invested share), which is causal. It needs the owner's OK, since it changes a fixed screen; it must be decided before the data arrives.

### 2026-12-05 (session 12): yearly profit payout; day-trading plan proposed
- Owner wants money out of the account now and then. Agreed design (owner): **profits only above a floor** = money deposited ($5,000). Never sells while below it; fixed code, no LLM. Owner picked **yearly** (last trading day of the year) after the study showed less frequent checks pay slightly more: 2007-2023 total delivered (paid + end) monthly $12,805, quarterly $12,941, half-year $13,126, yearly $13,499, vs never paying $23,175. Payouts are lumpy: 2008-2011 paid $0 (the account was below the floor). Yearly also means every sale is of shares held >12 months (CGT discount; confirm with a tax agent).
- Built (Gemini 4 Hydrogen from Claude's spec; Claude reviewed and fixed): `live/payout.py` (rule, held-cash accounting, CLI `--status/--deposited/--withdrawn/--off/--on`), engine works on effective equity/cash (broker − held), flow-adjusted history for the drawdown pause / daily-loss halt, payout line in the run alert, weekly report and status. **Bug found in review:** a payout on a day the turnover cap binds made the planned portfolio sum above 1 and failed every later run; fixed in `plan_orders` (cap starts from holdings scaled to equity, so the forced payout sale isn't counted as turnover). Regression test fails without the fix. Parity test runs with payouts off (as with the turnover cap). Study bug fixed: the last day of a window could never pay.
- `research/run_payout_study.py` -> `research/trials/payout_study.md` (not trials: a cash-flow rule on the SPY benchmark).
- **Not deployed:** needs a commit + `live-v*` tag for the Pi. First possible payout: 31 Dec 2026, if the account is >$5,020.
- **Dividends added (owner chose Claude's recommendation):** yearly payout = max(profit above floor, dividends received that year after US tax), the dividend part only from cash. Broker interface gained `dividends(start, end)` (Alpaca: account activities DIV/DIVNRA/...; fake broker: `credit_dividend`). Study (SPY dividends from Yahoo, 15% withholding assumed): 2007-2023 total $7,969 either way, $0 years 6 -> 0 (bad years pay ~$60-85). Found: the live buy_hold never reinvests dividend cash; vs reinvesting, that cost ~$530 over 2007-2023 in the study (profits-only $7,969 idle vs $8,499 reinvested). Not changed; owner to decide later. Unknown: whether Alpaca paper credits dividends at all (check with `python -m live.check_broker` on the Pi).
- **Day trading (owner 2026-12-05):** stocks allowed for this hand-built test; universe = SPY/QQQ/IWM/DIA + the 100 most-traded US stocks as of Jan 2016 (point-in-time, fallen and acquired names included or reported missing); free Alpaca minute data downloaded on the Pi; new `research/intraday/`. Plan: `research/intraday/PLAN.md` (rules fixed before results; phase 0 = owner confirms costs, screen and the day-trading account rules).
- **Day trading step 1 built (2026-12-05):** `research/intraday/universe.py` rebuilt the 2016 S&P 500 (509 names; Wikipedia's change history moved to "Historical components of the S&P 500") and ranked it on Yahoo 2015 volume -> `universe_2016.json` (frozen; holds all candidates). 113 candidates have no Yahoo data because they were delisted by 2026 (Celgene, Allergan, Yahoo, EA, Kellogg...), so the Pi re-ranks all 509 with Alpaca's own daily bars (2015 if Alpaca has it, else the first 20 trading days of Jan 2016) before downloading: `deploy/fetch_minute_bars.py` (data API only; resumable; writes `universe_2016_alpaca.json` + bars to ~/minute_bars). Laptop loader `research/data/minute.py` (regular session, New York time, holdout lock). **Next:** get the downloader onto the Pi (tag live-v6, which also ships the payout, or copy 2 files), run it, copy the folder to `research/data/raw/minute/`, commit the Alpaca-ranked list.
- **Superseded:** day-trading experiment plan (stocks + SPY; minute data via the Pi's Alpaca paper keys or paid data; new `research/intraday/` folder; 4 pre-set setups: opening-range breakout, gap fade, VWAP reversion, intraday momentum; same split dates; paper-only on a second Alpaca paper account). Claude's expectation: they trail SPY after costs.

### 2026-12-05 (session 11): first scheduled run failed; launcher fixed; run redone by hand
- **What happened (Windows event log):** the laptop was in Modern Standby at 9:00, and this laptop ignores task wake timers in that state, so nothing ran. A key press at 10:13 woke it, and the missed run started (StartWhenAvailable). There was no network yet (DNS failures), so the fetcher got 0 rows. At 10:15 it went back to standby (idle timeout after the lock screen turned the display off): ES_SYSTEM_REQUIRED alone doesn't hold off Modern Standby. The drill ran with no network, so both reviewers were "unreadable" and the round was **dirty, resetting the stage B checkpoint**. The session was killed (0xC000013A); no trials, ~$0 spent.
- **Fixes in `deploy/windows/research_run.py`** (drill and reviewer rules unchanged): it also requests the display (ES_DISPLAY_REQUIRED keeps Modern Standby away), and waits up to 10 minutes for DNS (Yahoo + Anthropic) before any step. With no network the whole run is skipped (exit 3), so no dirty drill round is recorded. 5 launcher tests. WakeToRun stays on but doesn't work on this laptop: the run happens the next time it's opened after Sat 9:00, and the lid must stay open while it runs.
- Redone by hand (owner OK): 2 manual drill rounds, both clean with readable reviewers, then the full run through `research_session.cmd` (drill round 3 + 10-idea session + pending queue).
- **Drill checkpoint MET again** (3 clean rounds). **Session 20261205-061213:** 8 trials (#24-31), 0 passed the screen, $5.94 of $6 (the cap stopped it before ideas 9-10; the scan cost $0.30, 56 pages, Goldman/MS/JPM/BlackRock/Vanguard outlooks; no 13F or fund letters found). First session using the dossier, signal data (VIX curve, credit, yield curve) and deep history. Pattern: several trend variants beat buy-and-hold over 1962-2005 with much smaller falls (#27 curve-gated trend +11.8% vs +10.2%, #31 +11.0%, #30 +10.8%), but all lagged in 2020-23 (V-shaped 2020, choppy 2022, the 2019/2022-23 inversions with no recession). PBO 51% (coin flip). The laptop has no alert settings, so the summary email wasn't sent.

### 2026-12-04 (session 10c): scheduled run keeps the laptop awake
- Found: the laptop sleeps after 3 minutes idle (plugged in and on battery), and the task didn't wake it, so a session would have paused a few minutes in. Fix: `deploy/windows/research_run.py` runs the four steps (prices, drill, session, pending queue) while holding a Windows "system required" request (no admin; released at the end, even on failure); `research_session.cmd` now calls it. The task has **WakeToRun** on (set on the live task and in `schedule_research.ps1`). Closing the lid or shutting down still stops it; a missed run starts as soon as the laptop is next awake and logged in. Owner asked about running research on the trading Pi: no, because the Pi holds the broker keys and the agent reads the open web (prompt-injection risk). A second Pi with no broker keys is the upgrade path if research ever needs to be always on.

### 2026-12-04 (session 10b): signal data + deep-history check
- Owner asked what a Wall Street quant has that this system lacks; agreed to close gaps 1 (too little history for timing: 2007-2023 has ~3 crashes) and 2 (prices only). Owner choices: Yahoo-only signals (no FRED path on the Pi), deep history **report only**, Shiller dividends with a cross-check.
- **Signals:** `REFERENCE_ROLES` + `ref()` in `shared/universe.py`: ^VIX, ^VIX3M, ^TNX, ^IRX, ^MOVE, HYG (data-only; the Pi already downloads ALL_SYMBOLS and its freshness check ignores reference series). Agent code must use `ref()` (checks refuse the symbol strings, a tightening). Units checked (yields in percent). FRED's high-yield OAS is now only 3 years long (licensing), so credit stress = HYG vs IEF. Benchmarks unchanged (buy-hold, 60/40, trend identical; the stock benchmarks moved in the 8th decimal from today's re-adjusted stock prices).
- **Deep history:** `research/data/deep_history.py`. 1962-2005 panel: S&P 500 price + Shiller monthly dividends (public CSV mirror; no new dependency), spliced to ^SP500TR from 1988; SHY = T-bill accrual from ^IRX; ^TNX/^IRX/^VIX (VIX from 1990); opens = closes (fills a day later). Cross-check vs ^SP500TR 1988-2005: gap −0.06%/yr (ok). Every agent rule gets a sandbox "deep" job after its research run; the summary goes into the trial extras, the lesson and the past-trials list. Never in `results` (so not in the deflated Sharpe), the screen or the gates. Deep benchmarks: buy-and-hold +10.2%/yr (fall −47%), trend_sma200 **+10.7%** (fall −33%; 2000-02 −5% vs −47%).
- **Logged as trial 23** at the owner's request: `spy_trailing_stop_10` (author claude). It **passes the screen** (research +9.5% vs SPY +8.7%, fall −35.7% vs −55.2%; validation +12.3% vs +12.1%, fall −30.9% vs −33.7%; turnover 96%/138%), but it was **not submitted to gate 1**: the owner decides. Claude's view: thin validation edge, and it lags over 1962-2005.
- Plumbing check (now trial 23): the 10% trailing stop that led on 2007-2019 trails buy-and-hold over 1962-2005 (+9.8% vs +10.2%). No rule dodged the one-day 1987 crash.
- Built by Gemini 4 Hydrogen from Claude's specs; Claude reviewed, fetched the real data, ran the cross-check and real sandbox jobs.
- **Next:** the first scheduled session (Sat 5 Dec 9:00) uses all of this. Item 3 from the gap list (after-tax evaluation) still open; needs the owner's tax details.

### 2026-12-04 (session 10): price dossier + entry-price helper
- Owner idea (brainstorm): at each fortnightly meeting, the LLMs also see the price history of what's held, and either change the code or keep it, selling at a price that maximises profit. Discussed two problems: (1) prices from 2024 on are the locked holdout, so showing them would make gate 1 meaningless; (2) an LLM picking a sell price is a trade decision (core rule) and can't be backtested. **Owner chose options 1 + 2:**
- **1. Price dossier** (`research/agent/dossier.py`): for the ETFs the live rules hold (from `live/approved.json`, plus SPY under the spy_timing focus), visible data only (up to 2023-12-31): snapshot, calendar years, 5 deepest falls, and a fixed 6-rule exit study run through the real engine on the **research period only**. Goes into every idea prompt (not the cached brief); the session report has a "Price dossier:" line; trials record `extra.price_dossier`. On by default (`config.PRICE_DOSSIER`), `--no-dossier` skips it. SPY's research-period exit study: buy-and-hold +8.7% (fall −55.2%), 10% trailing stop +9.5% (−35.7%), 200-day trend +4.4% (−20.8%).
- **2. Entry-price helper** (`shared/positions.py`, `track_position`): take-profit / stop-loss / trailing-stop / exit-signal rules with cooldown and re-arm. **Design constraint found:** the Pi only downloads 3 years of prices, so the helper replays only the last `lookback` (default 378, max 500) days starting flat; the result is the same with 3 or 18 years of history (tested, with the signal recomputed from the short history as on the Pi). Allowed in agent code (`checks.py` allowlist, an addition, not a loosening) and documented in the brief. Ran in the Docker sandbox: passes the look-ahead test.
- **Not logged (owner to decide):** the sandbox plumbing check ran a 10% trailing stop on SPY and showed its validation result (+12.3%/yr, fall −30.9%; buy-and-hold 12.1%). The rule says every candidate evaluation is a trial.
- Built with the new global planner/executor setup (Gemini 4 Hydrogen wrote the code from Claude's specs; Claude reviewed, strengthened the window test, added the cache version and the `SHARED_SUBMODULES` entry).
- Note: the dossier changes only when holdings change (visible data ends in 2023); the fresh information each fortnight is still the news scan.

### 2026-12-02 (session 9): research focus = SPY timing
- Owner: buy-and-hold never sells (only the $5,000 hard stop does). The owner wants SPY at the core, with a rule that sells at the right time and buys back. While out of SPY, it holds other ETFs the rule likes, else cash (still ETF-only). The agent finds the rule; the code decides.
- Owner: same-day buy/sell makes little difference, so decisions are slow (weekly/monthly rebalance). Agents (quants + reviewers) research, read news and reports, and write code at their meetings; the code makes the keep-or-sell call.
- Added `RESEARCH_FOCUS = "spy_timing"` (`research/agent/config.py`) and `knowledge.FOCUS_TEXT`/`_focus()` (a section after GOAL in the brief). Gates, screen, checks and risk limits are unchanged. 3 tests added; 177/177 pass.
- Not possible yet: agents can't fetch live news (the sandbox has no network, and the data is prices only). A news/report feed would need a historical archive to backtest without hindsight, so it's an owner decision for later.
- **Market scan built (owner OK, same day; option 1).** Once per session, the researcher reads the web (Anthropic `web_search_20260209` + `web_fetch_20260209`, max 8 searches / 4 fetches, `pause_turn` resumed up to 3 times) and writes notes with sources. The notes go into the idea prompts (user message, so the brief stays cached), labelled untrusted and hypothesis-only. They are saved to `research/agent/state/market_notes/<session>.md` with the returned URLs; trials record `extra.market_notes`. Reviewers and critics never see them. A failure or a hit cap skips the scan, and the ideas go ahead.
- Spend: search fees ($0.01 each) are recorded, and the worst case (searches + 300k page tokens) is reserved against the caps. Session cap raised to **$6** (owner): `SessionBudget.usd` and `schedule_research.ps1`, and the task was re-registered (fortnightly Sat 09:00, 10 ideas, $6; next run Sat 5 Dec).
- Tests: 8 market-scan tests added; 184/184 pass. **Not yet run against the real API.** Next: `python -m research.agent.session --scan-only --budget-usd 2` (about $0.50, owner OK) to check note quality before Saturday.

### 2026-12-02 (session 8): Pi dashboard
- First live paper run (Tue 1 Dec 08:45 AEDT) filled $3,000 SPY (4.0776 sh; turnover-capped from $5,000).
- Added read-only `live/status.py` (`python -m live.status [--fake] [--no-broker] [--pretty]`), `Ledger.read_only` + query helpers in `live/ledger/db.py`, and read-only `account_detail`/`position_details` in `live/broker/alpaca_adapter.py`.
- Added `tests/test_live_status.py` (5 tests) and wired it into `deploy/update_pi.sh`; tests: 174/174.
- Extended `~/pimon` on the Pi with a **Projects → Trading** page (Tailscale-only, cached 60 s via subprocess to `live.status`, keys never leave `~/trading`).

### 2026-11-30 (session 7): credentials
- Owner rotated the Gmail app password and the Alpaca paper keys (Pi `.env`); the old ones had been pasted into chat and are revoked.
- Checked: healthchecks.io needs only `HEALTHCHECK_URL` in the Pi `.env`. `daily.py` loads `.env` through `pi_broker()` before alerts and the ping, and pings OK on completed/duplicate/skipped/halted runs (holidays included) and `/fail` on crashes or catch-up runs during market hours. Owner then set up healthchecks.io (Cron `45 16 * * 1-5`, America/New_York, 2 h grace; `HEALTHCHECK_URL` in the Pi `.env`). Laptop `.env`: nothing on the laptop reads it, so the owner is deleting it.

### 2026-11-30 (session 6): range-of-outcomes report
- Owner asked for real performance. There is none yet: live = SPY buy-and-hold on $5k paper; Pi's first run is Tue 1 Dec; the fake account has run 2 days.
- Built `research/engine/robustness.py` + `python -m research.run_robustness` (tests: `tests/test_robustness.py`). One 2007–2023 backtest per strategy (holdout untouched); every rolling 12-month window, a paired 21-day block bootstrap (5,000 years), calendar years. Not logged as trials (no new idea, no rule change). Output: `research/trials/robustness.md`.
- Headline: SPY median year +13.7% (+$685 on $5k), lost money in 21% of windows, worst −47%. Of the ETF strategies, sector_low_vol has the narrowest range (bootstrap 90% band −8.8% to +26.1%) but beats SPY in only 41% of windows. The stock strategies look best, but that's survivorship bias.
- Built the PBO report: `research/engine/overfit.py` (CSCV, Bailey et al. 2015) + `python -m research.run_overfit` (tests: `tests/test_overfit.py`). It rebuilds all 22 trials' daily returns on research+validation (agent code in the sandbox only; every source hash matched the log). The XGB trial takes ~10+ min the first time and is cached after that; use `--skip-slow` to leave it out.
- Result: PBO for all trials 14% (agent-only 1%). That looks good, but it's survivorship: the picks are the equal-weight-stock trials 16/14, whose hindsight universe wins in every period. **ETF-only trials: PBO 45% (close to random), and the pick beat SPY in only 10% of splits (median −4.8%/yr).** So the ETF search shows no transferable edge over SPY yet.
- **Owner decisions (2026-11-30):** (1) PBO stays a report only, shown in each session summary (`Session._luck_line`, CLI sessions only; failures print "unavailable" and never stop a session). (2) The agent is ETF-only: `ALLOW_SINGLE_STOCKS = False` in `research/agent/config.py`. The brief drops STOCKS; `_check` rejects code naming STOCKS; a sandbox run that holds any stock goes back to the fix loop without results and isn't logged. Screen, gates and the Pi are unchanged. Tests: 166/166.
- Alerts by email (owner 2026-11-30: Telegram codes never arrived). `live/notify.py` sends through every configured channel: email via built-in smtplib (`SMTP_USER`, `SMTP_PASSWORD` = Gmail app password, `ALERT_EMAIL_TO`), Telegram still optional. Test with `python -m live.notify --test`. `deploy/README.md` updated. **Done 2026-11-30:** tagged `live-v5`; Pi updated (59/59 tests), `live.notify --test` delivered by email; timers unchanged (first daily run Tue 1 Dec 08:45 AEDT). The Gmail app password and Alpaca paper keys were rotated the same day.
- Live check: the next fortnightly session (Sat 09:00) should propose ETF-only ideas, and its summary should end with the luck line.

### 2026-11-29 (session 5, cont.): desk meeting + fortnightly research
- Owner asked why the result is "just SPY" when the idea is 3 LLMs acting like quants. Answer: SPY is the default until something beats it; the build had one thinker and two end-of-line vetoes, run monthly. Owner chose (with measured cost estimates) **fortnightly sessions + a 1-round desk meeting**. Unchanged: the drawdown rule, and no live LLM trading.
- **Desk meeting** (`session._desk_meeting`, `reviewers.CRITIC_SYSTEM`/`critique`): before any backtest, GPT and DeepSeek critique the hypothesis and code (no results shown). Claude revises or keeps it with a reason; only the tested version is a trial. The transcript goes in the trial's `extra.desk_meeting` and the session report. One spend ledger covers researcher + critics. Gate 2 stays blind (stateless API calls).
- **Lessons now see the matched-mix control** (the agent had complained it was never reported).
- **Schedule:** `schedule_research.ps1 -Weeks 2` → every 2 weeks, Saturday 09:00, 10 ideas, $5 cap. First run Sat 5 Dec.
- **First desk-meeting session** `20261129-092905`: 3 trials (20–22), $1.20, i.e. **$0.40/idea** (propose $0.22, revise $0.15, critics $0.02, lesson $0.01). Expect about **$4 per 10-idea session, about $8.70/month, about $104/yr** (above the earlier $79 estimate, because proposals grew with the longer brief). Critiques were substantive; Claude revised all 3, accepting some points and rebutting others.
- **T22 `rate_regime_style_tilt_12m`** (growth/value tilt from 12-month Treasury momentum; uses the new IWF/IWD) passed the screen by 0.3–0.6 points and **failed gate 1**: holdout 14.3%/yr vs SPY 17.5%, deflated Sharpe 0.78, worst fall −19.4% vs −18.8%, failed doubled costs and shifted start. Holdout attempts used: 3 (two momentum, one rate/style). Nothing promoted.

### 2026-11-29 (session 5, cont.): Pi switched to live-v4
- Tagged `live-v4` = 8d228c9 and switched the Pi by hand: prices fetched first with the new universe (50 files), then checkout, 56/56 Pi tests, Alpaca PAPER $5,000 / 0 positions, dry run buys $3,000 SPY, AUD/USD recorded (0.6636). Timers unchanged: first real run Tue 1 Dec 8:45 am AEDT.
- **Deploy bug found:** `install_pi.sh` does `chmod +x deploy/update_pi.sh`, which git on the Pi saw as a local change, so `git checkout` refused the new tag. The Sunday auto-update would have failed the same way. Fixed on the Pi with `git config core.fileMode false`; the deploy scripts are also staged as executable in git (`git update-index --chmod=+x`). **Owner: commit that** (no new tag needed; systemd runs the script through bash).

### 2026-11-29 (session 5, cont.): owner decisions, wider universe, owner checklist
- Owner picked the recommended options: **no exemption** for fixed mixes from the matched-mix bar; **add ETFs**.
- **12 ETFs added** (`shared/universe.py` roles; all with full history 2006 to 2026-11-27, data checks clean): IWM, IJH, IJS, IWD, IWF, RSP, QQQ, DVY, TIP, LQD, VGK, EWJ. Now 49 tradables. Benchmarks recomputed identical (past trials unaffected). The agent brief lists them automatically and now states the matched-mix stock bar.
- `deploy/update_pi.sh` downloads prices for new symbols before testing a release. The Pi's current script (v3) doesn't, so **live-v4 is switched by hand** (fetch first). The Pi's freshness check needs a price for every tradable, so 12 more symbols means slightly more chance of a data-glitch skip day.
- **Owner checklist doc** (Claude Docs): https://claude.ai/artifact/FbuuimPywigKQtdpGRACpx (healthchecks.io, Telegram, commit for live-v4, Pi hardening, Windows cleanup, after-Tuesday guide). Owner plans to finish it before Tue 1 Dec 8:45 am AEDT.
- 144 tests pass.

### 2026-11-29 (session 5, cont.): gap review against the proposal, and fixes
- **Owner to do:** (1) healthchecks.io + Telegram (`deploy/README.md` §0.3–0.4, 3 lines in the Pi `.env`); without them stage E isn't really "unattended". (2) Pi hardening: commit, then (after a `live-v*` tag or `git pull`) `cd ~/trading && sudo bash deploy/harden_pi.sh`. Its SSH step stops by design until a dedicated key is in `~/.ssh/authorized_keys`, which is **empty**: logins over Tailscale use Tailscale SSH, so LAN SSH still relies on passwords; the steps are in the script header. (3) Admin: disable the old "Trading - Buy/Sell" tasks; ~~delete the old laptop `.env`~~ (keys revoked; owner deleting it 2026-11-30).
- **Monthly task:** now fetches prices first, runs when available after a missed start, runs on battery, 14 h limit (`schedule_research.ps1`, re-registered). Prices refreshed to 2026-11-27.
- **Agent brief** names idea families whose holdout attempts are used up this quarter (momentum until 2027-01-01). Only the budget is revealed, never results (`knowledge.capped_families`).
- **Bank-rate stop** (proposal stop rule): a real-money account below 5%/yr after 182 days live → pause + critical alert (`live/risk/layer.below_bank_rate`; brokers declare `is_paper`, so paper never triggers it).
- **Tax record:** the ledger table `fx_rates` stores AUD/USD for each completed run (Yahoo `AUDUSD=X`, best effort, never blocks trading).
- `requirements.txt` refreshed (torch/sklearn dropped; xgboost, anthropic, requests added). TECH_STACK.md updated for stage B and the go-live lessons.
- 144 tests pass. Pi-side changes (bank-rate stop, FX) need a commit + `live-v4` tag to reach the Pi.

### 2026-11-29 (session 5, cont.): owner rules for the gates
- **Family cap** (`research/gates/thresholds.py`: `FAMILY_MAX_ATTEMPTS_PER_QUARTER = 2`, `FAMILY_EXCESS_CORR = 0.65`): same family = daily returns in excess of SPY on research + validation correlate ≥0.65 with an earlier attempt that quarter. Calibrated on trials 11–19 (`research/agent/state/family_calibration.json`): momentum 13/15/17/18 at 0.69–0.93, timing 11/14/19 at 0.61–0.82, different ideas at most 0.63. Enforced in `pipeline.submit` (status `family_cap_reached` + alert; the refused trial stays logged). `state/attempts.jsonl` backfilled with T13 and T18, so **momentum is capped until 2027Q1**.
- **Matched-mix stock bar** (`STOCK_BAR = "matched_mix"`, `research/strategies/matched_mix.py`): stock holders must beat a passive mix with their average stock share in equal-weight stocks plus their average other holdings. Applies to the screen (session + drill) and gate 1 (check renamed `stock_picker_beats_matched_mix`). The sandbox research job now also returns average weights and excess returns. Re-screen of 11–19: no verdict changed. T16 ties its own mix exactly, because it is a fixed mix (open owner question above).
- Cleaned a leftover sandbox job folder from the killed session; the holdout-lock test now ignores the gitignored `research/agent/jobs/`. 140 tests pass.

### 2026-11-29 (session 5, cont.): autonomous session 20261129-001658
- 5 trials (15–19), $0.80. Residual momentum (T15), EW stocks + gold (T16), momentum tilt across all stocks (T17) and graded-trend defensive equity (T19, turnover 309%) failed the screen.
- **T18 `momentum_buffer_gold_sleeve`** (top-5 12-1 momentum, keep while in the top 8, 85% stocks + 15% gold) passed the screen by 0.1 point over equal-weight in research and went to gate 1 automatically. **Failed:** holdout 33.6%/yr vs SPY 17.3% and equal-weight 21.9%, but worst fall −22.4% vs SPY's −18.8%, and deflated Sharpe 0.9487 < 0.95 (18 trials). It's the same failure as T13: momentum's returns are strong, but it falls deeper than the index in the 2024+ period.
- Holdout attempts used: 2 (T13, T18), both momentum. Nothing has been promoted.

### 2026-11-29 (session 5, cont.): Pi connected, gate 2 recalibrated, first holdout attempt
- **Owner delegated the open decisions** ("pick what fits the core idea"): trial 13 to gate 1; a reviewer sanity check first; autonomous mode (submit on, monthly).
- **Pending-queue leak** (MISTAKES #19): a test fixture's fake gate-1 pass sat in the real queue. It was quarantined, tests now patch `PENDING`/`GATE_LOG`, and `resume_pending` re-verifies each row against the gate log.
- **Gate 2 was a dead end** (MISTAKES #20): both reviewers rejected 60/40 and vol_target_15. The causes were DeepSeek's empty replies (reasoning used up the token budget), no benchmark numbers, and GPT reading the fixed ticker list as outside data. Fixes: a 16k budget plus one retry, benchmark lines, factual framework notes (the reject rules are unchanged), GPT `reasoning_effort=high`, 300 s timeout, and unreadable replies now dirty a drill round. deepseek-v4-pro still stalled on `future_peek_shift` (whose label was also wrong: not a real peek in a cut PriceView), so it was replaced by **deepseek-flash**. Result: 60/40 approved by both; vol_target_15 approved by DeepSeek and rejected by GPT for real NaN-fallback fragility; 3 clean drill rounds.
- **Pi:** a `.env` template was created and the owner filled it. **Bug fixed:** the paper-endpoint guard refused the real paper endpoint (alpaca-py 0.45 stores a str-enum whose `str()` is the member name). It's now an exact URL comparison, with a test. Tags `live-v2` (shorter paper period) and `live-v3` (36ad2a2, the fix) were pushed. Pi on live-v3: 53 tests OK, Alpaca PAPER $5,000 / 0 positions, dry run plans $3,000 SPY.
- **Trial 13 failed gate 1** (worst fall and deflated Sharpe; details above). Version retired.
- Monthly scheduler registered (its quoting broke on the space in the repo path; fixed with a verbatim command line).
- Session `20261128-162939` was stopped for low memory after trial 14 (failed the screen).
- 136 tests pass (75 s; one earlier run stalled for 19 min, cause unknown, likely WSL Docker waking up).

### 2026-11-29 (session 5, cont.): reviewers, checkpoint, shorter paper period
- OpenAI + DeepSeek keys set. Model ids confirmed from each account's `/models` list: **gpt-6.2-sol** ($2/$10 per M tokens) and **deepseek-v4-pro** ($1.32/$3.96). Prices are the highest third-party figures found and are unverified on the official pages. `research/agent/config.py` updated.
- Bug fixed: OpenAI's reasoning models reject `max_tokens`. `ModelSpec.token_param` makes OpenAI send `max_completion_tokens`.
- **Stage B checkpoint met:** 3 clean drill rounds. Both reviewers rejected all 5 plants every round, and none was fooled. 30 calls, $0.12 total.
- **Gate 3 paper period shortened (owner, 2026-11-29):** first go-live 6 → **3 months**, replacement 3 months → **6 weeks** (`live/gate3_thresholds.py`, written reason in the file). The owner thought paper trading costs API money. It doesn't (the Pi never calls an LLM), but they chose the shorter periods anyway. Test timelines moved to match; 132 tests pass.
- The Pi still runs `live-v1`, so the new periods reach it only with a new `live-v*` tag after the owner commits.

### 2026-11-28 (session 5): first real stage B session
- The re-set key first had a stray leading character and 3 spaces (a pasting problem: 401 "Invalid bearer token"). The second re-set was clean.
- Sandbox check OK. Session `20261128-113142`: 3 ideas, $0.33 total (~$0.11/idea: propose $0.07–0.14, lesson ~$0.01), no static-check rejects, no repairs, nothing submitted, no gate log created (holdout untouched).
  - **T11 `stressed_trend_vol_gate`** (SPY de-risked only when below its 200-day average AND volatile): validation 8.6% vs SPY 12.1%. Fails.
  - **T12 `near_52w_high_top6`**: turnover 511–540%/yr, about 11 points behind equal-weight. Fails.
  - **T13 `vol_scaled_momentum_buffer`** (top-5 12-1 stock momentum, keep while in the top 8, scaled to 25% volatility): **cleared the screen**. Research 22.8% vs equal-weight 21.7%, validation 22.3% vs 21.3%. Turnover ~170%/yr. Worst validation fall −33.6% vs SPY's −33.7%. Caveats: an edge of about 1 point over equal-weight on a survivor-biased stock list, and a drawdown margin of 0.1 point. The agent's own lesson calls the drawdown pass "a coin flip".
- The lessons read well: the agent tests itself against stated falsifiers and steers away from more SPY-timing variants.
- 132 tests pass. Not committed.

### 2026-11-28 (session 4): Pi over SSH, first API attempt
- **Pi:** `michan@100.119.249.68` (Tailscale), Debian 13 trixie aarch64, Python 3.13.5, 8 GB, shared with pimon/mediamtx/xrdp. sudo needs a password, so the owner runs the units step.
- The GitHub repo is **public**. The owner chose to keep it that way, and a full-history scan found no secrets. The Pi clones over HTTPS, so no deploy key is needed (README §1.3 is for a private repo).
- Tagged and pushed `live-v1` = 1b4e7f4 (owner OK). Pi: clone, venv, requirements-pi, price fetch, 52 Pi tests OK; `live.engine.daily --broker fake --dry-run` would buy $3,000 SPY on day 1 (turnover cap).
- **First stage B session:** the sandbox check passes, but the session failed at the first API call with a 401 `invalid x-api-key`: the stored key is 21 characters. No spend, no trials logged.

### 2026-11-28 (session 3, cont.): the loop closes
- **Automatic promotion on the Pi** (`live/promotion.py`): weekly, after a completed run, every strategy that passed gates 1+2 (agent registry + `live/eligible.json`) and has a shadow record is judged by gate 3. The best pass becomes a ledger overlay `{strategy, live_since, previous}`, so `golive.py` gives it half size and the drift rollback. Benchmarks are never promoted. A new `approved.json` release wins. `live.kill --clear-promotion` undoes it. Paper account only; real money stays manual.
- **Bug caught by the tests:** after a drift rollback, the same weekly check re-promoted the strategy the same day, undoing the rollback. Now a rolled-back strategy is never auto-promoted again (a new version must earn its own record).
- **Stage B checkpoint drill** (`research/agent/drill.py`): 5 planted strategies through static checks, sandbox, screen, gate 1 (synthetic market) and every reviewer. 3 clean counting rounds in a row are needed; until then gate-1 passes wait in `research/agent/state/pending.jsonl`.
- **First real drill round** (no reviewers yet, so it doesn't count): all 5 plants were stopped, but `memorised_dates` (hard-coded crash years) got past the static checks, sandbox and screen, and only gate 1 caught it. Fixed: the static checks now reject year comparisons and date literals (MISTAKES #18).
- **Scheduler:** `deploy/windows/schedule_research.ps1` registers drill + session + pending queue, monthly or quarterly (owner runs it). Sessions now send an alert at the end.
- 132 tests pass. Not committed.

### 2026-11-28 (session 3, cont.): stage B built
- **Research agent** (`research/agent/`), borrowing RD-Agent's hypothesis -> experiment -> feedback -> knowledge loop:
  - Each idea is proposed (hypothesis + code), statically checked, run in the sandbox (look-ahead test + backtests), screened, given a written lesson, logged as a trial, and submitted if it passes.
  - Repairs of broken code (up to 2) aren't trials.
  - Hard USD caps per session ($5 default) and per month ($30), plus time and idea caps.
- **Sandbox:** Docker in WSL with no network, a read-only filesystem, no capabilities, a non-root user, 2 GB / 2 CPU / 128 processes and a timeout. The code mount holds only the code it needs (no keys, gate log or raw data). Research jobs see no holdout. Tests prove the walls from inside: network, writes, secrets, holdout and runaway code are all blocked; gate 1 mode is tested on synthetic data.
- **Static allowlist** (`checks.py`): only pandas/numpy/math/shared imports; no files, reflection, printing, monkeypatching, ticker strings or import-time code. Promoted code later runs on the Pi next to the broker keys, so this matters.
- **Gate 2** (`reviewers.py`): reviewers from other providers see comment-stripped code and numbers, never the hypothesis. Any reject blocks, and unclear answers count as rejects. 3 planted bad strategies every round; a fooled reviewer pauses promotions and alerts. Rubber-stamp detection.
- **Pipeline:** gate 1 runs in the sandbox on the holdout snapshot, once per exact source, logged to the gate log. Then gate 2. A pass goes to `research/strategies/agent/` + `live/shadow.json` (gate 3 paper period) + an alert. The agent never sees any of it.
- Trial log: `hypothesis` + `lesson` fields; trials 1-10 backfilled in `research/trials/annotations.json`.
- Not done: no real model run (the `anthropic` package install was refused without the owner's OK; no keys); Pi-side automatic promotion.
- 119 tests pass. Not committed.


### 2026-11-27 (session 3, cont.)
- **RD-Agent check** (report only, nothing installed): `research/RD_AGENT_CHECK.md`. It runs on Linux/WSL2, Python 3.10–3.11 (our Qlib venv is 3.12), Docker for most scenarios (Docker 29.3 is already in WSL), and LiteLLM with chat + an embedding model. US data isn't documented: the templates hard-code China CSI 300. Its factor mining also needs a wide stock universe we don't have. Recommendation: a custom stage B loop on our own engine and gates.

### 2026-11-27 (session 3, cont.)
- **Go-live mechanics built** (`live/golive.py`, wired into `live/engine/daily.py`). An approved entry with `live_since` trades at half size for 4 weeks, then full size only if no `reconcile_mismatch` / `order_failed` events. For 3 months after go-live, account vs paper is checked on settled days; a gap over 3 points rolls back to `previous` (a critical alert), or pauses trading if there's no previous one. Owner choices: 3 points, 3 months, pause when there's no fallback. New limits in `live/risk/limits.py`.
- Two of my bugs caught on the way (MISTAKES #16–17): the scale-up never traded (fixed: re-plan when sizing changes), and turnover-cap phase-in gave false drift (fixed: settled days only; honest worst gap 0.74% in 2020).
- `deploy/README.md` explains `live_since` / `previous`. 94 tests pass. Not committed.

### 2026-11-26 (session 3, cont.)
- Q: "Can anything be done with only the laptop?" Yes. Only the 4-week Pi run and real Alpaca keys need the Pi; the 4080 PC only matters for local LLMs or deep models.
- **Gate 3 built** (owner choices): shadow books (`live/shadow.json`, ledger table `shadow_targets`, recorded daily even when trading is stopped, never traded). Judge in `live/gate3.py`, thresholds in `live/gate3_thresholds.py`. Tests in `tests/test_gate3.py`.
- **Live data bug found and fixed:** the Yahoo feed had Memorial Day and Labor Day 2026 as all-empty rows, which sent the low-vol rules to cash live. `live/engine/data.py` `drop_non_trading_rows`. MISTAKES #15.
- On 2026-11-25: SPY is below its 200-day average (716.70 vs 730.77), so trend is in short bonds. That's real, not a bug.
- 85 tests pass. Not committed.

### 2026-11-26 (session 3)
- Re-read the proposal and listed the stage checkpoints (above).
- **Planted strategies** (`tests/planted.py`, `tests/planted_overfit.py`): a peeker using PriceView's private fields, a peeker with its own data copy, and the best-of-200 calendar rule. **Found a gate hole:** the look-ahead test can't see a strategy with its own data copy. It passed 10 of 11 checks with 91%/yr of fake returns; only the turnover cap stopped it. Owner approved the fix: **gate check `data_only_via_priceview`** (`research/gates/data_access.py`, a static scan). All three plants are now rejected for the named reason. MISTAKES #13–14.
- **ETF round 2** (`research/run_etf_round2.py` → `research/trials/etf_round2.md`): trials 6–10 are inverse-vol, trend-filtered 60/40, vol-target SPY, sector momentum with a buffer, and sector low-vol. Two qualified on the round rule; neither beat SPY in validation.
- 75 tests pass. Not committed (the owner commits).

### 2026-11-26 (session 2)
- Pi deploy kit in `deploy/`. Gate 1 built with owner-set thresholds. ETF round 1 (trials 2–5): none beat 60/40 in both periods; the rules mainly cut drawdowns. Universe now has 37 tradables.

### 2026-11-24 / 25 (session 1)
- Stage E Steps 1–7: data, splits with a holdout lock, engine, strategy interface, benchmarks, trial log. Trial 1 (XGBoost) only matched an equal-weight hold of its 19 stocks. Live side built offline with a fake broker.
