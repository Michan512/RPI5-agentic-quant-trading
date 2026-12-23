# Agentic Quant Trading System

The source of truth is `Pi 5 LLM Trading System — Proposal.pdf`. The current task and its step list are in `claude_code_prompt.md`.

**At the start of every session, read `PROGRESS.md`** (where we are, next step, history). At the end of every session, update it.

## Current stage

Stage E: research side complete (Steps 1–7). Live side built and tested offline on the laptop with a fake broker, plus the Pi deploy kit in `deploy/` (2026-11-26): reconcile, Telegram alerts, healthchecks.io heartbeat, weekly report, systemd timers, a one-way update via `live-v*` tags. Still needs the Pi itself: follow `deploy/README.md`, then 4 weeks of unattended paper trading.

Stage D started (2026-11-26): promotion gate 1 is built (`research/gates/`) and tested on synthetic data only. **The real holdout has not been opened yet**, and no strategy has taken gate 1. Mistakes log: `research/MISTAKES.md`.

ETF round 1 (2026-11-26): universe extended with 9 asset-class + 9 sector ETFs (sector ETFs capped at 25%); a 60/40 benchmark added; trials 2–5 (asset trend, dual momentum, sector momentum, combo) logged. **None met the pre-set rule** (beat 60/40 and 5%/yr with a fall no deeper than SPY's, in both periods). They cut worst falls a lot (−14% to −23% vs SPY's −55%) but earned less than 60/40. Report: `research/trials/etf_round1.md`. Don't tune these rules to pass; that's overfitting.

Universe widened 2026-11-29 (owner): 12 more broad ETFs by role (small_cap IWM, mid_cap IJH, small_value IJS, large_value IWD, large_growth IWF, equal_weight_large RSP, nasdaq_100 QQQ, dividend DVY, tips TIP, corp_bond LQD, europe VGK, japan EWJ), all trading since before 2006. Now 49 tradables. Existing strategies don't use them, so past trials are unchanged (benchmarks verified identical). The Pi's update script now downloads prices for new symbols before testing a release.

ETF round 2 (2026-11-26, trials 6–10): inverse-vol, trend-filtered 60/40, vol-target SPY, sector momentum with a buffer, sector low-vol. Same rule plus turnover ≤300%. **vol_target_15 and sector_low_vol qualified**, but neither beat SPY in validation (8.8%/8.7% vs 12.1%). Report: `research/trials/etf_round2.md`. Total trials: 10, so Stage D's exit checkpoint is met.

Stage B started (2026-11-28, owner decisions: build it fully; custom loop borrowing RD-Agent's design). The LLM researcher writes strategies; it never trades. Code passes static checks, runs only in a Docker sandbox (no network, read-only, no keys, resource caps), is logged as a trial, and if it clears the fixed screen it goes to gate 1 (in the sandbox, on the holdout, once per version) and then gate 2 (reviewers from other providers, with planted bad strategies every round). Passing strategies are filed in `research/strategies/agent/` and added to `live/shadow.json` for the gate 3 paper period. **Running (2026-11-29):** researcher claude-opus-5-6; reviewers gpt-6.2-sol + deepseek-flash (keys are user-level env vars; load them inline in each command). The drill checkpoint is met. Autonomous mode is on: sessions submit screen-passers to gate 1 automatically, and the monthly task "Quant research session" runs drill + session + pending queue. Desk meeting (2026-11-29): before testing, the reviewers critique each idea as colleagues and Claude revises once (`session._desk_meeting`). **The research task is paused since 2026-12-23 (owner; Windows task disabled).** It ran fortnightly (Saturday 09:00, 10 ideas, $6 cap from 2026-12-02; about $4 a session plus the scan). **Market scan (owner 2026-12-02):** once per CLI session, before the ideas, the researcher uses Anthropic web search/fetch (`config.MARKET_SCAN`, limits in `config.SCAN_WEB`; search fees counted in the spend caps) to read news, bank outlooks, fund letters and 13F summaries. Its notes go into each idea's prompt as untrusted hypothesis input; they are saved to `research/agent/state/market_notes/` and each trial records which notes it saw. Reviewers never see them. A failed or over-budget scan never stops a session. `--no-scan` skips it; `--scan-only` runs just the scan to check note quality. Holdout attempts so far: 3 (trials 13, 18, 22), all failed. **Owner 2026-11-30:** new agent ideas are ETF-only (`ALLOW_SINGLE_STOCKS = False` in `research/agent/config.py`; the brief leaves out STOCKS, and the session sends back code that names or holds stocks, unlogged). The PBO luck check (`research/run_overfit.py`) is a report only: each session summary gets the ETF-only line. It is not a gate. **Owner 2026-12-02:** sessions research SPY timing (`RESEARCH_FOCUS = "spy_timing"` in `research/agent/config.py`; brief text in `knowledge.FOCUS_TEXT`). The rule holds SPY, steps out (into other ETFs or cash) and buys back, deciding weekly or monthly, never daily. Agents improve the rule at meetings; the code makes each keep-or-sell call. `None` turns the focus off. **Price dossier + entry-price helper (owner 2026-12-04):** each session builds `research/agent/dossier.py` (visible data only, up to 2023: snapshot, calendar years, deepest falls, and a fixed 6-rule exit study on the research period only) for the ETFs the live rules hold, and puts it in every idea prompt (`config.PRICE_DOSSIER`, `--no-dossier`; a failed build never stops a session; cached in `research/agent/state/dossier/`). `shared/positions.py` `track_position()` lets a rule know its own simulated entry price (take-profit, stop-loss, trailing stop). It replays only the last `lookback` ≤500 trading days, starting flat, because the Pi keeps 3 years of prices; a test proves live and backtest agree. LLMs still never pick price levels: they write the rule, and the code decides. **Signal data + deep history (owner 2026-12-04):** `shared.universe.REFERENCE_ROLES` / `ref(name)` give rules data-only series (vix, vix_3m, yield_10y, yield_3m, bond_vol, high_yield_bond; Yahoo only, never tradable, same holdout lock; agent code must use `ref()`, not symbol strings). `research/data/deep_history.py` runs every agent rule in the sandbox on 1962-2005 (S&P 500 with Shiller dividends spliced to ^SP500TR from 1988, T-bill cash; nothing after 2006-01-31 is read). It is **report only**: kept in trial `extra.deep_history`, the lesson and the past-trials list, never in `results`, the screen or the gates (`config.DEEP_HISTORY`, `--no-deep`). The dividend cross-check gap is −0.06%/yr (limit 0.3%).

**Leverage trial (owner 2026-12-22):** SSO (2x S&P 500) is in the universe for research only, via `leveraged_etf("broad_index_2x")` (not in `ETF_ROLES`), capped at `MAX_WEIGHT_LEVERAGED_ETF = 0.50` (1.5x at most); agent strategies may never hold it. Trial 42 (`spy_vol_managed_lev`, vol-managed SPY up to 1.5x, panel-reviewed) **failed**: it missed the 2020 rebound, and leverage added ~0.3%/yr over its 1x version. Review of trials 1-31 and lessons: `research/trials/daily_review.md`. Not for paper or live. **Change of direction (2026-12-22):** sector momentum designed on Ken French data 1927-2005 (`research/data/french.py`, `research/sector_design.py`; design rows 43-44 carry `extra.kind == "design"`, count in gate 1's n_trials, skipped by PBO) beat the market there but **failed** on 2007-2023 (trial 45).

**Stock selection (2026-12-22):** `research/stocks/` (PLAN.md fixed before data; survivorship-free top-500 US universe from the in_play daily bars, hand-labelled securities/joins/endings, dividend-adjusted Alpaca bars from the Pi via `deploy/fetch_total_return.py` in `research/data/raw/stocks_tr/`; `python -m research.run_stocks checks|band|trials`). Design row 46 kept trial B; **trials 47 (B, momentum+high+low vol) and 48 (A, XGBoost) failed** (`research/stocks/results.md`); `extra.kind == "stocks_xs"`, skipped by PBO, counted in gate 1. No variants on 2016-2023.

**Day trading on the Pi (owner 2026-12-23):** `noise_area_qqq_v1`: QQQ, long or cash, half-hour checks 10:00-15:30 New York, flat by 15:55, -2% daily loss stop. Plan `research/intraday/NOISE_AREA_PLAN.md` (frozen); pure rule `shared/noise_area.py` (used by both the backtest and the Pi: any change is a new trial); **trial 55 passed its frozen conditions** (`python -m research.run_noise_area`, `research/trials/noise_area.md`), which permits paper only. Engine `live/intraday/` (own second Alpaca paper account, `ALPACA_INTRADAY_*` keys, ledger `live/state/intraday.db`), called by `trading-intraday.timer`; the daily engine is untouched. Commands: `python -m live.intraday.run --check|--status|--resume|--broker alpaca [--dry-run]`, `python -m live.intraday.report`. `live.kill` stops both engines and closes the day-trading position.

**Design rounds 2-3 (2026-12-23):** D3 leverage only in recoveries failed at design (`research/design_round2/`, row 53). Data meeting (Gemini Neon + Carbon, `research/design_round3/MEETING.md`): fundamentals + cap-weighted large caps, annual, >12-month holds; drop leverage; data is the constraint. D4 "Clean SPY" proxy on Ken French large-cap OP / INV / NI portfolios 1963-2005 **passed** its design kill tests (row 54; `research/design_round3/clean_spy_design.md`). The stock-level test waits for pre-2016 stock data (owner decisions in PROGRESS.md); no 2007-2023 run yet.

**Profit payout (owner 2026-12-05):** `live/payout.py`. Once a year, on the last trading day of the year after the close, if the account is above the floor (money deposited: non-payout cash flows), the excess is recorded as a "payout" cash flow and held as cash; the engine sells just enough at the next open. Never sells below the floor; no LLM involved. Paper accounts can't withdraw, so the payout stays in the broker's cash and the engine works on effective equity/cash (broker − held). The drawdown pause and daily-loss halt use flow-adjusted history, so a payout isn't a loss. A payout sale doesn't count toward the 30% turnover cap (the cap starts from the scaled-down holdings, `live/risk/layer.py`). Owner records real deposits/withdrawals with `python -m live.payout`. Study: `research/trials/payout_study.md` (yearly paid the most of monthly/quarterly/half-yearly: 2007-2023 $13.5k total vs $12.8k monthly; plain hold $23.2k). **Dividends (owner 2026-12-05):** the yearly payout is the larger of the profit above the floor and the dividends received that calendar year (net of US tax, read from the broker: `Broker.dividends()`, Alpaca account activities), the dividend part capped at effective cash so it never sells. Study: same 2007-2023 total either way ($7,969, since buy_hold never reinvests dividend cash) but 0 of 17 years at $0 instead of 6. Alpaca paper may not credit dividends; `python -m live.check_broker` prints what it reports. SPY dividend history for research: `python -m research.data.dividends` (cut at LAST_VISIBLE_DATE).

**Day trading (owner 2026-12-05..07):** `research/intraday/` (PLAN.md fixed before results; engine, 4 setups, universe_2016_alpaca.json) on 1-minute Alpaca bars 2016-2023 (`research/data/raw/minute/`, downloaded by the Pi). Round 1 (trials 32-35): **none passed**; before costs ~zero edge, after costs −10% to −29%/yr (`research/trials/intraday_round1.md`). Round 2 (trial 36, MODEL_PLAN.md): one walk-forward XGBoost model, **failed**: −9.6%/−15.1%/yr after costs, rank correlation ~0.02 (`research/trials/intraday_model.md`). Don't tune either round to pass. Round 3 (IN_PLAY_PLAN.md, owner-approved 2026-12-08): a model on each day's highest relative-volume stocks across the US market, delisted included, measured entry spreads, two versions = two trials; `deploy/fetch_in_play.py` (Pi) and `python -m research.run_in_play_model picks|score [--log]`. Owner: no stop rule; after a failure, write a post-mortem and base the next model on it. **Round 3 scored 2026-12-13: both versions failed** (−9.3%/+0.1% and −9.6%/+6.3%/yr after costs; post-mortem `research/intraday/IN_PLAY_POSTMORTEM.md`, `python -m research.run_in_play_postmortem`); logging as trials 37-38 waits for the owner's OK. **2026-12-22:** round 3 logged (37-38); SPY step-out overlay failed (39); round 4 cost-aware model failed (40); owner: day trading includes shorting; round 5 long+short failed (41; shorts aimed well but the stop and squeezes took it back, Rule 201 blocks half the best losers). Intraday research paused by reviewed decision: no round 6 on 2016-2023 (validation already seen); options in PROGRESS.md. Intraday trials carry `extra.kind == "intraday"`; PBO skips them. They count in gate 1's n_trials but not in its Sharpe spread (owner 2026-12-07; they'd raise the luck bar 0.49 -> 3.70).

## Layout

```
research/        # PC only: never holds broker keys
  data/          # fetcher (yfinance), loader (holdout lock), splits.py, checks, qlib_export; raw CSVs in data/raw/ (gitignored)
                 # deep_history.py: 1962-2005 report-only panel (data/raw/deep/), cross-check, run_deep (sandbox)
  engine/        # settings.py (fees, slippage), backtest.py, metrics.py, lookahead.py
  strategies/    # one file per strategy; BENCHMARKS in __init__.py; xgb_candidate.py (Stage D candidate)
  trials/        # trials.jsonl (trial log), benchmarks.md, model_registry.py (versioned models)
  gates/         # gate1.py (fixed checks; data_access.py = static 'prices only via PriceView' scan; the ONLY code allowed to load holdout data), thresholds.py (owner-set), dsr.py (deflated Sharpe); gate_log.jsonl records every attempt
  agent/         # drill.py = stage B checkpoint (planted strategies through every layer; 3 clean rounds before promotion)
                 # Stage B: session.py (loop), checks.py (static allowlist), sandbox.py + sandbox_runner.py + sandbox/Dockerfile,
                 # knowledge.py (brief + trial history), rules.py (pre-gate screen), llm.py (clients + USD caps), config.py,
                 # reviewers.py (gate 2), planted.py, pipeline.py (gate 1 -> gate 2 -> paper); state/ + jobs/ + sandbox_data/ gitignored
                 # dossier.py (visible-data price dossier of live holdings for the idea prompts)
  strategies/agent/  # agent strategies that passed gates 1+2 (registry.json); shadow-traded for gate 3
  run_benchmarks.py, run_xgb_candidate.py
live/            # Raspberry Pi only: never runs LLMs
  engine/        # daily.py (the daily run), calendar.py (NYSE days), data.py (providers + freshness check)
  intraday/      # day-trading engine: engine.py (one tick), market.py (Alpaca data), broker.py, ledger.py, run.py (CLI), report.py, fake.py (tests)
  risk/          # limits.py (turnover cap, loss halts, hard stop), layer.py (guards + order planning)
  broker/        # base.py (interface), fake.py (simulator), alpaca_adapter.py (paper only, Pi only)
  ledger/        # db.py: SQLite runs/targets/orders/equity/cash_flows/events
  approved.json  # approved strategies + allocations; kill.py = manual controls; state/ (gitignored)
  shadow.json    # paper-comparison books: computed + recorded daily (ledger table shadow_targets), never traded
  gate3.py       # gate 3 paper-period judge; gate3_thresholds.py (owner-set 2026-11-26)
  golive.py      # half-size start (4 weeks) + drift rollback/pause (3 months) for entries with live_since
  promotion.py   # weekly automatic promotion: a gate-1+2 strategy whose paper record passes gate 3 replaces the live one
                 # (ledger overlay on approved.json; a new approved.json release always wins); eligible.json = owner-listed extras
  payout.py      # yearly profit payout above the deposited floor (held cash, effective equity); CLI for deposits/withdrawals
  reconcile.py, notify.py, report.py, check_broker.py   # ledger-vs-broker, alerts (email/Telegram)+heartbeat, weekly report, Pi connection test
deploy/          # Pi checklist (README.md), requirements-pi.txt, install_pi.sh, update_pi.sh, systemd/ timers
shared/          # strategy.py (interface, PriceView, validate_weights), universe.py, limits.py, positions.py (track_position)
legacy/          # retired XGBoost day-trader (see legacy/README.md)
tests/           # unittest (pytest isn't installed)
```

## Commands (run from the repo root, Windows Python 3.13)

```
python -m research.data.fetcher          # update prices (incremental; re-downloads a symbol if its adjustment changed)
python -m research.data.checks           # data quality report (visible data only)
python -m research.run_benchmarks        # Step 6 report -> research/trials/benchmarks.md
python -m research.run_xgb_candidate     # Step 7: evaluate, append a trial, save a candidate model version
python -m research.run_etf_round1        # ETF round 1: T1–T4 vs SPY and 60/40, logs trials (skips duplicates)
python -m research.run_etf_round2        # ETF round 2: trials 6–10, same rule + turnover limit
python -m research.run_robustness         # range of 1-year outcomes (rolling windows, block bootstrap, calendar years) -> research/trials/robustness.md; not trials
python -m research.run_overfit            # PBO (CSCV) over every logged trial; agent trials rebuilt in the sandbox, cached in research/trials/runs/ -> research/trials/overfit.md; report only, not a gate
python -m research.gates.gate1 <name>    # explains; add --confirm to spend that version's ONE holdout attempt (ask the owner first)
python -m live.engine.daily --broker fake --dry-run   # laptop: plan today's orders, change nothing
python -m live.engine.daily --broker fake             # laptop: simulated account in live/state/
python -m live.kill [--clear|--resume|--status] [--fake]
python -m live.report --fake                          # weekly report from the simulated account
python -m live.status [--fake] [--pretty]             # read-only status snapshot (JSON) for the Pi dashboard
python -m live.gate3 <strategy> [--replacing <live>] [--fake]   # gate 3 verdict from the recorded paper record
python -m research.agent.sandbox build              # once: build the sandbox image in WSL Docker (needs network)
python -m research.agent.sandbox check              # run a known strategy through the sandbox
python -m research.agent.session --ideas 5 --budget-usd 3 [--no-submit] [--no-scan] [--no-dossier] [--no-deep]   # Stage B session (needs ANTHROPIC_API_KEY + pip install anthropic)
python -c "from research.agent import dossier; print(dossier.build())"   # preview the price dossier (visible data only)
python -m research.agent.session --scan-only --budget-usd 2   # just the web market scan; prints the notes, logs no trials
python -m research.agent.drill                     # one checkpoint round; counts only with >= 2 reviewers configured
python -m research.agent.pipeline --resume-pending # continue gate-1 passes once the drill checkpoint is met
powershell -ExecutionPolicy Bypass -File deploy\windows\schedule_research.ps1   # owner: schedule sessions (default quarterly)
python -m live.kill --clear-promotion [--fake]    # undo an automatic promotion
python -m live.notify --test                      # Pi: send a test alert (email via SMTP_* in .env; Telegram optional)
python -m live.payout [--fake] --status          # payout floor, held cash, total paid; also --deposited X, --withdrawn X, --off, --on
python -m research.run_payout_study              # payout rule on SPY history -> research/trials/payout_study.md (not trials)
python -m research.run_intraday_round1           # day-trading round 1 (4 setups, minute bars) -> research/trials/intraday_round1.md; skips logged trials
python -m research.run_intraday_model [--cached] [--log]   # day-trading round 2 (walk-forward XGBoost) -> research/trials/intraday_model.md; resumes if stopped; --cached skips training; trial 36 is logged
python -m unittest discover -s tests -t .
```

## Rules

- Paper trading only. Never call a live-trading endpoint.
- Never read, print, log or commit `.env` or any API key.
- Don't delete files; move retired code to `legacy/` with a one-line note in `legacy/README.md`.
- Ask before adding a dependency, restructuring folders, or changing a risk limit (`shared/limits.py`) or engine setting (`research/engine/settings.py`).
- Strategy = `shared.strategy.Strategy`: a PriceView cut at the close of T → target weights (long-only, sum ≤ 1, max 0.25 per stock, broad ETFs up to 1.0). Fills at the next open, costs always applied.
- Never edit `research/data/splits.py` dates to fit a result. Only `research/gates/` may pass `include_holdout=True`.
- Never run gate 1 with --confirm unless the owner asks: each strategy version gets one holdout attempt.
- Owner rules (2026-11-29): at most 2 holdout attempts per idea family per calendar quarter (family = excess-over-SPY return correlation ≥0.65 on research+validation; `research/agent/state/attempts.jsonl`), and stock holders must beat their matched passive mix (`research/strategies/matched_mix.py`). Both settings are in `research/gates/thresholds.py`; don't loosen them without the owner.
- Every candidate evaluation goes in the trial log (`research.trials.log.log_trial`); benchmarks don't.
- New model versions are candidates only; `load_approved()` requires a manual `approve()`.
- Every result must carry the survivorship-bias note (`shared.universe.SURVIVORSHIP_NOTE`).
- Stop after each step and wait for the user's go-ahead.
- Stage B: agent code never runs outside the sandbox on the PC; only strategies that passed gates 1 and 2 are imported (from research/strategies/agent/). Never weaken research/agent/checks.py, sandbox limits, the screen or reviewer rules to let an idea through. Clear research/agent/state/PROMOTIONS_PAUSED only when the owner says so. Turn `ALLOW_SINGLE_STOCKS` back on, or make PBO a gate check, only with the owner's OK.
- The LLM never places or chooses trades (the proposal's core rule), even though the owner wants an active "quant": it writes the rules, and the Pi runs them.

## Research environment

Qlib 0.9.7 runs in WSL2 Ubuntu 24.04: venv `~/qlib-check/.venv`, source `~/qlib-check/src`. Running `qrun` needs `MLFLOW_ALLOW_FILE_STORE=true`. The project's own engine is pure pandas (so the same strategy code runs on the Pi); `research/data/qlib_export.py` feeds Qlib the same non-holdout data.

## Open items

- **Stage D exit checkpoint:** planted part done (2026-11-26). `tests/planted.py` holds two future-peekers and `tests/planted_overfit.py` an overfitted calendar rule; all three are rejected for the named reason. Closing the blind spot that showed up (MISTAKES #13) added gate check 11, `data_only_via_priceview` (`research/gates/data_access.py`; owner-approved). Trials: 10/10 done.
- Gate 3 built (2026-11-26): shadow books for the benchmarks + vol_target_15 + sector_low_vol start recording on the Pi's first run. Owner thresholds: beat SPY and 5%/yr annualised; fail if the cumulative return differs from a fresh backtest by more than 2 points or the recorded weights match on fewer than 99% of rebalance days; 3 months for a first go-live, 6 weeks for a replacement (owner shortened from 6/3 on 2026-11-29). Go-live built (2026-11-27): an approved entry with `live_since` trades at half size for 4 weeks, then scales up if no reconcile mismatch or failed order. For 3 months, drift over 3 points between account and paper (settled days only) rolls back to `previous`, or pauses if there is none. Limits are in `live/risk/limits.py`, owner-confirmed.
- RD-Agent check done (2026-11-27): `research/RD_AGENT_CHECK.md`. Recommendation: a custom stage B loop on our own engine; owner to decide.
- `requirements.txt` is out of date (lists torch, missing xgboost).
- Confirmed by the owner (2026-11-26): drawdown pause at 15%; the 30% turnover cap has no cash exemption, so investing from all cash takes 2 days and trend's 100% switches take about 4.
- Never use real broker keys on the laptop (owner decision): the fake broker only, with Alpaca tested on the Pi.
- Trial #1 (xgb_candidate, 2026-11-25): beats SPY but not an equal-weight hold of the same 19 stocks (research 26.0% vs 24.8%, validation 20.1% vs 21.3%; lower Sharpe; ~2,700% turnover/yr, ~3.2%/yr cost drag). Its edge over SPY is the hindsight universe, not skill. Consider adding equal-weight-universe as a benchmark (needs owner OK).
- Trend benchmark flips 100% between SPY and SHY, which will clash with the proposal's 30%-per-rebalance turnover cap in the live risk layer.
