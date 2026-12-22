# Plan: monthly stock selection on a survivorship-free US universe (2016-2023)

Fixed before any return is computed. Written 2026-12-22 after trial 45. Panel: two independent Claude Opus 5.6 (high)
reviewers (Gemini out of quota; owner: "use opus as the second reviewer, keep going"). Round 1: both CHANGES (11 + 9 points,
all accepted). Round 2: both CHANGES with small text fixes (4 + 5), all accepted below; both said no third round needed. Context: `research/trials/daily_review.md`.

**What a pass means (fixed now):** "worth forward paper testing / buying longer data", not evidence of an edge and not ready for
gate 1. Gate 1 can't run these trials (it uses the main 49-symbol panel). With ~25 stocks, tracking error ~8-10%/yr, the
standard error of excess return is ~5-7 points/yr over these windows: a real 3%/yr edge would often fail and a pass could be
luck. No variants are tested on 2016-2023 after these two trials.

## Data (all ends 2023-12-31; nothing after is requested or read)
Base: `research/data/raw/in_play/daily/*.csv.gz` (RAW + split-adjusted daily bars of every US symbol that traded 2016-2023 with
enough volume, delisted included; built for the intraday rounds, `deploy/fetch_in_play.py`, `IN_PLAY_PLAN.md`).

Stage 1, before any return (no return is computed; dollar volume = raw close x volume only):
1. **Candidates:** each month-end t, symbols with raw close ≥ $5 ranked by 63-day median dollar volume. Classification goes down
   this ranking until every month-end has at least 550 eligible names (500 + 50 spare); code asserts it. Every symbol-segment
   classified goes into `research/stocks/securities.csv`.
2. **Classification** of each symbol-segment (common stock, ADR, fund/ETF/ETN/closed-end fund, other), by hand with listing
   flags and names only as hints (today's flags are wrong for reused tickers: FB, PCLN, EMC, SPLS are now ETFs; VXX is flagged
   non-ETF; XIV, TVIX, UGAZ, DGAZ, UWTI, DWTI aren't listed). Only common stocks and ADRs are eligible.
3. **Renames:** a map joining one company's segments (FB→META, PCLN→BKNG, UTX→RTX, ANTM→ELV, ...) into one history; reused
   tickers split into separate companies (30-day gap rule plus a hand check of shorter gaps). **Joining chains daily returns,
   never price levels:** returns are computed within each symbol's own series; the join-day return is set from raw prices plus
   any split, spin-off or dividend that day (UTX→RTX coincided with the Carrier/Otis spin-offs; DWDP→DD with a reverse split).
   Every join is listed in `renames.csv` with its join-day return for a hand check.
4. **Endings:** each company whose history ends before 2023-12-29 gets an outcome: acquired/merged (exit at last close),
   failed/halted (exit at the first later traded price if any, else 0), renamed (joined, no exit), unknown (−30% base,
   −100% in the stress).
5. Disclosed gaps: dotted tickers (BRK.B) and NVR are missing (fetch filters).
Committed (`securities.csv`, `renames.csv`, `endings.csv`) before stage 2.

Stage 2, Pi: daily bars with `adjustment=ALL` (dividends and splits) for the eligible companies' symbols, end ≤ 2023-12-31,
Alpaca data client only (no trading calls, as `deploy/fetch_in_play.py`), the
2024-01-01 request cap kept, own folder. Checks: dividend coverage on delisted names; days where ALL and SPLIT returns differ by more
than 10% (spin-offs and errors) listed and handled (spin-off day: use the ALL return). Total return everywhere; price-only vs
SPY total return is report-only when ALL bars exist. If ALL bars can't be had, the fallback is price-only vs SPY total return,
and then it is the judged case (stated).

## Universe, features, labels
- Universe at month-end t: eligible companies (stage 1) with at least 252 trading days of history, raw close ≥ $5, top 500 by
  63-day median dollar volume. Names with less history are left out of both trials and the equal-weight benchmark.
- Features from total-return closes up to t: 12-1, 6-1, 3-1 month returns; 63-day volatility; 252-day beta to SPY; close /
  252-day high; dollar-volume rank. (One-month reversal and 21-day max return are left out: they drive turnover.) Ranked
  cross-sectionally within the month.
- Label for month m: total return from the close of month-end m to the close of month-end m+1. At month-end t, training uses
  only labels that ended by the close of t. Names that stop mid-month keep their stage-1 exit outcome in the label.
- Portfolio fills: next open after t, 6 bp per side (1 fee + 5 slippage); doubled-cost stress. Daily mark-to-market (worst fall
  on daily equity).

## Trials (two, logged whatever happens, `extra.kind = "stocks_xs"`)
- **Trial A (ML):** XGBoost regression on the label rank, walk-forward, expanding window, retrained each month-end, first
  prediction at 2018-01 month-end (needs 252 days of features from 2017-01 plus 12 months of labels). Hyperparameters fixed here:
  max_depth 3, n_estimators 200, learning_rate 0.05, subsample 0.8, colsample_bytree 0.8, min_child_weight 50, seed 0.
- **Trial B (no ML):** score = mean of the ranks of 12-1 momentum, close / 252-day high and low 63-day volatility. First holding
  month 2017-02. **Design check first** on Ken French data, trimmed to 2005-12 at parse time, logged as `kind: design`:
  value-weighted monthly returns of (i) "BIG HiPRIOR" from "6 Portfolios Formed on Size and Momentum (2 x 3)" and (ii) the
  lowest quintile "Lo 20" from "Portfolios Formed on Variance" (value-weighted), each against the market (Mkt-RF + RF), by CAGR,
  over 1963-07..2005-12 and both halves (1963-07..1984-12, 1985-01..2005-12). If (i) and (ii) don't both beat the market in the
  whole period and both halves, trial B is dropped: only the design row is logged and no other rule replaces it.
- Portfolio: top 25 equal weight (4% each), monthly. Hold band fixed by a **turnover-only check before any returns**, on trial
  B's scores only (computed from prices, no returns; done even if B is dropped): the narrowest band among top 50 / 75 / 100 / 150
  whose name changes give ≤ 200% one-way per year; if none, 150. The same band is used for both trials; trial A then simply
  faces the 300% limit.

## Benchmarks and pass rule (fixed now)
- SPY total return; equal-weight universe (same eligible 500, same start, monthly, same costs and exit treatment), which replaces
  `matched_mix.py` here.
- Pass, on each trial's own window (A: 2018-02..2019-12 research and 2020-2023 validation; B: 2017-02..2019-12 and 2020-2023):
  CAGR above SPY's and the equal-weight universe's and above 5%; worst fall (daily) no deeper than SPY's; turnover ≤ 300%/yr;
  CAGR at double cost above SPY; and it must also hold with unknown endings at −100%.
- Reported: excess return with a block-bootstrap 90% interval, monthly rank correlation (IC) of the score with the label,
  calendar years, sector-free notes, and the caveats (short windows; the planner knows market history after 2016).

## Counting
`extra.kind = "stocks_xs"`: counts in gate 1's n_trials; `run_overfit` skips it; whether its Sharpes enter gate 1's luck spread
is for the owner (default: they count, as daily strategies).
