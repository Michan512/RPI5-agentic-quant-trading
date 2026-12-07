# Day-trading experiment: plan

Owner decisions (2026-12-05): test day trading on stocks as well as ETFs; the stock list is picked the
way someone in January 2016 would have; minute data comes free from Alpaca, downloaded by the Pi with
its paper keys (no broker keys on the laptop); new folder `research/intraday/`.

**Question:** do well-known day-trading setups beat buy-and-hold SPY after costs, year after year?
Claude's expectation: no, they trail SPY. The point is to find out honestly, with the same rules as
everything else (costs always on, the 2024+ holdout locked, every attempt logged as a trial).

## Rules fixed before any result is seen

- **Universe:** SPY, QQQ, IWM, DIA plus the **100 most-traded US stocks as of January 2016**:
  S&P 500 members on 2016-01-04 (rebuilt from the index's published change history), ranked by average
  daily dollar volume in 2015. Names with no minute data (acquired or delisted later) are listed in the
  report as missing, not quietly dropped. The list is frozen once built and never edited after results.
- **Periods:** the project's existing split dates, unchanged (`research/data/splits.py`):
  research 2016-2019 (minute data starts in 2016), validation 2020-2023, holdout 2024+ (locked).
- **Trading:** long only (cash account, no shorting). Decide on a bar's close, fill at the next bar's
  open. Flat every day by 15:55 New York time; nothing held overnight. Each stock at most one round trip
  a day; at most 25% of the account in one stock, 100% in total; each dollar used once a day (works in a
  cash account with T+1 settlement and doesn't depend on the pattern-day-trader rule).
- **Costs:** 1 bp fee + 5 bp slippage per side (the daily engine's owner-set values), and every result
  also shown at double cost. **Confirmed by the owner 2026-12-06.** These costs decide pass/fail. The
  report also shows SPY/QQQ-only trades at 1 bp + 1 bp per side as an information line; it never
  counts toward the screen.
- **The four setups** (parameters fixed now; any change is a new trial):
  1. **Opening-range breakout:** range = 09:30-10:00 high/low. Buy when a bar closes above the range
     high between 10:00 and 15:00. Stop: a bar closes below the range low. Else exit at 15:55.
  2. **Gap-down fade:** the open is at least 2% below the previous close. Buy after the first 5 minutes.
     Exit when the price gets back to the previous close (gap filled), on a further 2% fall, or at 15:55.
  3. **VWAP reversion:** after 10:00, buy when the price is at least 1% below the day's VWAP (average
     price weighted by volume). Exit back at VWAP, on a 1.5% stop, or at 15:55.
  4. **Intraday momentum** (Gao, Han, Li & Zhou 2018, "Market intraday momentum"): if the return from the
     previous close to 10:00 is positive, buy at 15:30 and sell at the close.
- **Judged by (screen, before any holdout attempt):** in BOTH research and validation, after costs:
  - beats buy-and-hold SPY and 5%/yr (the proposal's goal);
  - makes money in at least 3 of the 4 years, and is judged year by year (2022 included);
  - beats the **exposure-matched intraday hold** (owner decision 2026-12-07, before any result): every
    trading day, the stocks the setup traded, held from the 09:30 open to the 15:55 flat, weighted by how
    often it traded each, at the setup's average invested share and the same costs. A setup only wins if
    its timing adds something beyond being in those stocks during the day. (This replaces the matched
    plain trade: buying the same stocks at the open on the days the setup traded. For setups that pick
    days by what happens later in the day, that benchmark knows the day's outcome; on random prices it
    made +134%/yr for the breakout setup and -95%/yr for VWAP reversion.)
  - still above 5%/yr at double cost.
  Passing the screen allows one gate-1 attempt on the holdout, only with the owner's OK.

## Phases (stop after each for the owner's go-ahead)

0. **Owner checks:** confirm the cost setting and the screen above; check Alpaca's current
   day-trading rules for accounts under $25,000 (FINRA has been revising the pattern-day-trader rule)
   and whether the account is cash or margin. *Costs and screen confirmed 2026-12-06; the downloader
   ships to the Pi as `live-v7`. The Alpaca account-type check is still with the owner (the
   one-dollar-once-a-day rule keeps the backtest valid either way).*
1. **Universe + data.** Laptop: build the frozen 2016 list (`research/intraday/universe.py`, public index
   history + Yahoo daily volume) -> `research/intraday/universe_2016.json`. Pi: a one-off downloader in
   `deploy/` (uses the Pi's own paper keys; data API only, never orders) fetches 1-minute bars
   2016-2025 for the list, split-adjusted, one compressed file per symbol per year. The owner copies the
   files to the laptop (`research/data/raw/minute/`, gitignored), then deletes them on the Pi. About
   80 million rows, a few GB; a few hours of downloading at Alpaca's free rate limit.
   Laptop loader with the same holdout lock as the daily data.
2. **Intraday engine** (`research/intraday/engine.py`): the rules above, costs, a look-ahead test
   (results must not change when future bars are removed), tests on synthetic data.
3. **Run the four setups** on research then validation; log each as a trial; write
   `research/trials/intraday_round1.md` with the year-by-year tables, the matched plain-trade
   comparison and the double-cost results. No tuning afterwards.
4. **Gate 1** for any screen-passer, only if the owner asks.
5. **Paper on the Pi** (only if something passes): `live/intraday/`, a second Alpaca paper account,
   at least 3 months beside the main account, never touching it.
6. **Owner decides** from the paper record.

## Known limits

- Free data has no minute bars for companies that later disappeared; those names are reported as missing.
- Minute data starts in 2016, so the research period is 4 years (the daily work has 13).
- Fills at the next bar's open ignore queueing and partial fills; the double-cost run is the margin of safety.
- Minute bars are adjusted for splits but not for spin-offs, share-class distributions or dividends, so those
  days look like overnight gaps (largest in the data: RTX 2020-04-03, ~-70%, Carrier/Otis spin-off;
  UA 2016-04-08, ~-47%, class C shares). Only the gap-down fade reacts to them; the report counts its trades
  on known event days separately. No special handling (decided 2026-12-07, before any result).
- Reused tickers: a symbol's data stops at its first empty year (EMC after 2016, DOW after Aug 2017); both the
  downloader and the loader enforce this. EMC's 2023-2025 files (a different company) are in
  `research/data/raw/minute_quarantine/`.
- Universe correction before any result (2026-12-07): DOW replaces HON; see `corrections` in
  `research/intraday/universe_2016_alpaca.json`. 15 candidates have no Alpaca data and are reported as missing.
