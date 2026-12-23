# Day trading on the Pi: QQQ noise area (plan)

**Status: fixed 2026-12-23, before any code or result.** Owner (2026-12-23): not just holding SPY; "you and gemini can decide
strcture and implement, that includes redesign what we have now ... RPI5 being called multiple times during a day to do some sort
of day trading". Reviewed by Gemini 4 Neon: CHANGES (6), all accepted and included. Paper money only.

## Why this rule
Our stock rounds (trials 32-41) lost mainly to costs of 12-20 bp a round trip. QQQ trades at a fraction of that. The rule is published
(Zarattini, Aziz & Barbon 2024) and others have tested it: on the Nasdaq 100 it made money after costs over 2013-2026 (curupira.dev,
+8.8%/yr with up to 4x size and long+short) and in every year 2020-2026 on NQ futures (ripbacktest.com). On the S&P 500 it has
faded since 2025, so it isn't used there. All parameters come from the paper; none is searched here.
**Known contamination:** those tests include 2024-2026, so for this idea our 2024+ data isn't unseen. The clean test is the forward paper record.
**Expectation:** small. Long only and without leverage it should earn far less than the published figures, and probably less than SPY.

## Rule `noise_area_qqq_v1` (long or cash)
- Bars are 1-minute, stamped with their start, New York time. Session 09:30-16:00.
- Checks at T = 10:00, 10:30, ..., 15:30. price(T) = close of the last bar starting before T; if it starts more than 5 minutes
  before T, the check gives no entry (a held position is kept until the next check; two missed checks in a row: exit).
- open = the 09:30 bar's open. prev close = close of the previous session's last bar (before 13:00 on early-close days).
- sigma(T) = mean over the 14 previous usable sessions of |price(T) / open - 1|. Usable: a full session with a 09:30 bar.
- upper(T) = max(open, prev close) * (1 + sigma(T)). VWAP(T) = sum(typical price * volume) / sum(volume) over today's bars before T.
- At each check: price(T) > max(upper(T), VWAP(T)) -> long; otherwise flat. Fill: open of the first bar starting at or after T.
- Size at entry = min(1.0, 0.02 / sd) of the account, sd = sample standard deviation of the last 14 close-to-close returns (session closes as
  above). Not resized while held.
- Out at the open of the 15:55 bar. Never held overnight.
- Daily loss stop: at every 5-minute mark, if the day's result (realised + open) is at or below -2% of the day's starting equity, sell at the next bar's
  open and do nothing more that day.
- No trading on early-close days, or with fewer than 14 usable earlier sessions.

## Step B: one backtest on our QQQ bars, one logged trial
Periods: research 2016-2019, validation 2020-2023 (holdout lock on). Cost judged: **1 bp per side** (QQQ's quoted spread is well under 1 bp a side
in market hours; live slippage is measured to check it). Also reported: 0, 2 and the engine's standard 6 bp. The standard 6 bp stays unchanged
everywhere else. Also reported: long+short version, an always-long 10:00-15:55 control at the same size, SPY and QQQ buy-and-hold, yearly results, trades.
**It may go to paper only if both hold:**
1. the average trade before costs is positive in research AND in validation;
2. the return after 1 bp per side is positive over 2016-2023.
Otherwise nothing is deployed and the owner is asked. Passing permits paper trading only: real money still needs the normal gates.
No tuning after the result. Logged with `extra.kind = "intraday"` and the survivorship note.

## Step C: structure on the Pi
- A **second Alpaca paper account** for day trading only ($5,000), so the daily system's records, guards and gate 3 stay clean. The current account goes
  on as the SPY comparison. Keys: `ALPACA_INTRADAY_API_KEY` / `ALPACA_INTRADAY_SECRET_KEY` in the Pi's `.env`; the engine refuses to run if they
  are missing or equal to the daily account's.
- New package `live/intraday/` with its own ledger (`live/state/intraday.db`), flags and heartbeat file. The daily engine is unchanged.
- `trading-intraday.timer`: every 5 minutes 09:35-15:55 New York time, plus 15:56-15:59 every minute; `Persistent=false`, 45-second limit. About 80 calls a day. Half-hour
  calls decide; the others confirm fills, check the loss stop and close anything left over.
- Data: today's prices and VWAP from IEX only (real time on the free plan); earlier sessions from SIP. Market hours, early closes included, from the broker's calendar.
- Safety: long only; at most 100% of the account; loss stop as above; pause at 15% below the peak (manual resume); the shared kill switch blocks
  entries and closes the position; no entry on missing or stale data; idempotent order ids; a leftover position is sold at the first call in market hours.
- Each trade records the signal price, the quote and the fill, so real costs can be compared with 1 bp.
- The LLM never picks trades: the Pi runs this fixed code.

## Step D-E
Release to the Pi only with the owner's OK. Review after 3 and 6 months of paper: result after costs against cash and SPY, measured cost per side, and a re-run
of the rule on the same days (live vs backtest).
