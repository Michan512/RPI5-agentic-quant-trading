# Day trading, separate idea family: SPY intraday step-out overlay (plan)

**Status: fixed 2026-12-22, before any code or result.** The owner asked (2026-12-22) to keep exploring day-trading
options while round 4's quotes download. This does not replace or change round 4, and it was fixed before round 4's
result. Plan reviewed by Gemini 4 Neon (verdict CHANGES; all five changes are included below). Every rule is fixed;
a change after a result is a new trial. The trial is logged whatever happens. It takes the next free trial number, so
round 4 may be logged after it (its plan says "trial 39").

**Reason (from rounds 1-3):** every round was flat overnight, and most of SPY's return on visible data comes overnight
(2016-19: +10.6%/yr close to open vs +3.8% open to close). Costs were also larger than the edge. So hold SPY by default,
every night included, and only step out to cash during a day when the market breaks down.

**Claude's expectation:** more likely to fail than pass. A step-out has to gain more than 12 bp just to cover its cost.

## Rule: one version = one trial (`spy_stepout_v1`)

- Long SPY or cash, no leverage, no shorts. At most one step-out and one buy-back a day; in SPY every night.
- Only on full trading days, and only if the last VIX close before that day is >= 20 (moves grow with volatility,
  costs don't).
- sigma(m) = the mean over the 14 previous usable sessions of |price at minute m / that day's 09:30 open - 1|.
- Lower band(m) = min(today's 09:30 open, previous close) * (1 - sigma(m)).
- **Step out:** checks at 10:00, 10:30, ..., 15:00. If price < lower band, sell at the next bar's open.
- **Buy back:** at later checks through 15:30, if price > min(lower band, today's VWAP so far), buy at the next bar's
  open. Otherwise buy at the 15:55 bar's open.
- The band idea is adapted from published intraday-momentum work (Gao, Han, Li & Zhou 2018; Zarattini, Aziz & Barbon
  2024). The VIX level, the 14 days and the half-hour checks are conventional values, not searched.

## Data rules

- Minute bars: SPY through `research.data.minute.load_minute`, 2016-2023, loaded in one run so 2020 has warm-up.
  SPY daily total returns and VIX through `research.data.loader.load_panel`. The holdout lock stays on.
- Bars are stamped with their start time. "Price at check T" is the close of the last bar starting before T; if that bar
  starts more than 5 minutes before T, skip that check. A fill is the open of the first bar starting at or after T.
- Buying back at the end: the first bar starting at or after 15:55, else the day's last close. A step-out whose fill would
  be at or after 15:55 doesn't happen.
- The previous close comes from the minute bars (never Yahoo's dividend-adjusted price): the previous session's last bar,
  counting only bars before 13:00 on NYSE early-close days.
- A usable session for sigma is a full trading day with a 09:30 bar. Inside it, a missing minute takes the last earlier
  close. Fewer than 14 usable sessions before today, no 09:30 bar today, no previous close, or no VIX close in the 5
  calendar days before today: no step-out.
- VWAP so far: sum(typical price * volume) / sum(volume) over bars before T, typical price = (high + low + close) / 3.

## Return and costs

- Step-out day: (1 + SPY total return) * (sell / buy-back) * (1 - c) / (1 + c) - 1. Other days: SPY's total return.
- **Benchmark:** the same daily series with no step-outs, same dates, same formulas (so a rule that never trades ties SPY
  exactly).
- Judged at the owner-fixed cost, c = 1 + 5 bp per side. Also reported, never judged: 1 + 1 bp and no cost.

## Screen, in BOTH research (2016-2019) and validation (2020-2023)

1. CAGR above buy-and-hold SPY and above 5%/yr, after costs.
2. Worst fall no deeper than SPY's.
3. Still above SPY when the 5 best step-outs are replaced by SPY's return on those days.
4. Still above SPY at double cost.

Reported: number of step-outs, mean gain per step-out before and after cost, its t-statistic, excess over SPY by year,
skipped early-close days (expect 15).

A pass allows one gate-1 attempt only with the owner's OK. Gate 1 today runs daily strategies and caps turnover at 300%/yr,
so an intraday path would also need the owner's decision.

## Known limits

- Few step-outs in calm years (2017 may have none), so little statistical power.
- 2016-2023 has been used by many trials, and it is generally known when the volatile periods were.
- In a cash account the buy-back uses unsettled money, so settlement rules must be checked before any paper run.
