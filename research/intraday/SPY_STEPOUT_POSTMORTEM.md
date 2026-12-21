# SPY intraday step-out: post-mortem (2026-12-22, trial 39)

Failed all four checks in both periods. The plan was not changed. Report: `research/trials/spy_stepout.md`. Every one of the
208 step-outs was reproduced exactly by a second, independent implementation. Details below use the research period
(2016-2019); validation is a yes/no check.

- **Was there a signal before costs?** Not one we can tell from luck: 31 step-outs, +0.086% each before costs, t = 0.66.
- **Did costs remove it?** Yes: a round trip costs 0.12%, leaving -0.034% each. Without the 5 best step-outs, research falls to
  +12.0%/yr against SPY's +14.3%, so a handful of days made all the gain.
- **Did validation agree?** No. The gain before costs was about zero (+0.001% over 177 step-outs), so cheaper execution alone
  would not rescue it: at 1+1 bp it still trailed SPY (+9.9% vs +12.0%).
- **It didn't protect against falls either:** the worst fall was slightly deeper than SPY's in both periods. Selling after a
  breakdown and buying back higher locks in small losses on days that reverse.
- **What it settles:** holding SPY overnight does remove the structural gap of rounds 1-3 (before costs the rule was level with
  or above SPY), but this breakdown signal has no measurable edge over the rest of the day.

**For later rounds:** don't retune the VIX level, band or check times; that would be fitting to seen data. Any SPY overlay needs
a signal worth clearly more than 0.12% per round trip, with evidence from outside 2016-2023.
