# Research meeting 2026-12-23: which data and which kind of investment suit this system?

Owner (2026-12-22): "go with 1 and 2 [leverage only in recoveries; a meeting aimed at new data], gemini should be available now
so use that, also think about for the scope of what we doing, what type of data and what type of investment is most suitable".
Colleagues: Gemini 4 Neon and Gemini 4 Carbon (clean context: a self-contained brief, run in an empty folder, no repo access).
Two rounds: (1) scope view + 3 ideas each; (2) swap, rank all, choose one design that can run on pre-2006 data.

## Scope conclusions (both colleagues agreed; the planner agrees)
- **Data:** slow-moving, point-in-time non-price data: company fundamentals (operating profitability, asset growth, net share
  issuance) from SEC EDGAR XBRL (`companyfacts`, indexed by filing date), and insider open-market purchases (Form 4). Price-only
  signals are exhausted here (50+ trials).
- **Investment type:** US large caps, cap-weighted (keeps SPY's mega-cap structure and its drawdown profile), long-only, annual
  rebalancing with wide buffers, lots held > 12 months: an Australian resident gets the 50% CGT discount after 12 months, and
  high turnover loses both that and buy-and-hold deferral. Or SPY as the core with a small stock satellite.
- **Leverage:** drop it (SSO costs ~1.6%/yr over bills, research-only, and timing it failed). Confirmed tonight by D3
  (`research/design_round2/`, failed).
- **Binding constraint is data, not ideas:** survivorship-free stock prices only from 2016 here, so the fixed 2007-2019
  research window can't be tested, and 2016-2023 has been used twice. The next stock trial waits for pre-2016 data:
  university WRDS (CRSP + Compustat; academic licences usually allow research backtests, not feeding live trading, so live runs
  must use free EDGAR + Alpaca) or a short paid download only if the proxy below passes. Recurring vendor fees ($300-600/yr)
  are not worth it on a ~$5k account.

## Ranking (round 2; both colleagues put A1 first)
1. A1 "Clean SPY": cap-weighted top-500 core minus weak profitability, fast asset growth and heavy dilution; annual; >12m holds.
2. B2 SPY core + small beta-capped opportunistic insider-cluster satellite (needs only CRSP prices + free Form 4 XML from 2003).
3. B1 industry-neutral cash-profitability + net-buyback 30-stock compounders (concentration risk vs mega-caps).
4. Planner's quality/issuance view (merged into A1).
5. B3 sector-matched low short interest (no free history; thin signal in mega-caps).
6. A2 insider buying + short-interest veto (falling-knife drawdowns).
7. A3 13F best ideas (45-day lag, crowding, no free pre-2013 data).

## Decision
Run A1 as a design-only proxy on Ken French value-weighted portfolios 1963-2005 (D4, `PLAN.md` in this folder) to decide
whether obtaining pre-2016 stock data is worth it. No 2007-2023 run is possible or planned tonight.
