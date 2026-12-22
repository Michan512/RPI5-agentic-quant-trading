# Plan D4 (frozen 2026-12-23): "Clean SPY" proxy design on Ken French portfolios (1963-2005); D4 "Clean SPY" proxy design on Ken French portfolios (1963-2005), a go/no-go for buying stock data

**Review:** Gemini 4 Neon, two rounds. Round 1 CHANGES (7: per-file block titles and NI fallback; beginning-of-month caps;
OP-only switch only if C_OP passes all tests; K6 checks 1992-2005; 5x5 INV file and per-sleeve K7; stock-rule mechanics left to
a stock-level plan; null/NaN/report details), all accepted. Round 2 CHANGES (3: one cap convention asserted, U_c = 7 disjoint
NI groups and fallback scope, standalone-sleeve costs), all accepted. Frozen; nothing tuned after the run. The report carries
shared.universe.SURVIVORSHIP_NOTE. Source: research/design_round3/MEETING.md.

## Context
- Owner goal: beat buy-and-hold SPY. 53 trials logged; price-only timing, sector rotation, day trading, price-based stock
  selection (2016-2023 data only), neural tilts and leverage designs all failed. Owner (asleep) told the planner to discuss with
  Gemini colleagues and go ahead.
- Research meeting tonight (Gemini Neon + Gemini Carbon, two rounds): both ranked first "Clean SPY": a cap-weighted top-500 US
  large-cap core that drops the weakest operating profitability, the fastest asset growers and the biggest net share issuers,
  annual rebalancing, lots held > 12 months (Australian 50% CGT discount), live fundamentals from free SEC EDGAR companyfacts.
- It cannot be tested on 2007-2023 now: survivorship-free stock prices exist here only from 2016 (and 2016-2023 was already used
  by two stock trials). Pre-2016 prices need WRDS (CRSP/Compustat; owner to ask the university) or paid data (owner's OK).
- So D4 is a DESIGN-ONLY proxy on Ken French value-weighted portfolios, data trimmed to <= 2005-12, to decide whether getting
  pre-2016 stock data is worth it. No 2007-2023 run exists in this plan. Pass => recommend data to the owner and freeze the
  stock rule; fail => recommend stopping the stock-selection line (hold SPY) or the CRSP-only insider-cluster fallback.

## Data (new download/load functions in research/data/french.py, trim at parse to <= 2005-12, monthly)
From the French library (ftp/ under BASE_URL): `25_Portfolios_ME_OP_5x5_CSV.zip`, `25_Portfolios_ME_INV_5x5_CSV.zip`,
`Portfolios_Formed_on_NI_CSV.zip`, plus the existing monthly factors (Mkt-RF, RF). Block titles differ by file (bivariate
files: "Average Value Weighted Returns -- Monthly", "Number of Firms in Portfolios", "Average Market Cap"; univariate files:
"Value Weight Returns -- Monthly" and their own count/size titles). The loader matches titles per file from an explicit table,
reads only monthly (YYYYMM) rows, and raises if a required block is missing. Pre-registered fallback: if the NI zip has no
monthly firm-count/size blocks, the NI sleeve, U_c, J_c and the NI null draws weight their groups equally among groups
with a return that month (stated in the report).
Cap of a cell = firms x average size. **Timing (one convention everywhere):** French rows hold beginning-of-month caps, so
month t is weighted by row t's cap for every sleeve, universe, VW_Big, junk mirror and null draw. A check per dataset asserts it:
corr(log(total cap)_t - log(total cap)_{t-1}, total-universe return of row t-1) > 0.8 and exceeds the same-row correlation by
> 0.5; if not, the run stops with an error (no switching at run time). NaN
returns and zero-firm cells are masked out of cap weighting. Existing FILES / download() stay unchanged (separate pair).

## Sleeves (cells cap-weighted inside a sleeve by beginning-of-month cap; fixed now)
- (a) Large-cap profitability: 25 Size x OP, ME4 and ME5, OP quintiles 3-5 (drops the bottom 40% OP among large caps); 6 cells.
  Universe U_a = ME4-ME5 x OP1-OP5 (= VW_Big). Junk J_a = ME4-ME5 x OP1-OP2.
- (b) Large-cap low asset growth: 25 Size x INV, ME4 and ME5, INV quintiles 1-3 (drops the top 40% growers). U_b = ME4-ME5 x
  INV1-INV5. J_b = ME4-ME5 x INV4-INV5.
- (c) Low net issuance: Portfolios formed on NI (value weighted): "<0", "Zero", "Lo 20", "Qnt 2", "Qnt 3" (drops the top-40%
  positive issuers; all sizes, value weighted). U_c = the 7 disjoint groups "<0", "Zero", "Lo 20", "Qnt 2", "Qnt 3", "Qnt 4",
  "Hi 20" (the file's decile columns are never used). J_c = "Qnt 4" + "Hi 20". Column names asserted from the file.
- Portfolio P = 1/3 each sleeve, reset at each June close (effective July, French's June formation); sleeves drift between
  resets; inside a sleeve, cell weights follow the cap each month (as a cap-weighted index would).

## Costs
6 bp per side on |target - drifted| sleeve weights at each June reset, plus a fixed 10 bp per year charged in July for
constituent reconstitution (a stock-level version would trade ~25-50%/yr one-way). Stress: 3x both (18 bp/side, 30 bp/yr).

## Benchmarks, controls, null
- Mkt = Mkt-RF + RF (no cost). VW_Big = all 10 cells of ME4-ME5 x OP1-OP5 cap-weighted by row t's (beginning-of-month) cap (the large-cap
  universe the sleeves draw from; no cost).
- C_OP = sleeve (a) alone, paying the full 10 bp/yr in July (30 under stress) and no reset cost (report; decides OP-only simplification, see below).
- Junk mirror (gross): 1/3 J_a, 1/3 J_b, 1/3 J_c; same June resets. Each sleeve and its own junk are also reported against
  its own universe U_a / U_b / U_c.
- Random-exclusion null: 1,000 draws (seed 20261223); each June, inside each sleeve's sort, keep a random set of cells of the
  same size as the rule keeps (OP: one shared draw of 3 of 5 quintiles applied to both ME4 and ME5; INV: likewise 3 of 5;
  NI: 5 of the 7 issuance groups), redrawn every June; same costs. Report the distribution of full-sample CAGR.

## Periods
Evaluation 1963-07..2005-12 (beginning-of-month caps; first sub-period starts 1963-07); sub-periods 1963-07..1977-12, 1978-01..1991-12, 1992-01..2005-12.

## Kill tests (all must hold)
K1. Full-sample net CAGR >= Mkt + 0.50%/yr and >= VW_Big + 0.50%/yr.
K2. Net CAGR above both Mkt and VW_Big in each of the three sub-periods.
K3. Worst month-end drawdown no deeper than Mkt's and VW_Big's, over the full sample and over 1992-2005.
K4. Net Sharpe (excess of RF) at least VW_Big's + 0.05, and information ratio vs VW_Big (annualised mean / tracking error of
    monthly differences) >= 0.30.
K5. The sorts carry information: full-sample net CAGR above the 95th percentile of the random-exclusion null, AND the junk
    mirror trails VW_Big by >= 1.00%/yr full-sample.
K6. At the 3x cost stress: full-sample CAGR above VW_Big, and 1992-2005 CAGR above both Mkt and VW_Big.
K7. No dead sleeve: each standalone sleeve (100% invested, paying the full 10 bp/yr in July and no reset cost) beats its own universe (U_a, U_b, U_c) over the full sample.
Pre-registered simplification: if P passes all and C_OP ALSO passes K1-K6 on its own (K5 with an OP-only null and J_a as the
junk mirror) and beats P on both full-sample net CAGR and Sharpe, the eventual stock rule is OP-only; otherwise three-signal.

## Logging and outputs
Design row `design_d4_clean_spy` (`extra.kind = "design"`, `results = {}`, kill tests, candidate; dedup by
(strategy, source sha)) logged unconditionally by `python -m research.design_round3.clean_spy --log`; report
`research/design_round3/clean_spy_design.md` (tables per period: CAGR / Sharpe / worst fall / IR for P, C_OP, junk, Mkt,
VW_Big; per-sleeve tables; timing check; null percentiles; stress; kill tests; a proxy/survivorship note).
CSV access stays inside research/data/french.py (no read_csv / raw paths in research/design_round3/). Nothing tuned after.

## If it passes (owner decides; not tonight)
Stock rule outline (direction only): top-500 US common stocks by cap; composite of percentile ranks (OP, -asset growth,
-net issuance; or OP only per the simplification), keep stocks outside the worst 40% of the composite, cap-weighted with a
single-name cap, annual late-June rebalance. The numeric buffer, the lot-age/CGT mechanics (consistent with an annual
calendar) and the stock engine are frozen in a separate stock-level plan before any stock data is read. A ~300-stock rule needs
the stock engine (not the 49-symbol ETF panel) and fractional shares on a small account. Before any
return is seen: an EDGAR companyfacts vs Compustat parity audit on 2012-2015 (rank correlation >= 0.95). Then one run on
2007-2019 and 2020-2023 through the normal screen.

## Risks
- Proxy gap: three separate sorts blended is not a stock-level intersection; NI portfolios include all sizes (value weighting
  makes them large-cap dominated); NYSE breakpoints differ from a top-500 cut; monthly data hides intra-month falls.
- Known factor decay post-publication (OP 2013, INV 2015): the design period predates publication, so a pass is necessary,
  not sufficient.
- Excluding cells makes a portfolio tracking an index with fewer names; drawdown K3 may fail in 2000-2002 if the bubble names
  were profitable (they mostly were not).

## Verification
Unit tests on synthetic data: block parsing for each file (returns/firms/size blocks, percent -> decimal, > 2005 rows never
stored, columns asserted), row-t (beginning-of-month) cap weighting used identically everywhere, the timing assertion, June resets and drift, costs, null reproducibility
and keep-set sizes, kill-test logic. Full suite before commit.
