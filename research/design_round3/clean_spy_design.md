# D4 "Clean SPY" proxy design stage (Ken French monthly, <= 2005-12)

Plan: [PLAN.md](PLAN.md). Evaluation window: `1963-07..2005-12` (510 months). Row-t (beginning-of-month) cap weighting everywhere. June-close resets (effective July) with drift between resets. Costs: 6 bp/side on |target - drifted| sleeve weights at June reset + 10 bp/yr in July (stress: 3x both). Standalone sleeves (`S_a`, `S_b`, `S_c`, `C_OP`) pay full 10 bp/yr in July and no reset cost. Cells show `CAGR / Sharpe (excess of RF) / worst month-end DD / IR vs VW_Big`.

NI weighting: **Cap-weighted (row-t beginning-of-month firm count x average size)**.

## Timing assertion (beginning-of-month caps at row t)

| Dataset | corr(d log cap_t, r_{t-1}) | corr(d log cap_t, r_t) | Lead | Status |
|---|---:|---:|---:|---|
| ME x OP (ME4-ME5, 10 cells) | 0.9780 | 0.0018 | +0.9762 | PASS |
| ME x INV (ME4-ME5, 10 cells) | 0.9776 | 0.0004 | +0.9771 | PASS |
| NI (7 disjoint groups) | 0.9796 | 0.0276 | +0.9520 | PASS |

## Performance by period

| Period | P (net) | C_OP (net) | Junk mirror (gross) | Mkt | VW_Big |
|---|---:|---:|---:|---:|---:|
| 1963-07..2005-12 | +11.43% / 0.43 / -42.5% / +0.39 | +10.94% / 0.39 / -44.8% / +0.22 | +8.90% / 0.26 / -62.7% / -0.33 | +10.67% / 0.37 / -46.5% / +0.11 | +10.53% / 0.37 / -45.4% / +0.00 |
| 1963-07..1977-12 | +6.23% / 0.14 / -42.5% / +0.60 | +6.19% / 0.13 / -44.8% / +0.33 | +4.47% / 0.03 / -50.7% / -0.35 | +5.96% / 0.12 / -46.5% / +0.23 | +5.63% / 0.10 / -44.8% / +0.00 |
| 1978-01..1991-12 | +16.75% / 0.53 / -28.7% / +0.56 | +16.21% / 0.49 / -29.4% / +0.16 | +14.18% / 0.38 / -29.6% / -0.62 | +16.06% / 0.48 / -29.9% / +0.08 | +15.99% / 0.49 / -29.0% / +0.00 |
| 1992-01..2005-12 | +11.77% / 0.66 / -30.3% / +0.36 | +10.83% / 0.56 / -38.8% / +0.16 | +8.43% / 0.34 / -62.7% / -0.24 | +10.40% / 0.51 / -45.0% / +0.02 | +10.40% / 0.52 / -45.4% / +0.00 |

## Standalone sleeves vs own universe (1963-07..2005-12)

| Series | CAGR | Sharpe | Worst DD | IR vs own univ |
|---|---:|---:|---:|---:|
| S_a | +10.94% | 0.39 | -44.8% | +0.22 |
| J_a | +8.96% | 0.26 | -63.2% | -0.23 |
| U_a | +10.53% | 0.37 | -45.4% | +0.00 |
| S_b | +11.35% | 0.44 | -40.0% | +0.17 |
| J_b | +9.90% | 0.31 | -56.9% | -0.06 |
| U_b | +10.51% | 0.37 | -45.7% | +0.00 |
| S_c | +11.95% | 0.46 | -42.6% | +0.44 |
| J_c | +7.65% | 0.19 | -67.7% | -0.49 |
| U_c | +10.81% | 0.38 | -45.3% | +0.00 |

## Random-exclusion null (1000 draws, seed 20261223, 43 formation years)

| Portfolio | Observed CAGR | Percentile | p5 | p25 | p50 | p75 | p90 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P (3-sleeve) | +11.43% | 100.0th | +10.16% | +10.40% | +10.55% | +10.73% | +10.88% | +10.96% | +11.11% |
| C_OP (OP-only) | +10.94% | 92.8th | +9.80% | +10.15% | +10.41% | +10.66% | +10.87% | +10.99% | +11.23% |

## 3x cost stress (18 bp/side reset, 30 bp/yr in July)

| Period | P stress CAGR | C_OP stress CAGR | Mkt CAGR | VW_Big CAGR |
|---|---:|---:|---:|---:|
| 1963-07..2005-12 | +11.21% | +10.72% | +10.67% | +10.53% |
| 1992-01..2005-12 | +11.54% | +10.61% | +10.40% | +10.40% |

## Kill tests (PLAN K1-K7)

| Test | P (3-sleeve) | C_OP (simplification check) |
|---|---|---|
| K1. Full CAGR >= Mkt+0.50% and >= VW_Big+0.50% | PASS | FAIL |
| K2. CAGR > Mkt and > VW_Big in all 3 sub-periods | PASS | PASS |
| K3. Worst DD <= Mkt and VW_Big (full & 1992-2005) | PASS | PASS |
| K4. Sharpe >= VW_Big+0.05 and IR >= 0.30 | PASS | FAIL |
| K5. CAGR > null p95 and junk trails VW_Big >= 1.00% | PASS | FAIL |
| K6. 3x cost stress (full > VW_Big; 1992-2005 > both) | PASS | PASS |
| K7. No dead sleeve (each S_i > U_i full sample) | PASS | (n/a) |
| **ALL PASS** | **PASS** | **FAIL** |

OP-only simplification (P passes K1-K7, C_OP passes K1-K6, C_OP beats P on CAGR & Sharpe): **NO** (C_OP beats P on both: no).

**Candidate: D4** (selected rule: three-signal).

## Proxy and survivorship notes

- Three separate sorts blended 1/3 each is a proxy, not a stock-level intersection; NI portfolios include all sizes (value-weighted unless fallback is active); NYSE breakpoints differ from a top-500 cut; monthly data hides intra-month falls; design period predates OP (2013) and INV (2015) publications.
- Survivorship bias: the 19 single stocks are today's large-cap winners picked in 2026 (free data has no delisted stocks), so stock-picking results are biased upwards. The ETF part of the universe has traded continuously since 2006 and is not affected.

Logged: design_d4_clean_spy: trial 54
