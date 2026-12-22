# Sector rotation: design stage (Ken French data, 1927-2005)

Plan: [sector_rotation_plan.md](sector_rotation_plan.md) (fixed before results).

**This is a design set**: it chooses a candidate and does not judge it. Nothing here enters `results`, the screen or the gates.

Survivorship: the Ken French industry data includes delisted firms, so it has no survivorship bias of its own. It is industry portfolios grouped into sectors, not the sector ETFs.

## Data checks

- Cap-weighted 9-sector mix vs FF market, 1927-01 to 2005-12: correlation 0.9996 (min 0.99), annualised mean gap +0.03% (limit 0.5%): PASS
- Timing test (information only): log change of total cap vs previous month's market return 0.969, vs the same month's 0.090

## Whole (1927-07 to 2005-12)

| Candidate | CAGR | Worst fall | Sharpe | Turnover/yr | CAGR at double cost |
|---|---:|---:|---:|---:|---:|
| *market* | +10.01% | -83.7% | 0.60 | | |
| R1 | +12.60% | -74.6% | 0.75 | 190% | +12.35% |
| R2 | +12.01% | -77.9% | 0.71 | 84% | +11.90% |

## First (1927-07 to 1965-12)

| Candidate | CAGR | Worst fall | Sharpe | Turnover/yr | CAGR at double cost |
|---|---:|---:|---:|---:|---:|
| *market* | +9.64% | -83.7% | 0.53 | | |
| R1 | +12.88% | -74.6% | 0.69 | 175% | +12.65% |
| R2 | +11.51% | -77.9% | 0.63 | 81% | +11.40% |

## Second (1966-01 to 2005-12)

| Candidate | CAGR | Worst fall | Sharpe | Turnover/yr | CAGR at double cost |
|---|---:|---:|---:|---:|---:|
| *market* | +10.37% | -46.5% | 0.71 | | |
| R1 | +12.33% | -43.3% | 0.84 | 205% | +12.06% |
| R2 | +12.50% | -44.6% | 0.84 | 86% | +12.38% |

Costs: 6 bp on every buy and sell; double cost = 12 bp a side.

## Selection (rule fixed before results)

- R1: qualifies
- R2: qualifies

**Selected: R1**

Trials: R1: trial 43, R2: trial 44
