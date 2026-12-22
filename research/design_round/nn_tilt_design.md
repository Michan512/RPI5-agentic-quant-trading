# D2 design stage: neural style/sector tilt (Ken French data to 2005-12)

Plan: [PLAN.md](PLAN.md), section D2 (fixed before results). **A design set**: nothing here enters `results`, the screen or the gates. Ken French portfolios include delisted firms; they are not the ETFs.

## Selection on 1980-1989 (models fitted on 1929-1979)

| Strength (weight decay; ridge alpha / n) | 0.01 | 0.1 | 1 | chosen |
|---|---:|---:|---:|---:|
| NN IC | +0.0741 | +0.0768 | +0.0801 | 1 |
| Linear twin IC | +0.0777 | +0.0768 | +0.0734 | 0.01 |

## Mean monthly rank correlation (IC)

1990-2005: models refitted on 1929-1989 and frozen.

| Model | 1980-1989 (selection) | 1990-1997 | 1998-2005 |
|---|---:|---:|---:|
| NN | +0.0801 | +0.1175 | +0.0394 |
| Linear twin | +0.0777 | +0.1516 | +0.0385 |
| Baseline (12m rel.) | +0.0498 | +0.1028 | +0.0704 |

## Portfolios (60% market + 40% tilt)

| Portfolio | CAGR 1990-1997 | CAGR 1998-2005 | CAGR 1990-2005 | 12 bp 1990-1997 | 12 bp 1998-2005 | before costs 1990-1997 | before costs 1998-2005 | Worst fall 1990-2005 | Turnover/yr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NN | +17.08% | +7.85% | +12.37% | +16.89% | +7.66% | +17.27% | +8.04% | -36.3% | 141% |
| Linear twin | +18.26% | +7.09% | +12.54% | +18.07% | +6.89% | +18.46% | +7.28% | -37.1% | 145% |
| Baseline (12m rel.) | +17.97% | +8.16% | +12.96% | +17.89% | +8.09% | +18.04% | +8.24% | -36.3% | 55% |
| Static mix | +16.36% | +6.58% | +11.36% | +16.34% | +6.57% | +16.37% | +6.59% | -38.0% | 10% |
| Market | +16.36% | +5.26% | +10.67% |  |  |  |  | -45.0% | 0% |

Random null, 95th percentile of 1,000 portfolios' CAGR before costs: 1990-1997 +17.31%, 1998-2005 +8.01%.

Costs 6 bp a side (stress 12); ETF fees sectors and market 0.10%/yr, style 0.20%/yr, on holdings. "Before costs" leaves out trading costs only. The market line has no fee or cost. Turnover is one-way. Portfolios start from cash in 1990-01.

## Kill tests

| Test | NN | Linear twin |
|---|---|---|
| (i) beats the market | pass | pass |
| (ii) beats the linear twin by >= 0.5%/yr | FAIL | n/a |
| (iii) beats the baseline | FAIL | FAIL |
| (iv) before costs, beats the random 95th percentile | FAIL | FAIL |
| (v) beats the static mix | pass | pass |
| (vi) at 12 bp still beats the market | pass | pass |
| (vii) worst fall no deeper than the market's | pass | pass |
| (viii) turnover <= 300%/yr | pass | pass |

**No candidate: D2 stops, no 2007-2023 run.**

Trials: design_d2_nn: already logged, design_d2_linear: already logged
