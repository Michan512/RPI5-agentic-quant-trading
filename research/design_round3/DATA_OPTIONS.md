# D4 stock test: paid data options (checked 2026-12-23; nothing bought)

What the test needs: daily US prices for 2007-2023 with delisted companies, dividends, market cap by date, and
fundamentals as first reported (operating profit, total assets, shares) with filing dates, from about 2005.

| Option | Price (USD) | Prices | Delisted | Dividends | Point-in-time fundamentals | After cancelling | Fit |
|---|---|---|---|---|---|---|---|
| **Sharadar Bundle, full history** | $69/month or $499/year | from Dec 1997 | yes, also in the fundamentals | yes, plus spin-offs and mergers | yes, from 1998, by SEC filing date, restatements excluded; daily market cap from Dec 1998 | delete within 30 days, unless a full year (or 12 months) was paid; backtest results may be kept | **All needs met on paper** |
| EODHD All-in-one | $99.99/month | 30+ years; delisted "mostly from Jan 2000" | prices yes; fundamentals not stated | yes | filing dates not found on the pages read | keeping data not stated | Unclear, and dearer |
| Norgate Platinum | $346.50/6 months, $630/year | from 1990 | yes | yes | **no** (latest values only) | delete, no exception | No; it also bars use with personal AI accounts |
| MarketParquet | $79 once | from 2000 | yes | **no** | **no** | keep | No (unnamed operator, no fundamentals or dividends) |

**Free SEC data can't fill the fundamentals gap.** Its structured files start in 2009 Q1, so they can't supply 2005-2008, which the
2007-2019 research window needs. They remain the free source for live use. So the "cheap prices + free SEC
fundamentals" route is out, and the planned EDGAR parity audit (2012-2015) would compare against Sharadar, not Compustat.

## Decision after review (Gemini 4 Neon, 2026-12-23): don't buy now
Neon returned CHANGES (4, all accepted after checking the code), replacing the recommendation below:
1. Don't pay at a $5,000 account; hold SPY. Reconsider at about $50,000+.
2. A free check comes first: the same Ken French files cover 2007-2023, so the unchanged D4 rule can be run on them once, with
   kill rules frozen beforehand, no tuning and nothing from 2024 on. It uses the first look at 2007-2023 for this idea; owner's OK needed.
3. Gate 1 only loads the 49-symbol panel, so a stock-level pass would need Sharadar again after the 30-day deletion.
4. Before any stock engine: show ~300 holdings work on the account ($1 minimum order, `Broker.dividends()` stops at 2,000
   rows, Australian tax records).
Neon's judgement (not a calculation): 15-25% chance of beating SPY after costs in both periods.

## First recommendation (superseded)
Sharadar Bundle, one month, bought only after the stock-level plan is frozen and the code runs on its free sample
(30 Dow companies). Take the full year only if the test passes and the data must be kept for gate 1 re-runs.

Money check: D4's design edge was +0.76%/yr over the market (11.43% vs 10.67%), before any decay since publication.
On $5,000 that is about $38/yr, so one month costs roughly two years of the hoped-for edge, and the yearly plan about 13.

## Licence points that bind us (Sharadar personal licence)
- Own account and personal research only. No sharing: raw files stay gitignored and never go in the repo.
- A hosted AI (Claude, Gemini) may see only limited excerpts, never a full table, a security's full history or a bulk file.
  Scripts run locally and print summaries only.
- On the monthly plan: delete raw files, caches and rebuildable extracts within 30 days of ending; keep results and statistics.

## Not confirmed
- Whether exactly one month can be bought and then cancelled (the page only says "per month or per year"). Check at checkout.
- "99% free of survivorship bias" is the vendor's own estimate; we'd check it against our 2016-2023 universe.

Sources: sharadar.com (/subscribe, /terms, /docs/faqs, /docs/daily, /docs/fundamentals, /docs/stocks, /docs/actions);
norgatedata.com (/stockmarketpackages.php, /subscribe/eula.php, /faq.php, /data-package-faq.php);
eodhd.com (/pricing, /financial-apis/terms-conditions, delisted FAQ); marketparquet.com (/historical-market-data, /license,
/data-quality); sec.gov/dera/data/financial-statement-data-sets.
