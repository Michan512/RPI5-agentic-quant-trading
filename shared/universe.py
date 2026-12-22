"""
The fixed trading universe. Both research and live read this list.

Strategies are rules over this list; they must never name individual tickers
(except the role-based ETFs below, which strategies look up by role).

SURVIVORSHIP / HINDSIGHT WARNING
--------------------------------
These 19 stocks are today's large, successful US companies, chosen in 2026.
Free Yahoo data has no delisted companies, so we cannot rebuild what the
"largest 20 stocks" were in, say, 2007. Any backtest over this list is biased
upwards (we already know these companies survived and grew). Every result
must carry this note until a point-in-time universe is available.
"""

# Single stocks: subject to the per-stock weight cap in shared/limits.py.
STOCKS: tuple[str, ...] = (
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN",
    "META", "TSLA", "JPM", "V", "JNJ",
    "WMT", "PG", "XOM", "UNH", "HD",
    "MA", "BAC", "DIS", "NFLX",
)

# Broad asset-class ETFs, looked up by role so strategies never hard-code tickers.
# All have traded continuously since 2006 or earlier, so this part of the universe
# has no survivorship bias. Added 2026-11-26 (owner approved). May be held up to 100%.
ETF_ROLES: dict[str, str] = {
    "broad_index": "SPY",       # US large caps (S&P 500)
    "intl_developed": "EFA",    # developed markets outside North America
    "emerging": "EEM",          # emerging markets
    "mid_bond": "IEF",          # 7-10 year US Treasuries
    "long_bond": "TLT",         # 20+ year US Treasuries
    "short_bond": "SHY",        # 1-3 year US Treasuries (the "safe" asset)
    "gold": "GLD",
    "real_estate": "VNQ",       # US REITs
    "commodities": "DBC",       # broad commodity futures
    # Added 2026-11-29 (owner: "add more ETFs" so the agent has more honest material).
    # Rule for adding: a broad, liquid fund trading since before 2006, so it covers the
    # whole research period (from 2007) with no gaps and no survivorship bias.
    "small_cap": "IWM",         # Russell 2000 (2000)
    "mid_cap": "IJH",           # S&P MidCap 400 (2000)
    "small_value": "IJS",       # S&P SmallCap 600 Value (2000)
    "large_value": "IWD",       # Russell 1000 Value (2000)
    "large_growth": "IWF",      # Russell 1000 Growth (2000)
    "equal_weight_large": "RSP",  # S&P 500 equal-weight (2003): the bias-free cousin of equal-weighting
    "nasdaq_100": "QQQ",        # Nasdaq-100 (1999)
    "dividend": "DVY",          # US dividend payers (2003)
    "tips": "TIP",              # inflation-protected Treasuries (2003)
    "corp_bond": "LQD",         # investment-grade corporate bonds (2002)
    "europe": "VGK",            # developed Europe (2005)
    "japan": "EWJ",             # Japan (1996)
}

# US sector ETFs (Select Sector SPDRs, all since 1998). One sector is a concentrated
# bet, so each is capped like a single stock (owner decision 2026-11-26).
SECTOR_ETFS: tuple[str, ...] = (
    "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU",
)

# Leveraged ETFs: research-only exception (owner-approved 2026-12-22).
# Not in ETF_ROLES so agent briefs and broad-ETF helpers do not expose them.
LEVERAGED_ETF_ROLES: dict[str, str] = {
    "broad_index_2x": "SSO",    # 2x S&P 500, ProShares, trading since June 2006; owner-approved 2026-12-22 for research only
}
LEVERAGED_ETFS: tuple[str, ...] = tuple(LEVERAGED_ETF_ROLES.values())

ETFS: tuple[str, ...] = tuple(ETF_ROLES.values()) + SECTOR_ETFS + LEVERAGED_ETFS

# Tradable = stocks + ETFs.
TRADABLE: tuple[str, ...] = STOCKS + ETFS

# Data-only series (signals, never traded). Use ref(name) in strategy code. Units as Yahoo reports them.
REFERENCE_ROLES: dict[str, str] = {
    "vix": "^VIX",
    "vix_3m": "^VIX3M",
    "yield_10y": "^TNX",
    "yield_3m": "^IRX",
    "bond_vol": "^MOVE",
    "high_yield_bond": "HYG",
}
REFERENCE_NOTES: dict[str, str] = {
    "vix": "S&P 500 30-day implied volatility, in vol points (e.g. 15 = 15%), from 1990",
    "vix_3m": "3-month implied volatility, vol points, from Jul 2006 (vix / vix_3m > 1 = stress)",
    "yield_10y": "10-year Treasury yield, in percent",
    "yield_3m": "13-week Treasury bill yield, in percent",
    "bond_vol": "ICE BofA MOVE index: Treasury implied volatility, from 2002",
    "high_yield_bond": 'high-yield corporate bond ETF price, from Apr 2007 (vs etf("mid_bond") = credit stress)',
}
REFERENCE: tuple[str, ...] = tuple(REFERENCE_ROLES.values())

ALL_SYMBOLS: tuple[str, ...] = TRADABLE + REFERENCE

SURVIVORSHIP_NOTE = (
    "Survivorship bias: the 19 single stocks are today's large-cap winners picked in 2026 "
    "(free data has no delisted stocks), so stock-picking results are biased upwards. "
    "The ETF part of the universe has traded continuously since 2006 and is not affected."
)


def etf(role: str) -> str:
    """Return the ticker for an ETF role, e.g. etf('broad_index') -> 'SPY'."""
    return ETF_ROLES[role]


def ref(name: str) -> str:
    """Symbol of a data-only series, e.g. ref('vix') -> '^VIX'. Use it to read data.close[...]; never hold it."""
    return REFERENCE_ROLES[name]


def is_stock(ticker: str) -> bool:
    return ticker in STOCKS


def is_sector_etf(ticker: str) -> bool:
    return ticker in SECTOR_ETFS


def leveraged_etf(role: str) -> str:
    """Return the ticker for a leveraged ETF role, e.g. leveraged_etf('broad_index_2x') -> 'SSO'."""
    return LEVERAGED_ETF_ROLES[role]


def is_leveraged_etf(ticker: str) -> bool:
    return ticker in LEVERAGED_ETFS


def etfs(*roles: str) -> list[str]:
    """Tickers for several roles, in order."""
    return [ETF_ROLES[r] for r in roles]
