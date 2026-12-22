"""
Hard weight limits that every strategy's output must satisfy.

Both the backtest engine (research) and the live risk layer (Pi) check these.
Changing any value here is a risk-limit change: ask the project owner first.
"""

LONG_ONLY = True
MAX_TOTAL_WEIGHT = 1.0      # cash account: weights may sum to at most 100%, rest is cash
MAX_WEIGHT_STOCK = 0.25     # proposal: "25% maximum per stock"

# Interpretation (confirmed by the owner on 2026-11-25): the proposal's 25% cap is "per stock",
# and its own benchmarks hold one broad index ETF at 100% (buy-and-hold, trend).
# So broad ETFs listed in shared/universe.py may be held up to 100%.
MAX_WEIGHT_ETF = 1.0

# Sector ETFs (shared/universe.SECTOR_ETFS) are a concentrated bet: capped like a stock
# (owner decision 2026-11-26).
MAX_WEIGHT_SECTOR_ETF = 0.25

# Leveraged ETFs (shared/universe.LEVERAGED_ETFS): research-only exception.
# Owner approval (2026-12-22): "Can I add SSO as a tradable ETF capped at 50% of the
# account, and accept up to 1.5x stock exposure for this research trial? Paper or live
# use would still wait until the risk rules let exposure be cut during a halt."
# Reply: "discuss with another opus 5.6 high and gemini 4 carbon high, once agreement is
# being made just implement and test".
MAX_WEIGHT_LEVERAGED_ETF = 0.50

# Floating-point tolerance used when checking the limits.
TOLERANCE = 1e-9
