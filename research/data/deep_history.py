"""
1962-2005 S&P 500 deep-history data and backtest helper (REPORT ONLY).

This module is copied into the Docker sandbox (no network, no yfinance), so
yfinance and urllib are imported only inside fetch(). Nothing here ever downloads
or reads data on or after FETCH_END (2006-01-31), keeping it strictly before
DATA_START / research / validation / holdout.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from research.data.loader import RAW_DIR
from research.engine.backtest import run_backtest
from research.strategies.buy_hold import BuyHold
from shared.strategy import PriceView, Strategy
from shared.universe import ALL_SYMBOLS, etf, leveraged_etf, ref

PANEL_VERSION = 2
SYNTHETIC_2X_FEE = 0.009                        # 0.9%/yr expense ratio (ProShares SSO)
CROSS_CHECK_2X_PERIOD = (pd.Timestamp("2006-07-03"), pd.Timestamp("2023-12-31"))
MAX_2X_GAP = 0.005                              # 0.5 %/yr
MIN_2X_CORR = 0.99

DEEP_DIR = RAW_DIR / "deep"                     # gitignored with the rest of data/raw
WARMUP_START = pd.Timestamp("1960-01-04")
DEEP_PERIOD = (pd.Timestamp("1962-01-01"), pd.Timestamp("2005-12-31"))
FETCH_END = pd.Timestamp("2006-01-31")          # nothing later is ever downloaded or read
SHILLER_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"
CROSS_CHECK_PERIOD = (pd.Timestamp("1988-01-04"), pd.Timestamp("2005-12-30"))
MAX_CROSS_CHECK_GAP = 0.003                     # 0.3 %/yr
SNAPSHOT_DIR = Path(__file__).resolve().parents[2] / "research" / "agent" / "sandbox_data" / "deep"

_YAHOO_SERIES: tuple[tuple[str, str, str], ...] = (
    ("^GSPC", "1959-01-01", "GSPC.csv"),
    ("^SP500TR", "1988-01-01", "SP500TR.csv"),
    ("^IRX", "1959-01-01", "IRX.csv"),
    ("^TNX", "1962-01-01", "TNX.csv"),
    ("^VIX", "1990-01-01", "VIX.csv"),
)


def fetch(deep_dir: Path = DEEP_DIR, force: bool = False) -> None:
    """Download pre-2006 Yahoo series and Shiller monthly dividends into deep_dir."""
    import urllib.request
    import yfinance as yf

    deep_dir = Path(deep_dir)
    deep_dir.mkdir(parents=True, exist_ok=True)
    end_str = FETCH_END.strftime("%Y-%m-%d")

    for ticker, start_str, filename in _YAHOO_SERIES:
        out_path = deep_dir / filename
        if out_path.exists() and not force:
            continue
        df = yf.download(ticker, start=start_str, end=end_str, progress=False, auto_adjust=False)
        if df.empty:
            raise RuntimeError(f"no data returned for {ticker}")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        s = df["Close"].copy()
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        s = s[s.index < FETCH_END]
        out = pd.DataFrame({"close": s.astype(float)}, index=s.index)
        out.index.name = "date"
        out.to_csv(out_path)

    shiller_path = deep_dir / "shiller.csv"
    if not shiller_path.exists() or force:
        with urllib.request.urlopen(SHILLER_URL, timeout=60) as resp:
            raw = resp.read()
        shiller = pd.read_csv(io.BytesIO(raw))
        shiller["Date"] = pd.to_datetime(shiller["Date"]).dt.tz_localize(None).dt.normalize()
        shiller = shiller[shiller["Date"] < FETCH_END].sort_values("Date")
        shiller.to_csv(shiller_path, index=False)


def _read_close_csv(path: Path) -> pd.Series:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [c.lower() for c in df.columns]
    s = df["close"].astype(float)
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[(s.index >= WARMUP_START) & (s.index <= DEEP_PERIOD[1]) & (s.index < FETCH_END)]


def _shiller_monthly_dividends(path: Path, index: pd.DatetimeIndex) -> pd.Series:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    dates = pd.to_datetime(df[cols["date"]]).dt.tz_localize(None).dt.normalize()
    mask = (dates <= DEEP_PERIOD[1]) & (dates < FETCH_END)
    divs = pd.Series(df.loc[mask, cols["dividend"]].astype(float).values,
                     index=dates[mask].dt.to_period("M"))
    divs = divs[~divs.index.duplicated(keep="last")].sort_index()
    all_months = pd.period_range(index[0].to_period("M"), index[-1].to_period("M"), freq="M")
    monthly = divs.reindex(all_months).ffill()
    return pd.Series(monthly.reindex(index.to_period("M")).to_numpy(dtype=float), index=index)


def _shiller_daily_returns(gspc: pd.Series, dividends: pd.Series) -> pd.Series:
    prev_p = gspc.shift(1)
    return (gspc / prev_p - 1.0) + (dividends / 252.0) / prev_p


def build_panel(deep_dir: Path = DEEP_DIR) -> dict[str, pd.DataFrame]:
    """Build {field: DataFrame} on ^GSPC trading dates (1960-01-04 .. 2005-12-31)."""
    deep_dir = Path(deep_dir)
    gspc = _read_close_csv(deep_dir / "GSPC.csv")
    index = gspc.index
    index.name = "date"
    if len(index) < 2:
        raise ValueError("GSPC.csv has fewer than 2 rows in deep-history range")

    sp500tr = _read_close_csv(deep_dir / "SP500TR.csv").reindex(index)
    irx = _read_close_csv(deep_dir / "IRX.csv").reindex(index)
    tnx = _read_close_csv(deep_dir / "TNX.csv").reindex(index)
    vix = _read_close_csv(deep_dir / "VIX.csv").reindex(index)
    dividends = _shiller_monthly_dividends(deep_dir / "shiller.csv", index)

    shiller_ret = _shiller_daily_returns(gspc, dividends)
    tr_ret = sp500tr.pct_change()
    splice_date = pd.Timestamp("1988-01-04")
    daily_ret = shiller_ret.where(index < splice_date, tr_ret.where(tr_ret.notna(), shiller_ret))
    broad_index = 100.0 * (1.0 + daily_ret.fillna(0.0)).cumprod()

    irx_prev = irx.ffill().shift(1)
    tbill_growth = (1.0 + irx_prev / 100.0) ** (1.0 / 252.0)
    short_bond = 100.0 * tbill_growth.fillna(1.0).cumprod()

    rf = tbill_growth - 1.0
    sso_ret = 2.0 * daily_ret.fillna(0.0) - rf.fillna(0.0) - SYNTHETIC_2X_FEE / 252.0
    sso_ret.iloc[0] = 0.0
    broad_2x = 100.0 * (1.0 + sso_ret).cumprod()

    close = pd.DataFrame(np.nan, index=index, columns=list(ALL_SYMBOLS), dtype=float)
    close.index.name = "date"
    close[etf("broad_index")] = broad_index
    close[etf("short_bond")] = short_bond
    close[leveraged_etf("broad_index_2x")] = broad_2x
    close[ref("yield_3m")] = irx.ffill(limit=5)
    close[ref("yield_10y")] = tnx.ffill(limit=5)
    close[ref("vix")] = vix.ffill(limit=5)

    # No reliable opens before the 1960s; next-open fills become next-day-close fills, a one-day delay.
    volume = pd.DataFrame(
        np.where(close.notna(), 1e9, np.nan),
        index=index,
        columns=close.columns,
        dtype=float,
    )
    volume.index.name = "date"
    return {
        "open": close.copy(),
        "high": close.copy(),
        "low": close.copy(),
        "close": close,
        "volume": volume,
    }


def _cagr(series: pd.Series) -> float:
    s = series.dropna()
    years = (s.index[-1] - s.index[0]).days / 365.25
    total = float(s.iloc[-1] / s.iloc[0] - 1.0)
    return float((1.0 + total) ** (1.0 / years) - 1.0)


def cross_check(deep_dir: Path = DEEP_DIR) -> dict:
    """Compare Shiller-dividend total return against ^SP500TR over 1988-2005."""
    deep_dir = Path(deep_dir)
    gspc = _read_close_csv(deep_dir / "GSPC.csv")
    sp500tr = _read_close_csv(deep_dir / "SP500TR.csv")

    start, end = CROSS_CHECK_PERIOD
    dates = gspc.index[(gspc.index >= start) & (gspc.index <= end)]
    g = gspc.reindex(dates)
    tr = sp500tr.reindex(dates).ffill()
    dividends = _shiller_monthly_dividends(deep_dir / "shiller.csv", dates)

    shiller_ret = _shiller_daily_returns(g, dividends).fillna(0.0)
    shiller_eq = 100.0 * (1.0 + shiller_ret).cumprod()

    shiller_cagr = _cagr(shiller_eq)
    official_cagr = _cagr(tr)
    gap = shiller_cagr - official_cagr
    return {
        "shiller_cagr": shiller_cagr,
        "official_cagr": official_cagr,
        "gap": gap,
        "ok": bool(abs(gap) <= MAX_CROSS_CHECK_GAP),
    }


def synthetic_2x_cross_check(panel_visible: dict[str, pd.DataFrame]) -> dict:
    """Compare synthetic 2x SPY (2*r_SPY - rf - 0.9%/252) against real SSO over 2006-07-03..2023-12-31."""
    close = panel_visible["close"]
    spy_col = etf("broad_index")
    sso_col = leveraged_etf("broad_index_2x")
    irx_col = ref("yield_3m")

    # Compute returns and previous-day ^IRX on the full visible history before slicing the window.
    spy_ret = close[spy_col].pct_change(fill_method=None)
    sso_ret_real = close[sso_col].pct_change(fill_method=None)
    irx_prev = close[irx_col].ffill().shift(1)
    rf = (1.0 + irx_prev / 100.0) ** (1.0 / 252.0) - 1.0
    sso_ret_syn = 2.0 * spy_ret - rf - SYNTHETIC_2X_FEE / 252.0

    start, end = CROSS_CHECK_2X_PERIOD
    mask = (close.index >= start) & (close.index <= end)
    df = pd.DataFrame({
        "syn": sso_ret_syn.loc[mask],
        "real": sso_ret_real.loc[mask],
    }).dropna()
    if len(df) < 2:
        raise ValueError("insufficient overlapping SPY/SSO/^IRX data for 2x cross-check")

    syn_eq = 100.0 * (1.0 + df["syn"]).cumprod()
    real_eq = 100.0 * (1.0 + df["real"]).cumprod()
    synthetic_cagr = _cagr(syn_eq)
    real_cagr = _cagr(real_eq)
    gap = synthetic_cagr - real_cagr
    corr = float(df["syn"].corr(df["real"]))
    return {
        "synthetic_cagr": synthetic_cagr,
        "real_cagr": real_cagr,
        "gap": gap,
        "corr": corr,
        "ok": bool(abs(gap) <= MAX_2X_GAP and corr >= MIN_2X_CORR),
    }


def files_sha1(deep_dir: Path = DEEP_DIR) -> str:
    """SHA-1 over the deep-history CSV files in deterministic filename order."""
    deep_dir = Path(deep_dir)
    h = hashlib.sha1()
    files = sorted(deep_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files in {deep_dir}")
    for path in files:
        h.update(path.name.encode("utf-8"))
        h.update(path.read_bytes())
    return h.hexdigest()


def snapshot(deep_dir: Path = DEEP_DIR, out_dir: Path = SNAPSHOT_DIR) -> Path:
    """Write deep-history panel.pkl (protocol 4) + version.json, reusing if files_sha1 matches."""
    deep_dir, out_dir = Path(deep_dir), Path(out_dir)
    sha1 = files_sha1(deep_dir)
    stamp, pkl = out_dir / "version.json", out_dir / "panel.pkl"
    if pkl.exists() and stamp.exists():
        meta = json.loads(stamp.read_text(encoding="utf-8"))
        if meta.get("files_sha1") == sha1 and meta.get("panel_version") == PANEL_VERSION:
            return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    panel = build_panel(deep_dir)
    with pkl.open("wb") as f:
        pickle.dump(panel, f, protocol=4)
    stamp.write_text(
        json.dumps(
            {
                "files_sha1": sha1,
                "panel_version": PANEL_VERSION,
                "cross_check": cross_check(deep_dir),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_dir


def drawdown_episodes(close: pd.Series, n: int = 5) -> list[dict]:
    """Return the n deepest non-overlapping high-water-mark drawdown episodes."""
    s = close.dropna()
    if len(s) < 2:
        return []

    episodes: list[dict] = []
    peak_val = float(s.iloc[0])
    peak_pos = 0
    in_dd = False
    trough_pos = 0
    depth = 0.0

    for pos in range(1, len(s)):
        val = float(s.iloc[pos])
        if val >= peak_val:
            if in_dd and depth < 0:
                episodes.append({
                    "peak_date": s.index[peak_pos],
                    "trough_date": s.index[trough_pos],
                    "recovery_date": s.index[pos],
                    "depth": depth,
                    "days_to_trough": trough_pos - peak_pos,
                    "days_to_recover": pos - trough_pos,
                })
            peak_val = val
            peak_pos = pos
            in_dd = False
            depth = 0.0
        else:
            dd = val / peak_val - 1.0
            if not in_dd or dd < depth:
                in_dd = True
                trough_pos = pos
                depth = dd

    if in_dd and depth < 0:
        episodes.append({
            "peak_date": s.index[peak_pos],
            "trough_date": s.index[trough_pos],
            "recovery_date": None,
            "depth": depth,
            "days_to_trough": trough_pos - peak_pos,
            "days_to_recover": None,
        })

    episodes.sort(key=lambda ep: ep["depth"])
    return episodes[:n]


_METRIC_KEYS = ("cagr", "max_drawdown", "sharpe_rf0", "turnover_one_way_per_year")


def run_deep(cls, panel: dict[str, pd.DataFrame]) -> dict:
    """Run a strategy class on 1962-2005 inside the sandbox, dropping unavailable ETFs to cash."""

    class _DeepWrapper(Strategy):
        name = getattr(cls, "name", "strategy")
        rebalance = getattr(cls, "rebalance", "monthly")

        def __init__(self):
            self._inner = cls()
            self.dropped_shares: list[float] = []

        def params(self) -> dict:
            return self._inner.params()

        def target_weights(self, data: PriceView) -> pd.Series:
            w = pd.Series(self._inner.target_weights(data), dtype=float).fillna(0.0)
            w = w[w != 0.0]
            if w.empty:
                self.dropped_shares.append(0.0)
                return w
            total = float(w.sum())
            row = data.close.loc[data.asof]
            available = [t for t in w.index if t in row.index and pd.notna(row[t])]
            kept = w.reindex(available).dropna()
            kept_sum = float(kept.sum())
            dropped = (total - kept_sum) / total if total > 0 else 0.0
            self.dropped_shares.append(max(0.0, dropped))
            return kept

    wrapped = _DeepWrapper()
    rule_res = run_backtest(wrapped, panel, *DEEP_PERIOD)
    bh_res = run_backtest(BuyHold(), panel, *DEEP_PERIOD)

    crashes = []
    for ep in drawdown_episodes(bh_res.equity, n=5):
        p, t = ep["peak_date"], ep["trough_date"]
        rule_ret = float(rule_res.equity.loc[t] / rule_res.equity.loc[p] - 1.0)
        crashes.append({
            "peak": str(p.date()),
            "trough": str(t.date()),
            "buy_hold": float(ep["depth"]),
            "rule": rule_ret,
        })

    return {
        "period": "1962-2005",
        "rule": {k: float(rule_res.metrics[k]) for k in _METRIC_KEYS},
        "buy_hold": {k: float(bh_res.metrics[k]) for k in _METRIC_KEYS},
        "dropped_weight": float(np.mean(wrapped.dropped_shares)) if wrapped.dropped_shares else 0.0,
        "crashes": crashes,
    }


def _crash_label(peak: str, trough: str) -> str:
    py, ty = peak[:4], trough[:4]
    return py if py == ty else f"{py}-{ty[2:]}"


def summary_line(deep: dict, cross_ok: bool | None) -> str:
    """Format a plain-English report-only summary of deep-history results."""
    rule = deep["rule"]
    bh = deep["buy_hold"]
    crashes = deep.get("crashes") or []
    crash_str = ", ".join(
        f"{_crash_label(c['peak'], c['trough'])} {c['rule']:+.0%} vs {c['buy_hold']:+.0%}"
        for c in crashes
    )
    dropped = deep.get("dropped_weight", 0.0)
    parts = [
        f"Deep history {deep.get('period', '1962-2005')} (report only): "
        f"rule CAGR {rule['cagr']:+.1%} vs buy-and-hold {bh['cagr']:+.1%}, "
        f"worst fall {rule['max_drawdown']:.0%} vs {bh['max_drawdown']:.0%}"
    ]
    if crash_str:
        parts.append(f"in the {len(crashes)} worst crashes: {crash_str}")
    parts.append(f"{dropped:.0%} of its weight was on ETFs that didn't exist yet (held as cash)")
    line = "; ".join(parts) + "."
    if cross_ok is False:
        line += " Dividend data unverified."
    return line
