"""
Features, walk-forward XGBoost model, trade selection, cost attachment, and
simulation for round 3 ("stocks in play").
"""

from __future__ import annotations

import gc
from typing import Any, Callable

import numpy as np
import pandas as pd
import xgboost

from deploy.fetch_in_play import compute_eligible
from research.intraday.engine import IntradayResult
from research.intraday.settings import (
    FEE_BPS,
    INITIAL_CASH,
    MAX_SLOTS,
    SLIPPAGE_BPS,
    SLOT_FRACTION,
)

TRADE_TOP = 20
TRAIN_TOP = 50
ENTRY_THRESHOLD = 0.0025
TARGET_CLIP = 0.10
MIN_TRAIN_MONTHS = 12
FALLBACK_HALF_SPREAD_BPS = 20.0

XGB_PARAMS: dict[str, Any] = dict(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=100,
    tree_method="hist",
    random_state=0,
    n_jobs=4,
)

VERSIONS: dict[str, str] = {
    "inplay_xgb_0936": "0936",
    "inplay_xgb_0952": "0952",
}

FEATURE_COLUMNS: list[str] = [
    "rvol",
    "rank",
    "gap",
    "or_ret",
    "or_range",
    "or_pos",
    "or_vwap_dist",
    "gap_atr",
    "range_atr",
    "ret_1",
    "ret_5",
    "ret_20",
    "dist_high_20",
    "vol_20",
    "log_dollar_vol",
    "log_price",
    "spy_gap",
    "spy_or_ret",
    "top_gap",
    "top_or_ret",
]

_ROW_META_COLS = ["date", "symbol"]          # rank is a feature
_ROW_OUTCOME_COLS = [
    "entry_0936",
    "entry_0952",
    "exit_price",
    "exit_kind",
    "target_0936",
    "target_0952",
]
_ROW_COLUMNS = _ROW_META_COLS + FEATURE_COLUMNS + _ROW_OUTCOME_COLS


def _norm_dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.tz_localize(None).dt.normalize()


def build_rows(
    daily: pd.DataFrame,
    opens: pd.DataFrame,
    top: pd.DataFrame,
    prices: pd.DataFrame,
    session_dates: pd.DatetimeIndex | list[pd.Timestamp],
) -> pd.DataFrame:
    """Build causal feature, entry, exit, and target rows for rank <= 50 on full trading days."""
    sess_idx = pd.DatetimeIndex(pd.to_datetime(list(session_dates))).tz_localize(None).normalize()
    sess_set = set(sess_idx)

    if top is None or top.empty or not sess_set:
        empty = pd.DataFrame(columns=_ROW_COLUMNS)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty

    top_w = top.copy()
    top_w["date"] = _norm_dates(top_w["date"])
    top_w = top_w.loc[(top_w["rank"] <= TRAIN_TOP) & top_w["date"].isin(sess_set)].copy()
    if top_w.empty:
        empty = pd.DataFrame(columns=_ROW_COLUMNS)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty

    daily = daily.loc[daily["symbol"].isin(set(top_w["symbol"]) | {"SPY"})]     # saves memory
    elig = compute_eligible(daily)
    d_sub = daily[["symbol", "date", "adj_open", "adj_high", "adj_close"]].copy()
    d_sub["date"] = _norm_dates(d_sub["date"])
    d_sub = d_sub.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    d_sub["seg"] = elig["seg"].to_numpy()
    del elig
    gc.collect()

    grp = d_sub.groupby(["symbol", "seg"], sort=False)
    prev_adj_close = grp["adj_close"].shift(1)
    next_adj_open = grp["adj_open"].shift(-1)

    d_sub["prev_adj_close"] = prev_adj_close
    d_sub["next_adj_open"] = next_adj_open
    d_sub["ret_1"] = prev_adj_close / grp["adj_close"].shift(2) - 1.0
    d_sub["ret_5"] = prev_adj_close / grp["adj_close"].shift(6) - 1.0
    d_sub["ret_20"] = prev_adj_close / grp["adj_close"].shift(21) - 1.0

    high_20 = (
        grp["adj_high"]
        .shift(1)
        .groupby([d_sub["symbol"], d_sub["seg"]], sort=False)
        .rolling(20, min_periods=20)
        .max()
        .reset_index(level=[0, 1], drop=True)
        .sort_index()
    )
    d_sub["dist_high_20"] = prev_adj_close / high_20 - 1.0

    daily_ret = d_sub["adj_close"] / prev_adj_close - 1.0
    d_sub["vol_20"] = (
        daily_ret.groupby([d_sub["symbol"], d_sub["seg"]], sort=False)
        .shift(1)
        .groupby([d_sub["symbol"], d_sub["seg"]], sort=False)
        .rolling(20, min_periods=20)
        .std()
        .reset_index(level=[0, 1], drop=True)
        .sort_index()
    )

    spy_daily = (
        d_sub.loc[d_sub["symbol"] == "SPY", ["date", "prev_adj_close"]]
        .rename(columns={"prev_adj_close": "spy_prev_close"})
        .drop_duplicates(subset=["date"], keep="last")
    )

    keep_syms = set(top_w["symbol"].astype(str).unique())
    d_feat = d_sub.loc[
        d_sub["symbol"].isin(keep_syms),
        ["symbol", "date", "prev_adj_close", "next_adj_open", "ret_1", "ret_5", "ret_20", "dist_high_20", "vol_20"],
    ].drop_duplicates(subset=["symbol", "date"], keep="last")
    del d_sub, daily_ret, high_20
    gc.collect()

    op = opens[["symbol", "date", "open", "high", "low", "close", "vwap"]].copy()
    op["date"] = _norm_dates(op["date"])
    op = op.drop_duplicates(subset=["symbol", "date"], keep="last")
    spy_open = op.loc[op["symbol"] == "SPY", ["date", "open", "close"]].rename(
        columns={"open": "spy_op_open", "close": "spy_op_close"}
    )

    pr = prices[["date", "symbol", "open_0936", "open_0952", "exit_open"]].copy()
    pr["date"] = _norm_dates(pr["date"])
    pr = pr.drop_duplicates(subset=["date", "symbol"], keep="last")

    df = top_w.merge(d_feat, on=["symbol", "date"], how="left")
    df = df.merge(op, on=["symbol", "date"], how="left")
    df = df.merge(spy_daily, on="date", how="left")
    df = df.merge(spy_open, on="date", how="left")
    df = df.merge(pr, on=["date", "symbol"], how="left")

    hl_diff = df["high"] - df["low"]
    adj_atr = df["atr"] / df["factor"]

    df["rvol"] = np.log(df["rvol"].where(df["rvol"] > 0))
    df["gap"] = df["open"] / df["prev_adj_close"] - 1.0
    df["or_ret"] = df["close"] / df["open"] - 1.0
    df["or_range"] = hl_diff / df["open"]
    df["or_pos"] = np.where(hl_diff == 0.0, 0.5, (df["close"] - df["low"]) / hl_diff)
    df["or_vwap_dist"] = np.where(df["vwap"] > 0, df["close"] / df["vwap"] - 1.0, np.nan)
    df["gap_atr"] = (df["open"] - df["prev_adj_close"]) / adj_atr
    df["range_atr"] = hl_diff / adj_atr
    df["log_dollar_vol"] = np.log((df["avg_volume"] * df["raw_open"]).where((df["avg_volume"] * df["raw_open"]) > 0))
    df["log_price"] = np.log(df["raw_open"].where(df["raw_open"] > 0))
    df["spy_gap"] = df["spy_op_open"] / df["spy_prev_close"] - 1.0
    df["spy_or_ret"] = df["spy_op_close"] / df["spy_op_open"] - 1.0
    df["top_gap"] = df.groupby("date", sort=False)["gap"].transform("mean")
    df["top_or_ret"] = df.groupby("date", sort=False)["or_ret"].transform("mean")

    for col in FEATURE_COLUMNS:
        df[col] = df[col].astype(np.float32)

    has_flat = np.isfinite(df["exit_open"])
    has_later = (~has_flat) & np.isfinite(df["next_adj_open"])
    exit_price = np.where(has_flat, df["exit_open"], np.where(has_later, df["next_adj_open"], 0.0))
    exit_kind = np.where(has_flat, "flat", np.where(has_later, "later_day", "total_loss"))

    entry_0936 = df["open_0936"].to_numpy(dtype=np.float64)
    entry_0952 = df["open_0952"].to_numpy(dtype=np.float64)

    df["entry_0936"] = entry_0936
    df["entry_0952"] = entry_0952
    df["exit_price"] = exit_price.astype(np.float64)
    df["exit_kind"] = exit_kind
    df["target_0936"] = np.where(
        np.isfinite(entry_0936) & (entry_0936 > 0), exit_price / entry_0936 - 1.0, np.nan
    )
    df["target_0952"] = np.where(
        np.isfinite(entry_0952) & (entry_0952 > 0), exit_price / entry_0952 - 1.0, np.nan
    )

    df = df.sort_values(["date", "rank", "symbol"], kind="mergesort").reset_index(drop=True)
    return df[_ROW_COLUMNS]


def walk_forward(
    rows: pd.DataFrame,
    target_col: str,
    first_month: str | pd.Timestamp,
    last_month: str | pd.Timestamp,
    params: dict[str, Any] = XGB_PARAMS,
    min_train_months: int = MIN_TRAIN_MONTHS,
    done: dict[str, pd.Series] | None = None,
    on_month: Callable[[dict[str, pd.Series]], None] | None = None,
) -> pd.Series:
    """Expanding-window monthly walk-forward XGBoost predictions with optional resume."""
    preds = pd.Series(np.nan, index=rows.index, dtype=float)
    if rows.empty:
        return preds

    cache = done if done is not None else {}
    m_start = pd.Timestamp(first_month).to_period("M").to_timestamp()
    m_end = pd.Timestamp(last_month).to_period("M").to_timestamp()
    months = pd.date_range(m_start, m_end, freq="MS")

    row_dates = pd.to_datetime(rows["date"])
    row_months = row_dates.dt.to_period("M").dt.to_timestamp()
    valid_target = np.isfinite(rows[target_col])

    for m in months:
        m_str = m.strftime("%Y-%m")
        if m_str in cache:
            cached_s = cache[m_str]
            preds.loc[cached_s.index] = cached_s.to_numpy(dtype=float)
            continue

        pred_mask = row_months == m
        if not bool(pred_mask.any()):
            continue

        train_mask = (row_dates < m) & valid_target
        if not bool(train_mask.any()):
            continue
        if int(row_months.loc[train_mask].nunique()) < min_train_months:
            continue

        X_train = rows.loc[train_mask, FEATURE_COLUMNS]
        y_train = rows.loc[train_mask, target_col].clip(-TARGET_CLIP, TARGET_CLIP)

        reg = xgboost.XGBRegressor(**params)
        reg.fit(X_train, y_train)
        month_preds = pd.Series(
            reg.predict(rows.loc[pred_mask, FEATURE_COLUMNS]),
            index=rows.index[pred_mask],
            dtype=float,
        )
        preds.loc[pred_mask] = month_preds
        cache[m_str] = month_preds
        if on_month is not None:
            on_month(cache)

    return preds


def pick(
    rows: pd.DataFrame,
    preds: pd.Series,
    entry_col: str = "entry_0936",
    threshold: float = ENTRY_THRESHOLD,
    max_slots: int = MAX_SLOTS,
    top_rank: int = TRADE_TOP,
) -> pd.DataFrame:
    """Select up to max_slots picks per day from rank <= 20 with pred > threshold."""
    del entry_col
    cols = ["date", "symbol", "pred"]
    if rows.empty:
        empty = pd.DataFrame(columns=cols)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty

    aligned = preds.reindex(rows.index)
    mask = (rows["rank"] <= top_rank) & np.isfinite(aligned) & (aligned > threshold)
    if not bool(mask.any()):
        empty = pd.DataFrame(columns=cols)
        empty["date"] = pd.to_datetime(empty["date"])
        return empty

    df = rows.loc[mask, ["date", "symbol"]].copy()
    df["pred"] = aligned.loc[mask].astype(float)
    df = df.sort_values(
        by=["date", "pred", "symbol"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    df = df.groupby("date", sort=False).head(max_slots).reset_index(drop=True)
    return df[cols]


def attach_costs(
    trades: pd.DataFrame,
    quotes: pd.DataFrame,
    entry_time: str,
) -> pd.DataFrame:
    """Attach measured half-spread and per-side entry/exit costs (bp) to picks."""
    out = trades.copy()
    if out.empty:
        for col in ("half_spread_bps", "entry_cost_bps", "exit_cost_bps"):
            out[col] = pd.Series(dtype=float)
        return out

    out["date"] = _norm_dates(out["date"])
    q = quotes.loc[quotes["entry_time"].astype(str) == str(entry_time), ["date", "symbol", "n_quotes", "median_half_spread_bps"]].copy()
    q["date"] = _norm_dates(q["date"])
    q = q.drop_duplicates(subset=["date", "symbol"], keep="last")

    merged = out.merge(q, on=["date", "symbol"], how="left")
    if merged["n_quotes"].isna().any():
        missing = merged.loc[merged["n_quotes"].isna(), ["date", "symbol"]].head(5).to_dict("records")
        raise ValueError(f"Missing quote rows for entry_time={entry_time}: {missing}")

    med = merged["median_half_spread_bps"].to_numpy(dtype=np.float64)
    nq = merged["n_quotes"].to_numpy(dtype=np.float64)
    half_spread = np.where((nq <= 0) | (~np.isfinite(med)), FALLBACK_HALF_SPREAD_BPS, med)

    merged["half_spread_bps"] = half_spread
    merged["entry_cost_bps"] = FEE_BPS + np.maximum(SLIPPAGE_BPS, half_spread)
    merged["exit_cost_bps"] = float(FEE_BPS + SLIPPAGE_BPS)
    return merged.drop(columns=["n_quotes", "median_half_spread_bps"])


def simulate(
    trades: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    cost_multiplier: float = 1.0,
    name: str = "",
    initial_cash: float = INITIAL_CASH,
) -> IntradayResult:
    """Simulate daily-compounding 25%-slot trades with per-trade measured costs."""
    sess = pd.DatetimeIndex(sessions, name="date").sort_values()
    sess_set = set(sess)

    df = trades.copy()
    if not df.empty:
        df["date"] = _norm_dates(df["date"])
        bad_dates = set(df["date"]) - sess_set
        if bad_dates:
            raise ValueError(f"Trade date(s) not in sessions: {sorted(bad_dates)[:5]}")
        counts = df.groupby("date").size()
        if (counts > MAX_SLOTS).any():
            bad = counts[counts > MAX_SLOTS]
            raise ValueError(f"Date(s) exceed MAX_SLOTS={MAX_SLOTS}: {bad.to_dict()}")
        df = df.loc[np.isfinite(df["entry_price"]) & (df["entry_price"] > 0)].copy()

    if df.empty:
        df["ret"] = pd.Series(dtype=float)
        daily_returns = pd.Series(0.0, index=sess, dtype=float)
        costs_bps = 0.0
    else:
        c_entry = df["entry_cost_bps"].to_numpy(dtype=np.float64) / 1e4 * cost_multiplier
        c_exit = df["exit_cost_bps"].to_numpy(dtype=np.float64) / 1e4 * cost_multiplier
        df["ret"] = df["exit_price"].to_numpy(dtype=np.float64) / df["entry_price"].to_numpy(dtype=np.float64) * (
            1.0 - c_exit
        ) / (1.0 + c_entry) - 1.0
        daily_sum = df.groupby("date")["ret"].sum()
        daily_returns = (SLOT_FRACTION * daily_sum).reindex(sess, fill_value=0.0)
        costs_bps = float((df["entry_cost_bps"].mean() + df["exit_cost_bps"].mean()) * 0.5 * cost_multiplier)

    daily_returns.index.name = "date"
    equity = initial_cash * (1.0 + daily_returns).cumprod()
    equity.index.name = "date"

    return IntradayResult(
        name=name,
        equity=equity,
        daily_returns=daily_returns,
        trades=df.reset_index(drop=True),
        costs_bps_per_side=costs_bps,
    )


def candidate_basket(
    rows: pd.DataFrame,
    entry_col: str,
    sessions: pd.DatetimeIndex,
    avg_invested: float,
    entry_cost_bps: float,
    exit_cost_bps: float,
) -> IntradayResult:
    """Equal-weight daily basket of rank <= 20 candidates with an entry, scaled to avg_invested."""
    sess = pd.DatetimeIndex(sessions, name="date").sort_values()
    if rows.empty or len(sess) == 0:
        daily_returns = pd.Series(0.0, index=sess, dtype=float)
    else:
        r_dates = _norm_dates(rows["date"])
        valid = (
            (rows["rank"] <= TRADE_TOP)
            & np.isfinite(rows[entry_col])
            & (rows[entry_col] > 0)
            & r_dates.isin(set(sess))
        )
        if not bool(valid.any()):
            daily_returns = pd.Series(0.0, index=sess, dtype=float)
        else:
            c_entry = entry_cost_bps / 1e4
            c_exit = exit_cost_bps / 1e4
            net_ret = (
                rows.loc[valid, "exit_price"].to_numpy(dtype=np.float64)
                / rows.loc[valid, entry_col].to_numpy(dtype=np.float64)
                * (1.0 - c_exit)
                / (1.0 + c_entry)
                - 1.0
            )
            mean_by_day = pd.Series(net_ret, index=r_dates.loc[valid]).groupby(level=0).mean()
            daily_returns = (float(avg_invested) * mean_by_day.reindex(sess, fill_value=0.0)).astype(float)

    daily_returns.index.name = "date"
    equity = INITIAL_CASH * (1.0 + daily_returns).cumprod()
    equity.index.name = "date"
    return IntradayResult(
        name="candidate_basket",
        equity=equity,
        daily_returns=daily_returns,
        trades=pd.DataFrame(columns=["date", "symbol", "ret"]),
        costs_bps_per_side=float(0.5 * (entry_cost_bps + exit_cost_bps)),
    )


def paid_data_cagr(
    result: IntradayResult,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    account: float = 5000.0,
    monthly_fee: float = 99.0,
) -> float:
    """CAGR after subtracting monthly_fee from account on the first session of each month."""
    s_ts = pd.Timestamp(start)
    e_ts = pd.Timestamp(end)
    daily = result.daily_returns
    daily = daily.loc[(daily.index >= s_ts) & (daily.index <= e_ts)]

    eq = float(account)
    prev_ym: tuple[int, int] | None = None
    for dt, r in daily.items():
        ym = (dt.year, dt.month)
        if ym != prev_ym:
            eq -= monthly_fee
            prev_ym = ym
            if eq <= 0.0:
                return -1.0
        eq *= 1.0 + float(r)
        if eq <= 0.0:
            return -1.0

    years = (e_ts - s_ts).days / 365.25
    if years <= 0.0:
        return float("nan")
    return float((eq / account) ** (1.0 / years) - 1.0)


def prediction_groups(
    rows: pd.DataFrame,
    preds: pd.Series,
    target_col: str,
    n_days: int = 10,
) -> dict[str, Any]:
    """Mean target for top 1%, top 10%, bottom 10%, all rank<=20 rows, plus top-10% day clustering."""
    if rows.empty:
        return {
            "top_1pct_mean": float("nan"),
            "top_10pct_mean": float("nan"),
            "bottom_10pct_mean": float("nan"),
            "all_mean": float("nan"),
            "top_10pct_busiest10_share": float("nan"),
            "top_10pct_days": 0,
            "all_count": 0,
        }

    aligned = preds.reindex(rows.index)
    valid = (rows["rank"] <= TRADE_TOP) & np.isfinite(aligned) & np.isfinite(rows[target_col])
    if not bool(valid.any()):
        return {
            "top_1pct_mean": float("nan"),
            "top_10pct_mean": float("nan"),
            "bottom_10pct_mean": float("nan"),
            "all_mean": float("nan"),
            "top_10pct_busiest10_share": float("nan"),
            "top_10pct_days": 0,
            "all_count": 0,
        }

    p = aligned.loc[valid].to_numpy(dtype=np.float64)
    y = rows.loc[valid, target_col].to_numpy(dtype=np.float64)
    d = rows.loc[valid, "date"]

    q99 = float(np.quantile(p, 0.99))
    q90 = float(np.quantile(p, 0.90))
    q10 = float(np.quantile(p, 0.10))

    m_top1 = p >= q99
    m_top10 = p >= q90
    m_bot10 = p <= q10

    day_counts = d.loc[m_top10].value_counts()
    busiest_share = float(day_counts.iloc[:n_days].sum() / day_counts.sum()) if len(day_counts) else float("nan")

    return {
        "top_1pct_mean": float(np.mean(y[m_top1])),
        "top_10pct_mean": float(np.mean(y[m_top10])),
        "bottom_10pct_mean": float(np.mean(y[m_bot10])),
        "all_mean": float(np.mean(y)),
        "top_10pct_busiest10_share": busiest_share,
        "top_10pct_days": int(len(day_counts)),
        "all_count": int(len(y)),
    }


def without_best(
    trades: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    n: int = 10,
    cost_multiplier: float = 1.0,
    name: str = "",
) -> IntradayResult:
    """Simulate with the n highest-net-return trades' net return set to 0."""
    res = simulate(trades, sessions, cost_multiplier=cost_multiplier, name=name)
    if res.trades.empty or n <= 0:
        return res

    t = res.trades.copy()
    best_idx = t["ret"].nlargest(min(n, len(t))).index
    t.loc[best_idx, "ret"] = 0.0

    sess = pd.DatetimeIndex(sessions, name="date").sort_values()
    daily_sum = t.groupby("date")["ret"].sum()
    daily_returns = (SLOT_FRACTION * daily_sum).reindex(sess, fill_value=0.0)
    daily_returns.index.name = "date"
    equity = INITIAL_CASH * (1.0 + daily_returns).cumprod()
    equity.index.name = "date"

    return IntradayResult(
        name=name,
        equity=equity,
        daily_returns=daily_returns,
        trades=t,
        costs_bps_per_side=res.costs_bps_per_side,
    )
