"""Unit tests for research.intraday.features and research.intraday.model (synthetic data only)."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import pandas as pd
import xgboost

from research.intraday.engine import session_days, simulate
from research.intraday.features import (
    DECISION_MINUTES,
    FEATURE_COLUMNS,
    MARKET_FEATURE_COLUMNS,
    OWN_FEATURES,
    REL_VOL_MIN_DAYS,
    add_market_features,
    build_rows,
)
from research.intraday.model import (
    bucket_returns,
    rank_ic_by_month,
    select_trades,
    walk_forward,
)
from research.intraday.settings import MAX_SLOTS

_NY_TZ = "America/New_York"


def _make_day_bars(
    date_str: str,
    minutes: list[int],
    opens: list[float] | np.ndarray,
    highs: list[float] | np.ndarray,
    lows: list[float] | np.ndarray,
    closes: list[float] | np.ndarray,
    volumes: list[float] | np.ndarray,
    vwaps: list[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    base = pd.Timestamp(date_str)
    idx = pd.DatetimeIndex(
        [(base + pd.Timedelta(minutes=int(m))).tz_localize(_NY_TZ) for m in minutes]
    )
    if vwaps is None:
        vwaps = [np.nan] * len(minutes)
    return pd.DataFrame(
        {
            "open": np.asarray(opens, dtype=float),
            "high": np.asarray(highs, dtype=float),
            "low": np.asarray(lows, dtype=float),
            "close": np.asarray(closes, dtype=float),
            "volume": np.asarray(volumes, dtype=float),
            "vwap": np.asarray(vwaps, dtype=float),
            "trade_count": np.full(len(minutes), 10, dtype=int),
        },
        index=idx,
    )


def _make_synthetic_bars(
    dates: list[str],
    seed: int = 0,
    early_close_date: str | None = None,
    drop_minutes: set[int] | None = None,
    start_price: float = 100.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames: list[pd.DataFrame] = []
    price = start_price
    drop = drop_minutes or set()

    for d in dates:
        last_min = 779 if d == early_close_date else 959  # 12:59 vs 15:59
        mins = [m for m in range(570, last_min + 1) if m not in drop]
        n = len(mins)
        rets = rng.normal(0.0, 0.001, size=n)
        closes = price * np.cumprod(1.0 + rets)
        opens = np.concatenate(([price], closes[:-1]))
        spread = np.abs(rng.normal(0.0, 0.0005, size=n)) * closes
        highs = np.maximum(opens, closes) + spread
        lows = np.minimum(opens, closes) - spread
        vols = rng.integers(100, 1000, size=n).astype(float)
        vwaps = (highs + lows + closes) / 3.0
        frames.append(_make_day_bars(d, mins, opens, highs, lows, closes, vols, vwaps))
        price = float(closes[-1]) * (1.0 + float(rng.normal(0.0, 0.002)))

    return pd.concat(frames).sort_index()


class TestIntradayFeatures(unittest.TestCase):
    def test_causality_contract(self) -> None:
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2022-01-03", periods=10)]
        spy_bars = _make_synthetic_bars(dates, seed=1, early_close_date=dates[4])
        sym_bars = _make_synthetic_bars(
            dates, seed=2, early_close_date=dates[4], drop_minutes={580, 700}
        )
        calendar = session_days(spy_bars)
        full_rows = build_rows("AAPL", sym_bars, calendar)

        check_pairs = [
            (pd.Timestamp(dates[0]), DECISION_MINUTES[0]),
            (pd.Timestamp(dates[2]), DECISION_MINUTES[5]),
            (pd.Timestamp(dates[7]), DECISION_MINUTES[-1]),
        ]
        ny_idx = sym_bars.index.tz_convert(_NY_TZ)
        bar_dates = ny_idx.tz_localize(None).normalize()
        bar_mins = ny_idx.hour * 60 + ny_idx.minute

        for day_d, t_min in check_pairs:
            keep = (bar_dates < day_d) | ((bar_dates == day_d) & (bar_mins < t_min))
            trunc_rows = build_rows("AAPL", sym_bars.loc[keep], calendar)

            full_row = full_rows[
                (full_rows["date"] == day_d) & (full_rows["decision_minute"] == t_min)
            ]
            trunc_row = trunc_rows[
                (trunc_rows["date"] == day_d) & (trunc_rows["decision_minute"] == t_min)
            ]
            self.assertEqual(len(full_row), 1)
            self.assertEqual(len(trunc_row), 1)
            np.testing.assert_array_equal(
                full_row[OWN_FEATURES].to_numpy(),
                trunc_row[OWN_FEATURES].to_numpy(),
            )

    def test_hand_case(self) -> None:
        d0 = "2022-01-03"
        d1 = "2022-01-04"
        day0 = _make_day_bars(
            d0,
            [570, 955, 959],
            [99.0, 100.0, 100.0],
            [101.0, 101.0, 101.0],
            [98.0, 99.0, 99.0],
            [100.0, 100.0, 100.0],
            [100.0, 100.0, 100.0],
            [100.0, 100.0, 100.0],
        )
        day1 = _make_day_bars(
            d1,
            [570, 584, 594, 599, 600, 955],
            [102.0, 104.0, 106.0, 108.0, 109.0, 111.0],
            [103.0, 105.0, 107.0, 110.0, 110.0, 112.0],
            [101.0, 103.0, 105.0, 107.0, 108.0, 110.0],
            [102.0, 104.0, 106.0, 108.0, 109.0, 111.0],
            [100.0, 200.0, 300.0, 400.0, 100.0, 100.0],
            [102.0, 104.0, 106.0, 108.0, 109.0, 111.0],
        )
        bars = pd.concat([day0, day1]).sort_index()
        cal = session_days(bars)
        rows = build_rows("TEST", bars, cal, decision_minutes=(600,))
        r = rows[rows["date"] == pd.Timestamp(d1)].iloc[0]

        self.assertAlmostEqual(float(r["r_5"]), 108.0 / 106.0 - 1.0, places=5)
        self.assertAlmostEqual(float(r["r_15"]), 108.0 / 104.0 - 1.0, places=5)
        self.assertAlmostEqual(float(r["r_open"]), 108.0 / 102.0 - 1.0, places=5)
        self.assertAlmostEqual(float(r["gap"]), 102.0 / 100.0 - 1.0, places=5)
        self.assertAlmostEqual(float(r["vwap_dist"]), 108.0 / 106.0 - 1.0, places=5)
        self.assertAlmostEqual(float(r["range_pos"]), 7.0 / 9.0, places=5)
        self.assertAlmostEqual(float(r["minutes_since_open"]), 30.0, places=5)
        self.assertAlmostEqual(float(r["entry_price"]), 109.0, places=6)
        self.assertAlmostEqual(float(r["exit_price"]), 111.0, places=6)
        self.assertAlmostEqual(float(r["target"]), 111.0 / 109.0 - 1.0, places=6)

    def test_missing_bar_at_t_and_after_flat(self) -> None:
        d0 = "2022-01-03"
        # 10:00 (600) missing -> fills at 10:01 (601).
        # No bars in [900, 955) -> T=900 would fill at 15:55 (955), so yields no row.
        bars = _make_day_bars(
            d0,
            [570, 599, 601, 955],
            [100.0, 100.0, 101.5, 103.0],
            [101.0, 101.0, 102.0, 104.0],
            [99.0, 99.0, 101.0, 102.0],
            [100.0, 100.0, 101.5, 103.0],
            [100.0, 100.0, 100.0, 100.0],
        )
        cal = session_days(bars)
        rows = build_rows("TEST", bars, cal, decision_minutes=(600, 900))
        self.assertEqual(len(rows), 1)
        self.assertEqual(int(rows.iloc[0]["decision_minute"]), 600)
        self.assertAlmostEqual(float(rows.iloc[0]["entry_price"]), 101.5, places=6)

    def test_rel_vol_and_vol_20d_history_and_causality(self) -> None:
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2022-01-03", periods=8)]
        bars = _make_synthetic_bars(dates, seed=10)
        cal = session_days(bars)
        rows = build_rows("TEST", bars, cal, decision_minutes=(600,))

        # First REL_VOL_MIN_DAYS (5) days have NaN rel_vol; day index 5 onwards are finite.
        for i in range(REL_VOL_MIN_DAYS):
            self.assertTrue(np.isnan(rows.iloc[i]["rel_vol"]))
        for i in range(REL_VOL_MIN_DAYS, len(rows)):
            self.assertTrue(np.isfinite(rows.iloc[i]["rel_vol"]))

        # First 6 days (0..5) have < 5 prior close-to-close returns, so vol_20d is NaN; day 6+ finite.
        for i in range(6):
            self.assertTrue(np.isnan(rows.iloc[i]["vol_20d"]))
        for i in range(6, len(rows)):
            self.assertTrue(np.isfinite(rows.iloc[i]["vol_20d"]))

        # Changing today's later volume (>= 600) does not change today's rel_vol.
        last_day = pd.Timestamp(dates[-1])
        ny_idx = bars.index.tz_convert(_NY_TZ)
        b_dates = ny_idx.tz_localize(None).normalize()
        b_mins = ny_idx.hour * 60 + ny_idx.minute

        bars_later = bars.copy()
        bars_later.loc[(b_dates == last_day) & (b_mins >= 600), "volume"] *= 10.0
        rows_later = build_rows("TEST", bars_later, cal, decision_minutes=(600,))
        self.assertAlmostEqual(
            float(rows.iloc[-1]["rel_vol"]),
            float(rows_later.iloc[-1]["rel_vol"]),
            places=6,
        )

        # Changing a previous day's volume before 600 DOES change today's rel_vol.
        prev_day = pd.Timestamp(dates[-2])
        bars_prev = bars.copy()
        bars_prev.loc[(b_dates == prev_day) & (b_mins < 600), "volume"] *= 5.0
        rows_prev = build_rows("TEST", bars_prev, cal, decision_minutes=(600,))
        self.assertNotAlmostEqual(
            float(rows.iloc[-1]["rel_vol"]),
            float(rows_prev.iloc[-1]["rel_vol"]),
            places=4,
        )

    def test_early_close_skipped_and_used_for_next_gap(self) -> None:
        d0, d1_early, d2 = "2022-01-03", "2022-01-04", "2022-01-05"
        b0 = _make_day_bars(
            d0, [570, 955, 959], [100.0, 100.0, 100.0], [101.0] * 3, [99.0] * 3, [100.0] * 3, [100.0] * 3
        )
        # Early close at 12:59 (779) with last close = 110.0
        b1 = _make_day_bars(
            d1_early, [570, 779], [102.0, 109.0], [111.0, 111.0], [101.0, 108.0], [105.0, 110.0], [100.0, 100.0]
        )
        # Next day opens at 115.5 -> gap = 115.5 / 110.0 - 1 = 0.05
        b2 = _make_day_bars(
            d2, [570, 599, 600, 955], [115.5, 116.0, 116.0, 117.0], [118.0] * 4, [114.0] * 4, [116.0] * 4, [100.0] * 4
        )
        bars = pd.concat([b0, b1, b2]).sort_index()
        cal = session_days(bars)
        rows = build_rows("TEST", bars, cal, decision_minutes=(600,))

        self.assertNotIn(pd.Timestamp(d1_early), set(rows["date"]))
        r_d2 = rows[rows["date"] == pd.Timestamp(d2)].iloc[0]
        self.assertAlmostEqual(float(r_d2["gap"]), 115.5 / 110.0 - 1.0, places=5)

    def test_add_market_features(self) -> None:
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2022-01-03", periods=3)]
        spy_bars = _make_synthetic_bars(dates, seed=11)
        aapl_bars = _make_synthetic_bars(dates, seed=12)
        cal = session_days(spy_bars)

        spy_rows = build_rows("SPY", spy_bars, cal)
        aapl_rows = build_rows("AAPL", aapl_bars, cal)

        joined = add_market_features(aapl_rows, {"SPY": spy_rows})
        for col in FEATURE_COLUMNS:
            self.assertIn(col, joined.columns)
            self.assertEqual(joined[col].dtype, np.float32)

        # SPY features populated; QQQ missing -> all NaN
        self.assertTrue(joined["spy_r_15"].notna().any())
        self.assertTrue(joined["qqq_r_15"].isna().all())
        for col in MARKET_FEATURE_COLUMNS:
            if col.startswith("qqq_"):
                self.assertTrue(joined[col].isna().all())


class TestIntradayModel(unittest.TestCase):
    def _build_synthetic_panel(self, n_months: int = 16, seed: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range("2021-01-04", periods=n_months * 21)
        records: list[dict] = []
        for sym in ("AAPL", "MSFT"):
            for d in dates:
                for t_min in (600, 630, 660):
                    r5 = float(rng.normal(0.0, 0.01))
                    feats = {col: float(rng.normal(0.0, 0.01)) for col in FEATURE_COLUMNS}
                    feats["r_5"] = r5
                    feats["minutes_since_open"] = float(t_min - 570)
                    target = 0.01 * np.sign(r5) + float(rng.normal(0.0, 0.001))
                    entry_t = (d + pd.Timedelta(minutes=t_min)).tz_localize(_NY_TZ)
                    exit_t = (d + pd.Timedelta(minutes=955)).tz_localize(_NY_TZ)
                    row = {
                        "date": d,
                        "symbol": sym,
                        "decision_minute": t_min,
                        "entry_time": entry_t,
                        "entry_price": 100.0,
                        "exit_time": exit_t,
                        "exit_price": 100.0 * (1.0 + target),
                        "exit_reason": "forced",
                        "target": target,
                    }
                    row.update(feats)
                    records.append(row)
        df = pd.DataFrame(records)
        for col in FEATURE_COLUMNS:
            df[col] = df[col].astype(np.float32)
        return df

    def test_walk_forward_window_and_no_leakage(self) -> None:
        rows = self._build_synthetic_panel(n_months=16, seed=7)
        small_params = dict(
            n_estimators=10,
            max_depth=3,
            learning_rate=0.1,
            tree_method="hist",
            random_state=0,
            n_jobs=1,
        )
        fit_max_dates: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        real_xgb = xgboost.XGBRegressor

        class RecordingXGB:
            def __init__(self, **kwargs):
                self._inner = real_xgb(**kwargs)

            def fit(self, X, y):
                train_dates = pd.to_datetime(rows.loc[X.index, "date"])
                fit_max_dates.append((train_dates.min(), train_dates.max()))
                return self._inner.fit(X, y)

            def predict(self, X):
                return self._inner.predict(X)

        first_m = "2021-01"
        last_m = pd.to_datetime(rows["date"]).max().strftime("%Y-%m")
        with mock.patch("research.intraday.model.xgboost.XGBRegressor", side_effect=RecordingXGB):
            preds = walk_forward(rows, FEATURE_COLUMNS, first_m, last_m, params=small_params)

        row_months = pd.to_datetime(rows["date"]).dt.to_period("M").dt.to_timestamp()
        unique_months = sorted(row_months.unique())
        # First 12 months must be NaN
        for m in unique_months[:12]:
            self.assertTrue(preds.loc[row_months == m].isna().all())
        # Subsequent months must be predicted
        for m in unique_months[12:]:
            self.assertTrue(preds.loc[row_months == m].notna().all())

        # Each fit's max training date must be strictly before the predicted month
        self.assertEqual(len(fit_max_dates), len(unique_months) - 12)
        for (_, max_d), pred_m in zip(fit_max_dates, unique_months[12:]):
            self.assertLess(max_d, pred_m)

    def test_walk_forward_learns_planted_signal(self) -> None:
        rows = self._build_synthetic_panel(n_months=16, seed=123)
        small_params = dict(
            n_estimators=20,
            max_depth=3,
            learning_rate=0.1,
            tree_method="hist",
            random_state=0,
            n_jobs=1,
        )
        last_m = pd.to_datetime(rows["date"]).max().strftime("%Y-%m")
        preds = walk_forward(rows, FEATURE_COLUMNS, "2022-01", last_m, params=small_params)
        ic = rank_ic_by_month(rows, preds)
        self.assertGreater(len(ic), 0)
        self.assertGreater(float(ic.mean()), 0.5)

    def test_select_trades_and_simulate(self) -> None:
        d1 = pd.Timestamp("2022-02-01")
        d2 = pd.Timestamp("2022-02-02")
        sessions = pd.DatetimeIndex([d1, d2], name="date")

        rows_data = [
            # d1: AAPL qualifies twice (600 and 630) -> keep 600
            ("AAPL", d1, 600, 0.0040),
            ("AAPL", d1, 630, 0.0090),
            # d1: MSFT, NVDA, AMZN, GOOG, META at 600 and 630
            ("MSFT", d1, 600, 0.0050),
            ("NVDA", d1, 600, 0.0030),
            ("AMZN", d1, 630, 0.0080),
            ("GOOG", d1, 630, 0.0060),
            # Below threshold -> excluded
            ("META", d1, 600, 0.0010),
            # d2: 1 trade
            ("AAPL", d2, 660, 0.0035),
        ]
        records = []
        for sym, d, t_min, p in rows_data:
            records.append(
                {
                    "date": d,
                    "symbol": sym,
                    "decision_minute": t_min,
                    "entry_time": (d + pd.Timedelta(minutes=t_min)).tz_localize(_NY_TZ),
                    "entry_price": 100.0,
                    "exit_time": (d + pd.Timedelta(minutes=955)).tz_localize(_NY_TZ),
                    "exit_price": 101.0,
                    "exit_reason": "forced",
                    "target": 0.01,
                    "_pred": p,
                }
            )
        rows = pd.DataFrame(records)
        preds = rows.pop("_pred")

        selected = select_trades(rows, preds)
        d1_trades = selected[selected["date"] == d1]
        self.assertEqual(len(d1_trades), MAX_SLOTS)
        # Earliest decision_minute (600) first: MSFT (0.005), AAPL (0.004), NVDA (0.003), then 630: AMZN (0.008)
        self.assertEqual(list(d1_trades["symbol"]), ["MSFT", "AAPL", "NVDA", "AMZN"])
        self.assertEqual(list(d1_trades["decision_minute"]), [600, 600, 600, 630])

        res = simulate(selected, sessions, name="test_xgb")
        self.assertEqual(len(res.trades), 5)

    def test_bucket_returns_hand_case(self) -> None:
        # 100 rows with preds 0..99 and target = pred / 1000
        n = 100
        rows = pd.DataFrame({"target": np.arange(n, dtype=float) / 1000.0})
        preds = pd.Series(np.arange(n, dtype=float))
        out = bucket_returns(rows, preds)

        self.assertEqual(out["all_count"], 100)
        self.assertEqual(out["top_1pct_count"], 1)
        self.assertEqual(out["top_10pct_count"], 10)
        self.assertEqual(out["bottom_10pct_count"], 10)
        self.assertAlmostEqual(out["top_1pct_mean"], 0.099, places=6)
        self.assertAlmostEqual(out["top_10pct_mean"], np.mean(np.arange(90, 100) / 1000.0), places=6)
        self.assertAlmostEqual(out["bottom_10pct_mean"], np.mean(np.arange(0, 10) / 1000.0), places=6)
        self.assertAlmostEqual(out["all_mean"], np.mean(np.arange(0, 100) / 1000.0), places=6)


if __name__ == "__main__":
    unittest.main()
