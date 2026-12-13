"""Synthetic unit tests for round 4 cost-aware stocks-in-play model and runner."""

from __future__ import annotations

import contextlib
import hashlib
import io
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from research import run_in_play_r4 as runner
from research.intraday import in_play as IP
from research.intraday import in_play_r4 as R4

SMALL_XGB = dict(
    n_estimators=10,
    max_depth=2,
    learning_rate=0.1,
    subsample=1.0,
    colsample_bytree=1.0,
    min_child_weight=1,
    tree_method="hist",
    random_state=0,
    n_jobs=1,
)


def _make_r3_rows(
    months: pd.PeriodIndex,
    per_month: int = 20,
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    for m in months:
        for k in range(per_month):
            records.append(
                {
                    "date": m.to_timestamp() + pd.Timedelta(days=k % 20),
                    "symbol": f"S{k}",
                    "rank": (k % 20) + 1,
                    **{c: float(rng.normal()) for c in IP.FEATURE_COLUMNS if c != "rank"},
                    "entry_0936": 100.0,
                    "entry_0952": 100.0,
                    "exit_price": 101.0,
                    "exit_kind": "flat",
                    "target_0936": 0.01,
                    "target_0952": 0.01,
                }
            )
    return pd.DataFrame(records)


class TestInPlayR4(unittest.TestCase):
    def test_a_add_spread_features(self):
        d = pd.Timestamp("2020-05-01")
        rows = pd.DataFrame(
            [
                {"date": d, "symbol": "AAA", "rank": 1},
                {"date": d, "symbol": "ZEROQ", "rank": 20},
                {"date": d, "symbol": "NANMED", "rank": 5},
                {"date": d, "symbol": "OUT", "rank": 21},
            ],
            index=[10, 20, 30, 40],
        )
        quotes = pd.DataFrame(
            [
                {"date": d, "symbol": "AAA", "entry_time": "09:36", "n_quotes": 15, "median_half_spread_bps": 4.5},
                {"date": d, "symbol": "AAA", "entry_time": "09:52", "n_quotes": 99, "median_half_spread_bps": 99.0},
                {"date": d, "symbol": "ZEROQ", "entry_time": "09:36", "n_quotes": 0, "median_half_spread_bps": 8.0},
                {"date": d, "symbol": "NANMED", "entry_time": "09:36", "n_quotes": 3, "median_half_spread_bps": np.nan},
            ]
        )

        out = R4.add_spread_features(rows, quotes)
        self.assertEqual(list(out.index), [10, 20, 30])
        self.assertEqual(list(out["symbol"]), ["AAA", "ZEROQ", "NANMED"])
        self.assertAlmostEqual(float(out.loc[10, "half_spread_0936"]), 4.5)
        self.assertAlmostEqual(float(out.loc[10, "log_quotes_0936"]), math.log1p(15))
        self.assertTrue(np.isnan(out.loc[20, "half_spread_0936"]))
        self.assertAlmostEqual(float(out.loc[20, "log_quotes_0936"]), 0.0)
        self.assertTrue(np.isnan(out.loc[30, "half_spread_0936"]))
        self.assertAlmostEqual(float(out.loc[30, "log_quotes_0936"]), math.log1p(3))

        # Only 09:52 quote (no 09:36 quote) for a rank <= 20 row must raise ValueError
        bad_rows = pd.DataFrame([{"date": d, "symbol": "ONLY0952", "rank": 1}])
        bad_quotes = pd.DataFrame(
            [{"date": d, "symbol": "ONLY0952", "entry_time": "09:52", "n_quotes": 10, "median_half_spread_bps": 5.0}]
        )
        with self.assertRaises(ValueError):
            R4.add_spread_features(bad_rows, bad_quotes)

    def test_b_add_net_target_by_hand(self):
        rows = pd.DataFrame(
            [
                {"half_spread_0936": 3.0, "entry_0952": 100.0, "exit_price": 102.0},
                {"half_spread_0936": 12.0, "entry_0952": 100.0, "exit_price": 102.0},
                {"half_spread_0936": np.nan, "entry_0952": 100.0, "exit_price": 102.0},
                {"half_spread_0936": 3.0, "entry_0952": np.nan, "exit_price": 102.0},
                {"half_spread_0936": 3.0, "entry_0952": 50.0, "exit_price": 0.0},
            ]
        )
        out = R4.add_net_target(rows)

        self.assertAlmostEqual(float(out.loc[0, "train_entry_cost_bps"]), 6.0)
        self.assertAlmostEqual(float(out.loc[1, "train_entry_cost_bps"]), 13.0)
        self.assertAlmostEqual(float(out.loc[2, "train_entry_cost_bps"]), 21.0)

        exp_0 = 102.0 / 100.0 * (1.0 - 6.0 / 1e4) / (1.0 + 6.0 / 1e4) - 1.0
        exp_1 = 102.0 / 100.0 * (1.0 - 6.0 / 1e4) / (1.0 + 13.0 / 1e4) - 1.0
        exp_2 = 102.0 / 100.0 * (1.0 - 6.0 / 1e4) / (1.0 + 21.0 / 1e4) - 1.0

        self.assertAlmostEqual(float(out.loc[0, R4.TARGET_COL]), exp_0, places=10)
        self.assertAlmostEqual(float(out.loc[1, R4.TARGET_COL]), exp_1, places=10)
        self.assertAlmostEqual(float(out.loc[2, R4.TARGET_COL]), exp_2, places=10)
        self.assertTrue(np.isnan(out.loc[3, R4.TARGET_COL]))
        self.assertAlmostEqual(float(out.loc[4, R4.TARGET_COL]), -1.0, places=10)

    def test_c_walk_forward_causality_min_months_and_resume(self):
        months = pd.period_range("2016-01", "2017-03", freq="M")
        rows = _make_r3_rows(months, per_month=10, seed=11)
        rng = np.random.default_rng(11)
        rows["half_spread_0936"] = rng.uniform(2.0, 15.0, size=len(rows))
        rows["log_quotes_0936"] = np.log1p(rng.integers(1, 50, size=len(rows)))
        rows[R4.TARGET_COL] = 0.01 - 0.001 * rows["half_spread_0936"] + rng.normal(0, 0.002, size=len(rows))

        with mock.patch.object(IP, "XGB_PARAMS", SMALL_XGB):
            preds_full = R4.walk_forward(rows, "2016-06", "2017-03", min_train_months=12)

            # No predictions before 12 training months (2016-06..2016-12 must all be NaN)
            pre = rows["date"] < "2017-01-01"
            self.assertTrue(preds_full.loc[pre].isna().all())
            self.assertTrue(np.isfinite(preds_full.loc[~pre]).all())

            # Perturb 2017-02 and 2017-03 targets -> 2017-01 and 2017-02 predictions must be identical
            rows_pert = rows.copy()
            rows_pert.loc[rows_pert["date"] >= "2017-02-01", R4.TARGET_COL] = -0.09
            preds_pert = R4.walk_forward(rows_pert, "2017-01", "2017-02", min_train_months=12)
            m_12 = (rows["date"] >= "2017-01-01") & (rows["date"] < "2017-03-01")
            pd.testing.assert_series_equal(preds_full.loc[m_12], preds_pert.loc[m_12])

            # Resume from done
            done: dict[str, pd.Series] = {}
            R4.walk_forward(rows, "2017-01", "2017-02", min_train_months=12, done=done)
            self.assertEqual(sorted(done.keys()), ["2017-01", "2017-02"])
            preds_resumed = R4.walk_forward(rows, "2017-01", "2017-03", min_train_months=12, done=done)
            pd.testing.assert_series_equal(preds_full, preds_resumed)

    def test_d_planted_spread_signal_learned(self):
        months = pd.period_range("2016-01", "2017-01", freq="M")
        rows = _make_r3_rows(months, per_month=40, seed=42)
        rng = np.random.default_rng(42)
        hs = rng.uniform(1.0, 30.0, size=len(rows))
        rows["half_spread_0936"] = hs
        rows["log_quotes_0936"] = np.log1p(rng.integers(5, 50, size=len(rows)))
        rows[R4.TARGET_COL] = 0.02 - 0.002 * hs + rng.normal(0, 0.001, size=len(rows))

        preds = R4.walk_forward(rows, "2017-01", "2017-01", params=SMALL_XGB, min_train_months=12)
        m_jan = rows["date"].dt.to_period("M") == "2017-01"
        corr = spearmanr(preds.loc[m_jan], rows.loc[m_jan, R4.TARGET_COL]).statistic
        self.assertGreater(float(corr), 0.5)

    def test_e_pick_threshold_and_slot_cap(self):
        d = pd.Timestamp("2020-05-01")
        rows = pd.DataFrame(
            [
                {"date": d, "symbol": "BELOW", "rank": 1},
                {"date": d, "symbol": "ABOVE_1", "rank": 2},
                {"date": d, "symbol": "ABOVE_2", "rank": 3},
                {"date": d, "symbol": "ABOVE_3", "rank": 4},
                {"date": d, "symbol": "ABOVE_4", "rank": 5},
                {"date": d, "symbol": "ABOVE_5", "rank": 6},
                {"date": d, "symbol": "OUT_RANK", "rank": 21},
            ]
        )
        preds = pd.Series([0.0004, 0.0006, 0.0020, 0.0015, 0.0010, 0.0008, 0.0500], index=rows.index)
        picked = R4.pick(rows, preds)
        self.assertEqual(list(picked["symbol"]), ["ABOVE_2", "ABOVE_3", "ABOVE_4", "ABOVE_5"])
        self.assertNotIn("BELOW", set(picked["symbol"]))
        self.assertNotIn("ABOVE_1", set(picked["symbol"]))
        self.assertNotIn("OUT_RANK", set(picked["symbol"]))

    def test_f_run_picks_no_pct_no_scoring_and_writes_picks_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_dir = tmp_dir / "data"
            cache_dir = tmp_dir / "cache"
            data_dir.mkdir(parents=True)

            months = pd.period_range("2016-01", "2017-01", freq="M")
            rows = _make_r3_rows(months, per_month=15, seed=99)
            rows["exit_price"] = 105.0
            rows["target_0952"] = 0.05

            cal_dates = pd.DatetimeIndex(sorted(rows["date"].unique()), name="date")
            cal = pd.DataFrame({"early_close": False}, index=cal_dates)

            rows_file = tmp_dir / "rows.pkl"
            pd.to_pickle((rows, cal), rows_file)

            quotes = pd.DataFrame(
                {
                    "date": rows["date"],
                    "symbol": rows["symbol"],
                    "entry_time": "09:36",
                    "n_quotes": 20,
                    "median_half_spread_bps": 4.0,
                }
            )
            quotes.to_csv(data_dir / "quotes.csv", index=False)

            def forbid(*args, **kwargs):
                raise AssertionError("scoring function must not be called during picks")

            buf = io.StringIO()
            with (
                mock.patch.object(IP, "XGB_PARAMS", SMALL_XGB),
                mock.patch.object(IP, "simulate", side_effect=forbid),
                mock.patch.object(IP, "prediction_groups", side_effect=forbid),
                mock.patch.object(runner, "rank_ic_by_month", side_effect=forbid),
                contextlib.redirect_stdout(buf),
            ):
                picks_path = runner.run_picks(
                    data_root=data_dir,
                    cache_dir=cache_dir,
                    rows_file=rows_file,
                )

            out = buf.getvalue()
            self.assertNotIn("%", out)
            self.assertTrue(picks_path.exists())
            picks_df = pd.read_csv(picks_path, dtype={"entry_time": str})
            self.assertEqual(list(picks_df.columns), ["trial", "date", "symbol", "entry_time"])
            self.assertGreater(len(picks_df), 0)
            self.assertTrue((picks_df["entry_time"] == "09:52").all())
            self.assertTrue((picks_df["trial"] == R4.VERSION).all())

    def test_g_round3_module_untouched(self):
        sha = hashlib.sha256(
            Path(IP.__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()[:12]
        self.assertEqual(sha, "0f85cb5198d7")


if __name__ == "__main__":
    unittest.main()
