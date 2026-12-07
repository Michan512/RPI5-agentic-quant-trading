"""The model runner's checkpoints: a stopped and resumed run equals an uninterrupted one (synthetic rows)."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from research import run_intraday_model as R
from research.intraday import features as F
from research.intraday import model as M

PARAMS = {**M.XGB_PARAMS, "n_estimators": 8, "min_child_weight": 1, "n_jobs": 1}


def _rows(seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = np.repeat(pd.bdate_range("2016-01-04", "2016-06-30"), 4)
    df = pd.DataFrame(rng.normal(size=(len(dates), len(F.FEATURE_COLUMNS))).astype(np.float32),
                      columns=F.FEATURE_COLUMNS)
    df.insert(0, "date", dates)
    df["target"] = 0.01 * df["r_5"] + rng.normal(0, 0.002, len(df))
    return df


class Checkpoints(unittest.TestCase):
    def test_resumed_run_equals_one_uninterrupted_call(self):
        rows = _rows()
        months = ["2016-04", "2016-05", "2016-06"]
        whole = M.walk_forward(rows, F.FEATURE_COLUMNS, "2016-04", "2016-06", params=PARAMS, min_train_months=3)
        real = M.walk_forward
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "months.pkl"
            calls = []

            def stops_in_june(rows_, cols, first, last, **kw):
                calls.append(first)
                if first == "2016-06":
                    raise KeyboardInterrupt          # the process is stopped here
                return real(rows_, cols, first, last, **kw)

            with mock.patch.object(M, "walk_forward", stops_in_june), self.assertRaises(KeyboardInterrupt):
                R.train_with_checkpoints(rows, months, path, params=PARAMS, min_train_months=3)
            self.assertEqual(calls, months)

            calls.clear()

            def counting(rows_, cols, first, last, **kw):
                calls.append(first)
                return real(rows_, cols, first, last, **kw)

            with mock.patch.object(M, "walk_forward", counting):
                resumed = R.train_with_checkpoints(rows, months, path, params=PARAMS, min_train_months=3)
            self.assertEqual(calls, ["2016-06"])     # only the unfinished month is trained again
        self.assertGreater(int(whole.notna().sum()), 0)
        pd.testing.assert_series_equal(resumed, whole)

    def test_row_building_resumes_after_the_last_saved_symbol(self):
        rng = np.random.default_rng(5)
        mins = np.arange(570, 960)

        def bars(seed_px):
            out = []
            for d in pd.bdate_range("2016-01-04", periods=8):
                c = seed_px * np.exp(np.cumsum(rng.normal(0, 0.0005, len(mins))))
                idx = pd.DatetimeIndex(d + pd.to_timedelta(mins, "min")).tz_localize("America/New_York")
                out.append(pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 100.0,
                                         "vwap": np.nan, "trade_count": 1}, index=idx))
            return pd.concat(out)

        data = {"SPY": bars(200.0), "QQQ": bars(100.0), "AAA": bars(50.0)}
        symbols = list(data)
        whole, ratios, _ = None, None, None
        with mock.patch.object(R, "load_minute", lambda sym, *a: data[sym]):
            whole, ratios, _ = R.build_dataset(symbols)
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / "symbols"

            def stops_at_aaa(sym, *a):
                if sym == "AAA":
                    raise KeyboardInterrupt
                return data[sym]

            with mock.patch.object(R, "load_minute", stops_at_aaa), self.assertRaises(KeyboardInterrupt):
                R.build_dataset(symbols, ck)
            self.assertEqual(sorted(f.name for f in ck.iterdir()), ["QQQ.pkl", "SPY.pkl"])
            loaded = []
            with mock.patch.object(R, "load_minute", lambda sym, *a: (loaded.append(sym), data[sym])[1]):
                resumed, ratios2, _ = R.build_dataset(symbols, ck)
            self.assertEqual(loaded, ["SPY", "AAA"])           # SPY once for the calendar, then only AAA
        pd.testing.assert_frame_equal(resumed, whole)
        for sym in symbols:
            pd.testing.assert_series_equal(ratios[sym], ratios2[sym])


if __name__ == "__main__":
    unittest.main()
