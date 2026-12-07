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


if __name__ == "__main__":
    unittest.main()
