"""The sector rotation strategy on synthetic daily prices."""

import inspect
import unittest

import numpy as np
import pandas as pd

from research.engine.lookahead import check_no_lookahead
from research.strategies import sector_rotation as SR
from shared.strategy import PriceView, validate_weights
from shared.universe import SECTOR_ETFS, TRADABLE
from tests.helpers import synthetic_panel

S = list(SECTOR_ETFS)


def weights(panel, date, buffer=False):
    return SR.SectorRotation(buffer=buffer).target_weights(PriceView(panel, date))


def month_ends(panel):
    idx = panel["close"].index
    return [idx[i] for i in range(len(idx) - 1) if idx[i].month != idx[i + 1].month]


def step_panel(winners_late):
    """Flat prices; the first four sectors rise through 2010, `winners_late` jump in February 2011."""
    panel = synthetic_panel(S, days=320, flat=True)
    close = panel["close"]
    close.loc[:, :] = 100.0
    for s in S[:4]:
        close.loc["2010-06-01":, s] = 110.0
    for s in winners_late:
        close.loc["2011-02-01":, s] = 200.0
    return panel


class Weights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = synthetic_panel(S, days=1400, seed=3)

    def test_valid_and_four_at_a_quarter(self):
        for buffer in (False, True):
            for d in month_ends(self.panel)[::4]:
                w = validate_weights(weights(self.panel, d, buffer))
                self.assertAlmostEqual(w.sum(), 1.0)
                if d > self.panel["close"].index[400]:
                    self.assertEqual(sorted(w), [0.25] * 4)

    def test_equal_weight_before_thirteen_month_ends(self):
        ends = month_ends(self.panel)
        w = weights(self.panel, ends[11])
        self.assertEqual(len(w), 9)
        np.testing.assert_allclose(w, 1 / 9)
        self.assertEqual(len(weights(self.panel, ends[12])), 4)

    def test_sector_without_a_close_today_is_left_in_cash(self):
        ends = month_ends(self.panel)
        for date, size in ((ends[5], 9), (ends[30], 4)):
            held = weights(self.panel, date).index[0]
            panel = {k: v.copy() for k, v in self.panel.items()}
            panel["close"].loc[date, held] = np.nan
            w = weights(panel, date)
            self.assertNotIn(held, w.index)
            self.assertEqual(len(w), size - 1)

    def test_completed_month_rule(self):
        panel = step_panel(winners_late=S[5:9])
        idx = panel["close"].index
        feb = idx[idx.to_period("M") == pd.Period("2011-02", "M")]
        mar = idx[idx.to_period("M") == pd.Period("2011-03", "M")]
        # The 12-1 score at month t uses t-1, so February's jump counts from the March month end on.
        self.assertEqual(set(weights(panel, feb[-1]).index), set(S[:4]))
        self.assertEqual(set(weights(panel, mar[0]).index), set(S[:4]))       # ranks on February
        self.assertEqual(set(weights(panel, mar[-1]).index), set(S[5:9]))     # March counts
        self.assertEqual(len(SR.completed_month_closes(PriceView(panel, mar[13]).close)),
                         len(SR.completed_month_closes(PriceView(panel, feb[-1]).close)))
        self.assertEqual(SR.completed_month_closes(PriceView(panel, mar[14]).close).index[-1],
                         pd.Period("2011-03", "M"))

    def test_three_year_window_matches_full_history(self):
        ends = month_ends(self.panel)
        checked = 0
        for d in [d for d in ends if self.panel["close"].index.get_loc(d) >= 755][::2]:
            stop = self.panel["close"].index.get_loc(d) + 1
            window = {k: v.iloc[stop - 756:stop] for k, v in self.panel.items()}
            for buffer in (False, True):
                pd.testing.assert_series_equal(weights(window, d, buffer), weights(self.panel, d, buffer))
            checked += 1
        self.assertGreater(checked, 10)

    def test_matches_the_design_simulation(self):
        from research.sector_design import simulate

        monthly = SR.completed_month_closes(self.panel["close"][S])
        ret = (monthly / monthly.shift(1) - 1).iloc[1:]
        for rule, buffer in (("R1", False), ("R2", True)):
            sim = simulate(rule, ret, cost_bp=0.0)
            for d in month_ends(self.panel)[14:-1]:
                month = d.to_period("M")
                w = weights(self.panel, d, buffer)
                self.assertAlmostEqual(float((ret.loc[month + 1, w.index] * w).sum()), sim.loc[month + 1, "ret"])

    def test_no_lookahead(self):
        dates = month_ends(self.panel)[13::9]
        for buffer in (False, True):
            self.assertEqual(check_no_lookahead(lambda: SR.SectorRotation(buffer), self.panel, dates), [])

    def test_no_ticker_literals(self):
        src = inspect.getsource(SR)
        for t in TRADABLE:
            self.assertNotIn(f'"{t}"', src)
            self.assertNotIn(f"'{t}'", src)

    def test_params_and_control(self):
        from research.run_sector_rotation import EqualSectors, calendar_years

        self.assertFalse(SR.SectorRotation().params()["buffer"])
        self.assertTrue(SR.SectorRotation(True).params()["buffer"])
        w = validate_weights(EqualSectors().target_weights(PriceView(self.panel, self.panel["close"].index[-1])))
        self.assertAlmostEqual(w.sum(), 1.0)
        eq = pd.Series([100.0, 110.0, 121.0], index=pd.to_datetime(["2010-01-04", "2010-12-31", "2011-12-30"]))
        years = calendar_years(eq)
        self.assertAlmostEqual(years[2010], 0.1)
        self.assertAlmostEqual(years[2011], 0.1)


class SelectedRule(unittest.TestCase):
    def test_read_from_the_latest_design_rows(self):
        from unittest import mock

        from research import run_sector_rotation as R

        def row(rule, selected):
            return {"strategy": f"sector_design_{rule}",
                    "extra": {"kind": "design", "arm": "sector_rotation", "selected": selected}}

        with mock.patch.object(R, "read_trials", return_value=[row("R1", True), row("R2", False)]):
            self.assertEqual(R.selected_rule(), "R1")
        with mock.patch.object(R, "read_trials", return_value=[row("R1", False), row("R2", False)]):
            self.assertIsNone(R.selected_rule())
            with self.assertRaises(SystemExit):
                R.main([])


if __name__ == "__main__":
    unittest.main()
