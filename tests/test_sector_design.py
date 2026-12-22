"""Design simulation and selection rule, on small synthetic monthly panels."""

import unittest
from unittest import mock

import numpy as np
import pandas as pd

from research import sector_design as SD
from research.strategies.sector_rotation import held_sectors
from shared.universe import SECTOR_ETFS

S = list(SECTOR_ETFS)


def panel(months=60, start="1926-08", values=None):
    idx = pd.period_range(start, periods=months, freq="M")
    values = values if values is not None else [0.01 * (i + 1) / 9 for i in range(9)]
    return pd.DataFrame([values] * months, index=idx, columns=S)


class Simulate(unittest.TestCase):
    def test_equal_weight_until_ranked_then_top_four(self):
        ret = panel(16)                                   # sector i returns more the larger i is
        sim = SD.simulate("R1", ret, cost_bp=0.0)
        equal = ret.iloc[0].mean()
        top = ret.iloc[0].iloc[5:].mean()
        # Rows 0..11: 1926-08 .. 1927-07 are earned with equal weight; the rank exists at the end of row 11.
        np.testing.assert_allclose(sim["ret"].iloc[:12], equal)
        np.testing.assert_allclose(sim["ret"].iloc[12:], top)
        self.assertEqual(sim.index[11], pd.Period("1927-07", "M"))

    def test_turnover_and_cost(self):
        ret = panel(16)
        free, paid = SD.simulate("R1", ret, 0.0), SD.simulate("R1", ret, 6.0)
        self.assertAlmostEqual(paid["turnover"].iloc[0], 0.5)          # first buy of 100%
        self.assertAlmostEqual(paid["ret"].iloc[0], (1 - 6e-4) * (1 + free["ret"].iloc[0]) - 1)
        r = ret.iloc[0].to_numpy()
        w = np.full(9, 1 / 9)
        drifted = w * (1 + r) / (1 + w @ r)
        one_way = 0.5 * np.abs(w - drifted).sum()
        self.assertGreater(one_way, 0)
        self.assertAlmostEqual(paid["turnover"].iloc[1], one_way)      # trading back after drift counts
        self.assertAlmostEqual(paid["ret"].iloc[1], (1 - 2 * one_way * 6e-4) * (1 + w @ r) - 1)

    def test_leading_empty_row_is_dropped(self):
        ret = panel(14, start="1926-07")
        ret.iloc[0] = np.nan
        self.assertEqual(SD.simulate("R2", ret).index[0], pd.Period("1926-08", "M"))

    def test_momentum_skips_the_latest_month(self):
        ret = panel(14, values=[0.0] * 9)
        ret.iloc[:, :4] = 0.01                             # the first four lead on months t-11 .. t-1
        ret.iloc[11, 8] = 5.0                              # a jump in month t itself is not ranked yet
        ret.iloc[12, 8] = 1.0
        sim = SD.simulate("R1", ret, 0.0)
        self.assertAlmostEqual(sim["ret"].iloc[12], 0.01)     # still the first four: the jump is skipped
        self.assertAlmostEqual(sim["ret"].iloc[13], 0.0075)   # inside the window: it replaces one of them


class Buffer(unittest.TestCase):
    A = list("ABCDEFGHI")

    def test_keeps_a_sector_ranked_five_or_six(self):
        later = ["E", "F", "A", "G", "B", "C", "D", "H", "I"]     # B ranks 5, C 6, D 7
        self.assertEqual(held_sectors([self.A, later], buffer=False), ["E", "F", "A", "G"])
        self.assertEqual(held_sectors([self.A, later], buffer=True), ["A", "B", "C", "E"])

    def test_replay_skips_unranked_months(self):
        self.assertEqual(held_sectors([[], [], self.A], True), list("ABCD"))
        self.assertIsNone(held_sectors([self.A, []], True))
        self.assertIsNone(held_sectors([], False))

    def test_replay_starts_eighteen_months_back(self):
        calls = []
        with mock.patch.object(SD, "held_sectors", side_effect=lambda w, b: calls.append(len(w))):
            SD.simulate("R2", panel(40))
        self.assertEqual(max(calls), 19)                  # start month + 18 steps


class Metrics(unittest.TestCase):
    def test_values(self):
        idx = pd.period_range("1930-01", periods=24, freq="M")
        r = pd.Series([0.1, -0.5] + [0.0] * 22, index=idx)
        m = SD.metrics(pd.DataFrame({"ret": r, "turnover": 0.1}))
        self.assertAlmostEqual(m["cagr"], (1.1 * 0.5) ** 0.5 - 1)
        self.assertAlmostEqual(m["max_drawdown"], -0.5)
        self.assertAlmostEqual(m["turnover_one_way_per_year"], 1.2)
        self.assertAlmostEqual(m["sharpe_rf0"], r.mean() / r.std() * np.sqrt(12))
        self.assertAlmostEqual(SD.metrics(pd.Series([-0.2], index=idx[:1]))["max_drawdown"], -0.2)

    def test_halves(self):
        idx = pd.period_range("1926-08", "2005-12", freq="M")
        s = pd.Series(0.0, index=idx)
        self.assertEqual(len(SD._slice(s, "whole")), 942)
        self.assertEqual(SD._slice(s, "first").index[-1], pd.Period("1965-12", "M"))
        self.assertEqual(SD._slice(s, "second").index[0], pd.Period("1966-01", "M"))
        self.assertEqual(len(SD._slice(s, "first")) + len(SD._slice(s, "second")), 942)


def results(**changes):
    def m(cagr=0.12, dd=-0.6, sharpe=0.7, to=1.0):
        return {"cagr": cagr, "max_drawdown": dd, "sharpe_rf0": sharpe, "turnover_one_way_per_year": to}

    res = {"market": {p: m(0.10, -0.8) for p in SD.PERIODS}}
    for rule in SD.RULES:
        res[rule] = {c: {p: m() for p in SD.PERIODS} for c in ("base", "double")}
    for key, value in changes.items():
        rule, cost, period, field = key.split("__")
        res[rule][cost][period][field] = value
    return res


class Select(unittest.TestCase):
    def test_tie_goes_to_r2_and_higher_sharpe_wins(self):
        self.assertEqual(SD.select(results()), "R2")
        self.assertEqual(SD.select(results(R1__base__whole__sharpe_rf0=0.8)), "R1")

    def test_each_condition_disqualifies(self):
        for change in ("base__whole__cagr", "base__first__cagr", "base__second__cagr", "double__whole__cagr"):
            self.assertEqual(SD.select(results(**{f"R2__{change}": 0.09})), "R1", change)
        self.assertEqual(SD.select(results(R2__base__whole__max_drawdown=-0.85)), "R1")
        self.assertEqual(SD.select(results(R2__base__whole__turnover_one_way_per_year=2.6)), "R1")
        self.assertEqual(SD.select(results(R2__base__whole__turnover_one_way_per_year=2.5)), "R2")

    def test_none_qualifies(self):
        self.assertIsNone(SD.select(results(R1__base__whole__cagr=0.05, R2__base__first__cagr=0.05)))


class Logging(unittest.TestCase):
    def test_design_rows_have_no_results_and_are_not_logged_twice(self):
        logged = []
        with mock.patch.object(SD, "read_trials", return_value=[]), \
             mock.patch.object(SD, "log_trial_record", side_effect=lambda **kw: logged.append(kw) or len(logged)):
            SD.log_candidates({}, {}, results())
        self.assertEqual([r["name"] for r in logged], ["sector_design_R1", "sector_design_R2"])
        self.assertTrue(all(r["results"] == {} and r["extra"]["kind"] == "design" for r in logged))
        self.assertEqual([r["extra"]["selected"] for r in logged], [False, True])
        old = [{"strategy": r["name"], "code_version": {"strategy_source_sha256": r["source_sha"]}} for r in logged]
        with mock.patch.object(SD, "read_trials", return_value=old), \
             mock.patch.object(SD, "log_trial_record") as log:
            SD.log_candidates({}, {}, results())
        log.assert_not_called()

    def test_report_renders(self):
        text = SD.to_markdown({"corr": 0.999, "mean_gap": 0.001, "ok": True},
                              {"corr_prev_month": 0.1, "corr_same_month": 0.9}, results())
        self.assertIn("Selected: R2", text)
        self.assertIn("delisted", text)


if __name__ == "__main__":
    unittest.main()
