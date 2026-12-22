"""The stock-selection engine on synthetic panels (no real data)."""

import unittest
from unittest import mock

import numpy as np
import pandas as pd

from research.stocks import features as F
from research.stocks import panel as P
from research.stocks import portfolio as PF
from research.stocks import trials as T

DAYS = pd.bdate_range("2016-01-04", periods=300)


def tables(specs: dict, joins=(), days=DAYS):
    """specs: symbol -> dict(close, open, raw, volume, first, last, exit, eligible, company)."""
    specs = {"SPY": dict(eligible=False), **specs}
    bars, secs, ends = [], [], []
    for sym, s in specs.items():
        first, last = s.get("first", 0), s.get("last", len(days) - 1)
        d = days[first:last + 1]
        close = np.broadcast_to(np.asarray(s.get("close", 100.0), float), len(d))
        opn = np.broadcast_to(np.asarray(s.get("open", close), float), len(d))
        scale = s.get("raw", 1.0)
        bars.append(pd.DataFrame({"symbol": sym, "date": d, "seg": 0, "tr_open": opn, "tr_close": close,
                                  "raw_open": opn * scale, "raw_close": close * scale,
                                  "volume": s.get("volume", 1e6)}))
        secs.append(dict(symbol=sym, seg=0, security=f"{sym}#0.0", start=d[0], end=d[-1],
                         company_id=s.get("company", sym), eligible=s.get("eligible", True)))
        if s.get("exit"):
            ends.append(dict(security=f"{sym}#0.0", exit=s["exit"]))
    renames = pd.DataFrame([dict(from_security=f"{a}#0.0", to_security=f"{b}#0.0") for a, b, _ in joins],
                           columns=["from_security", "to_security"])
    ratios = {(f"{a}#0.0", f"{b}#0.0"): r for a, b, r in joins}
    return (pd.concat(bars, ignore_index=True), pd.DataFrame(secs), renames,
            pd.DataFrame(ends, columns=["security", "exit"]), ratios)


def make_panel(specs: dict, joins=(), days=DAYS) -> P.Panel:
    return P.build_panel(*tables(specs, joins, days))


def walk(seed, n=len(DAYS)):
    return 100 * np.cumprod(1 + np.random.default_rng(seed).normal(0.0003, 0.015, n))


def noisy(n_names=6, n=len(DAYS), days=DAYS, after=None):
    """A panel of random walks; `after` = index from which every price and volume is changed."""
    specs = {}
    for k, sym in enumerate(["SPY"] + [f"S{i}" for i in range(n_names)]):
        close, volume = walk(k, n), np.full(n, 1e6 * (k + 1))
        if after is not None:
            close[after:] *= np.linspace(2, 9, n - after)
            volume[after:] *= 7
        specs[sym] = dict(close=close, volume=volume)
    specs["SPY"]["eligible"] = False
    return make_panel(specs, days=days)


class Backtest(unittest.TestCase):
    rate = 6e-4

    def run_exit(self, exit_kind, unknown=-0.30):
        panel = make_panel({"X": dict(last=9, exit=exit_kind)}, days=DAYS[:15])
        return PF.backtest(panel, {DAYS[2]: {"X#0.0": 0.5}}, unknown=unknown)

    def test_cost_and_each_exit(self):
        for kind, unknown, back in (("last_close", -0.3, 1.0), ("zero", -0.3, 0.0), ("minus30", -0.3, 0.7),
                                    ("minus30", -1.0, 0.0)):
            r = self.run_exit(kind, unknown)
            self.assertEqual(r.equity.index[0], DAYS[1])
            self.assertAlmostEqual(r.costs.loc[DAYS[2]], 0.5 * self.rate)
            self.assertAlmostEqual(r.equity.loc[DAYS[9]], 1 - 0.5 * self.rate)
            self.assertAlmostEqual(r.equity.loc[DAYS[10]], 1 - 0.5 * self.rate - 0.5 * (1 - back))
            self.assertEqual(r.weights.loc[DAYS[10], "X#0.0"], 0.0)
            self.assertEqual(r.traded.loc[DAYS[10]], 0.0)

    def test_chain_ending_on_formation_day_is_never_bought(self):
        panel = make_panel({"X": dict(last=9, exit="zero")}, days=DAYS[:15])
        r = PF.backtest(panel, {DAYS[10]: {"X#0.0": 1.0}})
        self.assertEqual(r.traded.sum(), 0.0)
        self.assertTrue((r.equity == 1.0).all())

    def test_next_open_fill(self):
        base = np.full(20, 100.0)
        later = base.copy()
        later[5:] = 110.0
        results = []
        for opn_day5 in (110.0, 100.0):
            opn = later.copy()
            opn[5] = opn_day5
            panel = make_panel({"X": dict(close=later, open=opn)}, days=DAYS[:20])
            results.append(PF.backtest(panel, {DAYS[5]: {"X#0.0": 1.0}}, cost_bps=0))
        self.assertAlmostEqual(results[0].equity.iloc[-1], 1.0)     # bought after the jump
        self.assertAlmostEqual(results[1].equity.iloc[-1], 1.1)     # bought before it, at the open

    def test_held_name_without_an_open_stays_held(self):
        bars, secs, renames, ends, ratios = tables({"X": {}, "Y": {}}, days=DAYS[:10])
        bars.loc[(bars.symbol == "X") & (bars.date == DAYS[5]), "tr_open"] = np.nan
        panel = P.build_panel(bars, secs, renames, ends, ratios)
        r = PF.backtest(panel, {DAYS[2]: {"X#0.0": 1.0}, DAYS[5]: {"Y#0.0": 1.0}})
        self.assertGreater(r.weights.loc[DAYS[5], "X#0.0"], 0.99)
        self.assertAlmostEqual(r.weights.loc[DAYS[5], "Y#0.0"], 0.0)
        self.assertEqual(r.traded.loc[DAYS[5]], 0.0)

    def test_cash_never_negative(self):
        panel = noisy(5)
        rng = np.random.default_rng(1)
        targets = {}
        for i in range(5, 290, 7):
            names = rng.choice([f"S{k}#0.0" for k in range(5)], 3, replace=False)
            targets[DAYS[i]] = {n: 1 / 3 for n in names}
        r = PF.backtest(panel, targets, cost_bps=50)
        self.assertGreaterEqual(r.cash.min(), 0.0)
        self.assertGreaterEqual(r.weights.to_numpy().min(), 0.0)
        self.assertLessEqual(r.weights.sum(axis=1).max(), 1 + 1e-9)


class Joins(unittest.TestCase):
    def setUp(self):
        a = dict(close=np.linspace(50, 59, 10), last=9, raw=2.0)
        b = dict(close=np.linspace(30, 34, 10), open=np.linspace(29, 33, 10), first=10, last=19, raw=4.0)
        self.tables = tables({"A": a, "B": b}, joins=[("A", "B", 1.5)], days=DAYS[:20])
        self.panel = P.build_panel(*self.tables)

    def test_join_day_uses_raw_prices_and_the_ratio(self):
        p, j = self.panel, self.panel.column["B#0.0"]
        self.assertNotIn("A#0.0", p.column)
        self.assertAlmostEqual(p.r_cc[10, j], 1.5 * (30 * 4) / (59 * 2) - 1)
        self.assertAlmostEqual(p.r_co[10, j], 1.5 * (29 * 4) / (59 * 2) - 1)
        self.assertAlmostEqual(p.r_oc[10, j], 30 / 29 - 1)
        self.assertAlmostEqual(p.r_cc[9, j], 59 / 58 - 1)
        self.assertAlmostEqual(p.r_cc[11, j], p.tr[11, j] / p.tr[10, j] - 1)
        self.assertTrue(p.alive[:, j].all())
        self.assertEqual(p.obs[:, j].sum(), 20)

    def test_join_check_and_review(self):
        bars, secs, renames, _, _ = self.tables
        review = pd.DataFrame([dict(from_security="A#0.0", to_security="B#0.0", ratio="1.5", reviewed="", note="")])
        out = P.join_check(bars, secs, renames, review, path=None)
        self.assertAlmostEqual(out["join_day_return"].iloc[0], 1.5 * 120 / 118 - 1)
        self.assertEqual(P.unreviewed_joins(renames, review), [("A#0.0", "B#0.0")])
        review["reviewed"] = "yes"
        self.assertEqual(P.unreviewed_joins(renames, review), [])


class Coverage(unittest.TestCase):
    def test_missing_security_and_gaps_fail(self):
        bars, secs, *_ = tables({"X": {}, "Y": {}, "Z": {}}, days=DAYS[:100])
        secs["eligible"] = secs["symbol"] != "SPY"
        tr = bars[bars.symbol != "Y"]
        tr = tr[~((tr.symbol == "Z") & tr.date.isin(DAYS[:2]))]          # exactly 2%: allowed
        cov = P.coverage(bars, tr, secs)
        self.assertEqual(P.coverage_failures(cov)["security"].tolist(), ["Y#0.0"])
        tr = tr[~((tr.symbol == "Z") & (tr.date == DAYS[2]))]
        self.assertEqual(P.coverage_failures(P.coverage(bars, tr, secs))["security"].tolist(), ["Y#0.0", "Z#0.0"])


class Universe(unittest.TestCase):
    def test_history_price_and_company_dedupe(self):
        specs = {"SPY": dict(close=walk(0), eligible=False),
                 "OLD": dict(close=walk(1)),
                 "NEW": dict(close=walk(2)[48:], first=48),                  # 252 closes at the last day
                 "OK": dict(close=walk(3)[47:], first=47),                   # 253
                 "C1": dict(close=walk(4), company="C", volume=1e6),
                 "C2": dict(close=walk(5), company="C", volume=9e6),
                 "PENNY": dict(close=walk(6) / 100),
                 "FUND": dict(close=walk(7), eligible=False)}
        self.assertEqual(sorted(F.universe(make_panel(specs), DAYS[-1])), ["C2#0.0", "OK#0.0", "OLD#0.0"])

    def test_nothing_after_t_matters(self):
        t = DAYS[270]
        a, b = F.snapshot(noisy(), t), F.snapshot(noisy(after=271), t)
        self.assertEqual(len(a), 6)
        pd.testing.assert_frame_equal(a, b)

    def test_momentum_offsets(self):
        close = walk(1)
        panel = make_panel({"SPY": dict(close=walk(0), eligible=False), "X": dict(close=close)})
        f = F.features(panel, DAYS[280], ["X#0.0"]).iloc[0]
        self.assertAlmostEqual(f["mom12_1"], close[259] / close[28] - 1)
        self.assertAlmostEqual(f["mom3_1"], close[259] / close[217] - 1)
        self.assertAlmostEqual(f["high252"], close[280] / close[29:281].max())


class Labels(unittest.TestCase):
    def test_exits(self):
        specs = {s: dict(close=np.linspace(100, 109, 10), last=9, exit=k)
                 for s, k in (("L", "last_close"), ("Z", "zero"), ("M", "minus30"))}
        panel = make_panel(specs, days=DAYS[:20])
        names = ["L#0.0", "Z#0.0", "M#0.0"]
        y = F.labels(panel, DAYS[4], DAYS[14], names)
        np.testing.assert_allclose(y, [109 / 104 - 1, -1.0, 109 / 104 * 0.7 - 1])
        self.assertAlmostEqual(F.labels(panel, DAYS[4], DAYS[14], names, unknown=-1.0)["M#0.0"], -1.0)
        np.testing.assert_allclose(F.labels(panel, DAYS[4], DAYS[9], names), 109 / 104 - 1)


class Selection(unittest.TestCase):
    def test_band(self):
        s = pd.Series([5.0, 4, 3, 2, 1], index=list("abcde"))
        self.assertEqual(PF.select(s, set(), n=2, band=3), ["a", "b"])
        self.assertEqual(PF.select(s, {"c", "d"}, n=2, band=3), ["c", "a"])
        self.assertEqual(PF.select(s, {"c", "d"}, n=2, band=4), ["c", "d"])

    def test_ties(self):
        s = pd.Series(1.0, index=["b", "a", "c"])
        self.assertEqual(PF.ranked(s, pd.Series({"a": 1.0, "b": 1.0, "c": 2.0})), ["c", "a", "b"])

    def test_band_check_takes_the_narrowest_that_fits(self):
        names = [f"n{i:03d}" for i in range(200)]

        def months(shift):
            # ranks rotate by `shift` places each month
            return {m: pd.Series(-((np.arange(200) + m * shift) % 200).astype(float), index=names)
                    for m in range(24)}

        self.assertEqual(PF.band_check(months(0))["band"], 50)
        out = PF.band_check(months(3))
        self.assertLessEqual(out["turnover_by_band"][out["band"]], 2.0)
        self.assertTrue(all(out["turnover_by_band"][k] > 2.0 for k in PF.BANDS if k < out["band"]))
        rng = np.random.default_rng(0)
        random = {m: pd.Series(rng.random(400)) for m in range(24)}
        self.assertEqual(PF.band_check(random)["band"], 150)


class Training(unittest.TestCase):
    def test_only_labels_that_have_ended(self):
        ends = F.month_ends(DAYS)[:6]
        next_of = dict(zip(ends[:-1], ends[1:]))
        frame = pd.DataFrame(0.5, index=["a", "b"], columns=F.RANKS)
        snaps = {t: frame for t in ends}
        labels = {t: pd.Series([0.1, 0.2], index=["a", "b"]) for t in ends[:-1]}
        X, y, used = T.training_set(snaps, labels, next_of, ends[3])
        self.assertEqual(used, list(ends[:3]))
        self.assertEqual(X.shape, (6, 7))
        np.testing.assert_allclose(y, [0.5, 1.0] * 3)
        _, _, used = T.training_set(snaps, labels, next_of, ends[3] - pd.Timedelta(days=1))
        self.assertEqual(used, list(ends[:2]))


class Windows(unittest.TestCase):
    def test_first_validation_day_and_its_cost(self):
        days = pd.bdate_range("2019-12-02", "2020-02-28")
        close = np.where(days >= pd.Timestamp("2020-01-01"), 110.0, 100.0)
        opn = np.where(days > pd.Timestamp("2020-01-01"), 110.0, 100.0)
        panel = make_panel({"X": dict(close=close, open=opn)}, days=days)
        r = PF.backtest(panel, {days[1]: {"X#0.0": 0.5}, pd.Timestamp("2020-01-01"): {"X#0.0": 1.0}})
        bounds = T.window_bounds(panel.calendar, days[0])
        self.assertEqual(bounds["research"], (days[0], pd.Timestamp("2019-12-31")))
        v = T.window_metrics(r, *bounds["validation"])
        self.assertEqual((v["start"], v["base_date"]), ("2020-01-01", "2019-12-31"))
        self.assertAlmostEqual(v["total_return"], r.equity.iloc[-1] / r.equity.loc["2019-12-31"] - 1)
        self.assertGreater(v["cost_drag_per_year"], 0)
        self.assertGreater(v["turnover_one_way_per_year"], 0)
        research = T.window_metrics(r, *bounds["research"])
        self.assertAlmostEqual(research["turnover_one_way_per_year"] * research["years"], 0.25, places=2)


class PassRule(unittest.TestCase):
    def test_each_condition_fails_alone(self):
        good = {"cagr": 0.12, "max_drawdown": -0.2, "turnover_one_way_per_year": 2.0}
        double = {"cagr": 0.11}
        spy = {"cagr": 0.10, "max_drawdown": -0.25}
        ew = {"cagr": 0.09}
        self.assertTrue(all(T.conditions(good, double, spy, ew).values()))
        cases = {
            "cagr_above_spy": (good, {"cagr": 0.14}, {**spy, "cagr": 0.13}, ew),
            "cagr_above_equal_weight": (good, double, spy, {"cagr": 0.125}),
            "cagr_above_5pct": ({**good, "cagr": 0.04}, double, {**spy, "cagr": 0.01}, {"cagr": 0.01}),
            "worst_fall_no_deeper_than_spy": ({**good, "max_drawdown": -0.3}, double, spy, ew),
            "turnover_within_300pct": ({**good, "turnover_one_way_per_year": 3.1}, double, spy, ew),
            "double_cost_cagr_above_spy": (good, {"cagr": 0.09}, spy, ew),
        }
        for name, args in cases.items():
            failed = [k for k, ok in T.conditions(*args).items() if not ok]
            self.assertEqual(failed, [name])


class EndToEnd(unittest.TestCase):
    """Both trials on a small synthetic panel through the report (and the log, to a mock)."""

    def test_run_report_log(self):
        days = pd.bdate_range("2016-01-04", "2023-12-29")
        panel = noisy(30, len(days), days)
        with mock.patch.dict(T.MODEL, n_estimators=3, min_child_weight=1):
            res = T.run(panel, 50, keep_b=True)
        self.assertEqual(list(res), ["B", "A"])
        self.assertEqual(res["A"]["results"]["research"]["start"], "2018-02-01")
        self.assertEqual(res["B"]["results"]["validation"]["base_date"], "2019-12-31")
        self.assertIn("vacuous", T.report(res, 50, "all", True, 0))
        with mock.patch.object(T, "read_trials", return_value=[]), \
                mock.patch.object(T, "log_trial_record", return_value=1) as record:
            T.log(res, 50, "all")
        self.assertEqual(record.call_args.kwargs["extra"]["kind"], "stocks_xs")
        self.assertEqual(set(record.call_args.kwargs["results"]), {"research", "validation"})

    def test_missing_design_row_stops(self):
        with mock.patch.object(T, "read_trials", return_value=[]), self.assertRaises(SystemExit):
            T.design_keeps_b()


if __name__ == "__main__":
    unittest.main()


class MarketJoinTest(unittest.TestCase):
    def test_market_mode_uses_spy_returns_on_join_day(self):
        from research.stocks import panel as P
        review = pd.DataFrame({"from_security": ["X#0.0"], "to_security": ["Y#0.0"], "ratio": ["1.0"],
                               "mode": ["market"], "reviewed": ["yes"], "note": [""]})
        self.assertEqual(P.join_ratios(review), {("X#0.0", "Y#0.0"): P.MARKET})
        spy = np.array([100, 101, 102, 103, 104, 99, 100, 101, 102, 103.0])
        a = dict(close=np.linspace(50, 54, 5), last=4)
        b = dict(close=np.linspace(10, 14, 5), first=5, last=9)
        bars, secs, renames, ends, _ = tables({"SPY": dict(close=spy, eligible=False), "A": a, "B": b},
                                              joins=[("A", "B", 1.0)], days=DAYS[:10])
        panel = P.build_panel(bars, secs, renames, ends, {("A#0.0", "B#0.0"): P.MARKET})
        j = panel.column["B#0.0"]
        self.assertAlmostEqual(panel.r_cc[5, j], 99 / 104 - 1)
        self.assertAlmostEqual(panel.r_cc[6, j], 11 / 10 - 1)


class OverrideTest(unittest.TestCase):
    def test_override_replaces_one_day_only(self):
        from research.stocks import panel as P
        d = pd.bdate_range("2020-01-01", periods=4)
        bars = pd.DataFrame({"symbol": "X", "date": d, "tr_open": [10, 10, 20, 21.0], "tr_close": [10, 10, 20, 22.0],
                             "adj_close": [10, 10, 10.5, 11.55], "adj_open": [10, 10, 10.5, 11.0]})
        ov = pd.DataFrame({"symbol": ["X"], "date": [d[2]], "reason": ["bad"]})
        out = P.apply_overrides(bars, ov)
        r = out["tr_close"].pct_change().to_numpy()
        self.assertAlmostEqual(r[2], 0.05)
        self.assertAlmostEqual(r[3], 0.10)
        self.assertAlmostEqual(r[1], 0.0)
        with self.assertRaises(ValueError):
            P.apply_overrides(bars, pd.DataFrame({"symbol": ["X"], "date": [d[0]], "reason": ["first"]}))


class OverrideRetTest(unittest.TestCase):
    def test_explicit_return(self):
        from research.stocks import panel as P
        d = pd.bdate_range("2020-01-01", periods=3)
        bars = pd.DataFrame({"symbol": "X", "date": d, "tr_open": [10, 10, 5.0], "tr_close": [10, 10, 5.0],
                             "adj_close": [10, 10, 5.0], "adj_open": [10, 10, 5.0]})
        out = P.apply_overrides(bars, pd.DataFrame({"symbol": ["X"], "date": [d[2]], "ret": ["0.01"], "reason": [""]}))
        self.assertAlmostEqual(out["tr_close"].iloc[2] / out["tr_close"].iloc[1] - 1, 0.01)
