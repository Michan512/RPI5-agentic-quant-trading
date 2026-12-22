"""Tests for research.data.deep_history and its Session / knowledge integration (synthetic data only)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import research.strategies.vol_target as VT
from research.agent import knowledge, session as session_mod
from research.agent.config import RESEARCHER, SessionBudget
from research.agent.llm import ScriptedClient
from research.agent.session import Session
from research.data import deep_history
from research.strategies.trend import Trend
from research.trials import log as trial_log
from shared.strategy import PriceView, Strategy
from shared.universe import ETFS, etf, leveraged_etf, ref
from tests.test_agent import fake_run_job, free_ledger, metrics, proposal

import inspect

GOOD = inspect.getsource(VT).replace('name = "vol_target_15"', 'name = "vol_target_test"')


def _trading_dates() -> pd.DatetimeIndex:
    all_bdays = pd.bdate_range("1960-01-04", "2005-12-30")
    # Drop ~9 weekdays per year (~1 in 29) so synthetic calendar matches ~252 trading days/yr,
    # while keeping the cross-check boundary dates.
    mask = (np.arange(len(all_bdays)) % 29 != 28) | all_bdays.isin(
        [pd.Timestamp("1988-01-04"), pd.Timestamp("2005-12-30")]
    )
    return all_bdays[mask]


def _write_synthetic_deep(deep_dir: Path, tr_extra_annual: float = 0.0) -> None:
    dates = _trading_dates()
    pd.DataFrame({"close": 100.0}, index=dates).rename_axis("date").to_csv(deep_dir / "GSPC.csv")
    pd.DataFrame({"close": 5.0}, index=dates).rename_axis("date").to_csv(deep_dir / "IRX.csv")
    pd.DataFrame({"close": 6.0}, index=dates).rename_axis("date").to_csv(deep_dir / "TNX.csv")

    vix_dates = dates[dates >= "1990-01-01"]
    pd.DataFrame({"close": 20.0}, index=vix_dates).rename_axis("date").to_csv(deep_dir / "VIX.csv")

    tr_dates = dates[dates >= "1988-01-04"]
    daily_tr = (1.0 + 0.04 / 252.0) * ((1.0 + tr_extra_annual) ** (1.0 / 252.0))
    tr_vals = 100.0 * (daily_tr ** np.arange(len(tr_dates)))
    pd.DataFrame({"close": tr_vals}, index=tr_dates).rename_axis("date").to_csv(deep_dir / "SP500TR.csv")

    months = pd.date_range("1960-01-01", "2005-12-01", freq="MS")
    pd.DataFrame({"Date": months.strftime("%Y-%m-%d"), "SP500": 100.0, "Dividend": 4.0}).to_csv(
        deep_dir / "shiller.csv", index=False
    )


def _cagr(s: pd.Series) -> float:
    years = (s.index[-1] - s.index[0]).days / 365.25
    return float((s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0)


class TestDeepHistory(unittest.TestCase):
    def test_build_panel_synthetic_rates_and_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_synthetic_deep(d)
            panel = deep_history.build_panel(d)

        close = panel["close"]
        self.assertLess(close.index.max(), pd.Timestamp("2006-01-01"))
        pd.testing.assert_frame_equal(panel["open"], close)

        broad = close.loc["1962-01-01":"1987-12-31", etf("broad_index")]
        self.assertAlmostEqual(_cagr(broad), 0.04, delta=0.001)

        tbill = close.loc["1962-01-01":"2005-12-31", etf("short_bond")]
        self.assertAlmostEqual(_cagr(tbill), 0.05, delta=0.001)

        listed = {etf("broad_index"), etf("short_bond"), leveraged_etf("broad_index_2x")}
        for ticker in ETFS:
            if ticker not in listed:
                self.assertTrue(close[ticker].isna().all(), ticker)

        sso_col = leveraged_etf("broad_index_2x")
        self.assertAlmostEqual(close[sso_col].iloc[0], 100.0)
        r_broad = close[etf("broad_index")].pct_change(fill_method=None)
        rf = close[etf("short_bond")].pct_change(fill_method=None)
        r_sso = close[sso_col].pct_change(fill_method=None)
        expected_sso = 2.0 * r_broad - rf - deep_history.SYNTHETIC_2X_FEE / 252.0
        sl = slice("1962-01-01", "1987-12-31")
        pd.testing.assert_series_equal(r_sso.loc[sl], expected_sso.loc[sl], check_names=False, atol=1e-12)

        vix = close[ref("vix")]
        self.assertTrue(vix.loc[vix.index < "1990-01-01"].isna().all())
        self.assertTrue(vix.loc[vix.index >= "1990-01-01"].notna().all())

    def test_cross_check_passes_and_flags_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_synthetic_deep(d, tr_extra_annual=0.0)
            cc_ok = deep_history.cross_check(d)
            self.assertTrue(cc_ok["ok"])

            _write_synthetic_deep(d, tr_extra_annual=0.01)
            cc_bad = deep_history.cross_check(d)
            self.assertFalse(cc_bad["ok"])

    def test_snapshot_rebuilds_on_panel_version_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "raw"
            out = Path(tmp) / "snap"
            d.mkdir()
            _write_synthetic_deep(d)
            deep_history.snapshot(d, out)
            ver_path = out / "version.json"
            meta = json.loads(ver_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["panel_version"], deep_history.PANEL_VERSION)

            with mock.patch.object(deep_history, "build_panel", wraps=deep_history.build_panel) as bp:
                deep_history.snapshot(d, out)
                bp.assert_not_called()

            meta["panel_version"] = deep_history.PANEL_VERSION - 1
            ver_path.write_text(json.dumps(meta), encoding="utf-8")
            with mock.patch.object(deep_history, "build_panel", wraps=deep_history.build_panel) as bp:
                deep_history.snapshot(d, out)
                bp.assert_called_once()
            meta_after = json.loads(ver_path.read_text(encoding="utf-8"))
            self.assertEqual(meta_after["panel_version"], deep_history.PANEL_VERSION)

    def test_synthetic_2x_cross_check_pass_and_fail(self):
        dates = pd.bdate_range("2006-06-01", "2023-12-31")
        rng = np.random.default_rng(7)
        spy_ret = pd.Series(rng.normal(0.0004, 0.01, len(dates)), index=dates)
        spy_ret.iloc[0] = 0.0
        irx = pd.Series(3.0, index=dates)
        rf = (1.0 + irx.shift(1) / 100.0) ** (1.0 / 252.0) - 1.0
        sso_ret = (2.0 * spy_ret - rf - deep_history.SYNTHETIC_2X_FEE / 252.0).fillna(0.0)

        def make_panel(sso_r):
            close = pd.DataFrame({
                etf("broad_index"): 100.0 * (1.0 + spy_ret).cumprod(),
                leveraged_etf("broad_index_2x"): 100.0 * (1.0 + sso_r).cumprod(),
                ref("yield_3m"): irx,
            }, index=dates)
            return {"close": close}

        ok_cc = deep_history.synthetic_2x_cross_check(make_panel(sso_ret))
        self.assertTrue(ok_cc["ok"], ok_cc)
        self.assertAlmostEqual(ok_cc["gap"], 0.0, delta=1e-9)
        self.assertAlmostEqual(ok_cc["corr"], 1.0, delta=1e-9)

        bad_gap = deep_history.synthetic_2x_cross_check(make_panel(sso_ret + 0.02 / 252.0))
        self.assertFalse(bad_gap["ok"], bad_gap)

        bad_corr = deep_history.synthetic_2x_cross_check(make_panel(-sso_ret))
        self.assertFalse(bad_corr["ok"], bad_corr)

    def test_drawdown_episodes(self):
        idx = pd.bdate_range("2020-01-01", periods=7)
        s = pd.Series([100.0, 120.0, 90.0, 130.0, 65.0, 70.0, 140.0], index=idx)
        eps = deep_history.drawdown_episodes(s, n=5)
        self.assertEqual(len(eps), 2)
        self.assertAlmostEqual(eps[0]["depth"], -0.50)
        self.assertEqual(eps[0]["peak_date"], idx[3])
        self.assertEqual(eps[0]["trough_date"], idx[4])
        self.assertAlmostEqual(eps[1]["depth"], -0.25)
        self.assertEqual(eps[1]["peak_date"], idx[1])
        self.assertEqual(eps[1]["trough_date"], idx[2])

    def test_run_deep_trend_and_dropped_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_synthetic_deep(d)
            panel = deep_history.build_panel(d)

        res_trend = deep_history.run_deep(Trend, panel)
        self.assertEqual(res_trend["period"], "1962-2005")
        for key in ("cagr", "max_drawdown", "sharpe_rf0", "turnover_one_way_per_year"):
            self.assertIn(key, res_trend["rule"])
            self.assertIn(key, res_trend["buy_hold"])
        self.assertLessEqual(len(res_trend["crashes"]), 5)
        self.assertAlmostEqual(res_trend["dropped_weight"], 0.0)

        class GoldAndIndex(Strategy):
            name = "gold_and_index"
            rebalance = "monthly"

            def target_weights(self, data: PriceView) -> pd.Series:
                return pd.Series({etf("gold"): 0.5, etf("broad_index"): 0.5})

        res_half = deep_history.run_deep(GoldAndIndex, panel)
        self.assertAlmostEqual(res_half["dropped_weight"], 0.5, delta=0.01)

    def test_summary_line_formatting(self):
        sample = {
            "period": "1962-2005",
            "rule": {"cagr": 0.071, "max_drawdown": -0.31, "sharpe_rf0": 0.6, "turnover_one_way_per_year": 1.2},
            "buy_hold": {"cagr": 0.102, "max_drawdown": -0.48, "sharpe_rf0": 0.7, "turnover_one_way_per_year": 0.0},
            "dropped_weight": 0.18,
            "crashes": [{"peak": "1973-01-05", "trough": "1974-10-03", "buy_hold": -0.45, "rule": -0.12}],
        }
        ok_line = deep_history.summary_line(sample, True)
        self.assertIn("1962-2005", ok_line)
        self.assertIn("report only", ok_line)
        self.assertNotIn("unverified", ok_line.lower())

        bad_line = deep_history.summary_line(sample, False)
        self.assertIn("1962-2005", bad_line)
        self.assertIn("report only", bad_line)
        self.assertIn("unverified", bad_line.lower())


class TestDeepHistorySessionAndKnowledge(unittest.TestCase):
    RES = {"research": metrics(0.12, -0.3), "validation": metrics(0.15, -0.2)}
    DEEP = {
        "period": "1962-2005",
        "rule": {"cagr": 0.08, "max_drawdown": -0.25, "sharpe_rf0": 0.65, "turnover_one_way_per_year": 1.0},
        "buy_hold": {"cagr": 0.10, "max_drawdown": -0.48, "sharpe_rf0": 0.55, "turnover_one_way_per_year": 0.0},
        "dropped_weight": 0.0,
        "crashes": [{"peak": "1973-01-05", "trough": "1974-10-03", "buy_hold": -0.45, "rule": -0.12}],
    }

    def test_session_logs_deep_history_and_includes_in_lesson_and_report(self):
        base = fake_run_job({"vol_target_test": self.RES})

        def run_job(mode, src, data_dir, extra=None, **kw):
            if mode == "deep":
                return {"ok": True, "deep": self.DEEP, "seconds": 0.5}
            return base(mode, src, data_dir, extra)

        logged = []
        client = ScriptedClient(RESEARCHER, free_ledger(), [proposal(GOOD), "Lesson learned."])
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            s = Session(
                client,
                SessionBudget(iterations=1, fix_attempts=1),
                data_dir=t,
                run_job=run_job,
                log_trial=lambda **kw: logged.append(kw) or 1,
                deep_history=True,
            )

            def fake_prepare():
                s.deep_dir = t
                s.deep_cross_ok = True
                s.deep_status = "ready; dividend cross-check gap +0.05%/yr (ok)"

            with mock.patch.object(s, "_prepare_deep", side_effect=fake_prepare), \
                 mock.patch.object(session_mod, "SESSIONS_DIR", t):
                s.run()
            report = (t / f"{s.session_id}.md").read_text(encoding="utf-8")

        self.assertEqual(len(logged), 1)
        extra = logged[0]["extra"]
        self.assertEqual(extra["deep_history"], self.DEEP)
        self.assertIn("1962-2005", extra["deep_line"])
        self.assertIn("1962-2005", client.calls[1][1])       # lesson prompt
        self.assertIn("Deep history: ready", report)
        self.assertIn("  - deep: ", report)

    def test_failed_deep_job_still_logs_trial(self):
        base = fake_run_job({"vol_target_test": self.RES})

        def run_job(mode, src, data_dir, extra=None, **kw):
            if mode == "deep":
                return {"ok": False, "stage": "run", "error": "boom"}
            return base(mode, src, data_dir, extra)

        logged = []
        client = ScriptedClient(RESEARCHER, free_ledger(), [proposal(GOOD), "Lesson learned."])
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            s = Session(
                client,
                SessionBudget(iterations=1, fix_attempts=1),
                data_dir=t,
                run_job=run_job,
                log_trial=lambda **kw: logged.append(kw) or 1,
                deep_history=True,
            )

            def fake_prepare():
                s.deep_dir = t
                s.deep_status = "ready"

            with mock.patch.object(s, "_prepare_deep", side_effect=fake_prepare), \
                 mock.patch.object(session_mod, "SESSIONS_DIR", t):
                s.run()

        self.assertEqual(len(logged), 1)
        self.assertIn("could not run", logged[0]["extra"]["deep_line"])

    def test_research_state_shows_deep_line(self):
        bench = {
            p: {n: metrics(0.10, -0.2) for n in knowledge.BENCH_NAMES}
            for p in ("research", "validation")
        }
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            trials_file = t / "trials.jsonl"
            trials_file.write_text(
                json.dumps({
                    "trial_id": 1,
                    "strategy": "test_strat",
                    "author": "agent",
                    "results": self.RES,
                    "extra": {"deep_line": "Deep history 1962-2005 (report only): rule CAGR +8.0%"},
                }) + "\n",
                encoding="utf-8",
            )
            with mock.patch.object(trial_log, "TRIALS_FILE", trials_file), \
                 mock.patch.object(trial_log, "ANNOTATIONS_FILE", t / "ann.json"), \
                 mock.patch.object(knowledge, "benchmarks", return_value=bench), \
                 mock.patch.object(knowledge, "_deep_benchmarks", return_value=None), \
                 mock.patch.object(knowledge, "capped_families", return_value=[]):
                state = knowledge.research_state()

        self.assertIn("   deep: Deep history 1962-2005 (report only): rule CAGR +8.0%", state)


if __name__ == "__main__":
    unittest.main()
