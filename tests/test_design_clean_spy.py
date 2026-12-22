"""Unit tests for D4 Clean SPY design stage (synthetic data only, no network)."""

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import french_quality
from research.design_round3 import clean_spy
from shared.universe import SURVIVORSHIP_NOTE


def _zipped(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("data.CSV", text)
    return buf.getvalue()


def _block(title: str, cols: list[str], rows: list[tuple[str, list[float]]]) -> str:
    head = "," + ",".join(cols)
    body = [f"{m}," + ",".join(f"{v:.2f}" for v in vals) for m, vals in rows]
    return "\r\n".join([title, head, *body, "", ""])


def _biv_cols(factor: str) -> list[str]:
    return [french_quality.cell(me, q, factor) for me in range(1, 6) for q in range(1, 6)]


def _make_biv_text(factor: str, months: list[str], ret_val: float = 1.0, firm_val: float = 10.0, size_val: float = 5.0) -> str:
    cols = _biv_cols(factor)
    n = len(cols)
    return "Test bivariate file\r\n\r\n" + "".join([
        _block("Average Value Weighted Returns -- Monthly", cols, [(m, [ret_val] * n) for m in months]),
        _block("Average Equal Weighted Returns -- Monthly", cols, [(m, [99.0] * n) for m in months]),
        _block("Number of Firms in Portfolios", cols, [(m, [firm_val] * n) for m in months]),
        _block("Average Market Cap", cols, [(m, [size_val] * n) for m in months]),
    ])


def _make_ni_text(months: list[str], include_cap: bool = True, neg_alias: str = "<0") -> str:
    cols = [neg_alias, "Zero", "Lo 20", "Qnt 2", "Qnt 3", "Qnt 4", "Hi 20", "Lo 10", "Hi 10"]
    n = len(cols)
    parts = [
        "Test NI file\r\n\r\n",
        _block("Value Weight Returns -- Monthly", cols, [(m, [1.5] * n) for m in months]),
    ]
    if include_cap:
        parts.append(_block("Number of Firms in Portfolios", cols, [(m, [5.0] * n) for m in months]))
        parts.append(_block("Average Firm Size", cols, [(m, [20.0] * n) for m in months]))
    return "".join(parts)


def _passing_kill_inputs():
    full = clean_spy.FULL_PERIOD_NAME
    rec = clean_spy.RECENT_PERIOD_NAME
    all_periods = list(clean_spy.PERIODS)

    metrics = {
        k: {p: {"cagr": 0.10, "sharpe": 0.50, "max_drawdown": -0.45, "ir": 0.0} for p in all_periods}
        for k in ("P", "C_OP", "Junk", "Mkt", "VW_Big")
    }
    for p in all_periods:
        metrics["P"][p] = {"cagr": 0.115, "sharpe": 0.62, "max_drawdown": -0.40, "ir": 0.45}
        metrics["C_OP"][p] = {"cagr": 0.110, "sharpe": 0.60, "max_drawdown": -0.42, "ir": 0.35}
        metrics["Junk"][p] = {"cagr": 0.085, "sharpe": 0.35, "max_drawdown": -0.55, "ir": -0.30}

    sleeve_metrics = {
        "S_a": {"cagr": 0.11, "sharpe": 0.60, "max_drawdown": -0.40, "ir": 0.30},
        "U_a": {"cagr": 0.10, "sharpe": 0.50, "max_drawdown": -0.45, "ir": 0.0},
        "J_a": {"cagr": 0.085, "sharpe": 0.35, "max_drawdown": -0.55, "ir": -0.30},
        "S_b": {"cagr": 0.11, "sharpe": 0.60, "max_drawdown": -0.40, "ir": 0.30},
        "U_b": {"cagr": 0.10, "sharpe": 0.50, "max_drawdown": -0.45, "ir": 0.0},
        "J_b": {"cagr": 0.085, "sharpe": 0.35, "max_drawdown": -0.55, "ir": -0.30},
        "S_c": {"cagr": 0.11, "sharpe": 0.60, "max_drawdown": -0.40, "ir": 0.30},
        "U_c": {"cagr": 0.10, "sharpe": 0.50, "max_drawdown": -0.45, "ir": 0.0},
        "J_c": {"cagr": 0.085, "sharpe": 0.35, "max_drawdown": -0.55, "ir": -0.30},
    }
    stress_p = {full: 0.110, rec: 0.110}
    stress_op = {full: 0.108, rec: 0.108}
    return metrics, sleeve_metrics, 0.103, 0.103, stress_p, stress_op  # null p95s below the K1 bar so K1 can fail alone


class TestFrenchQuality(unittest.TestCase):
    def test_cell_mapping_and_resolve(self):
        self.assertEqual(french_quality.cell(1, 1, "OP"), "SMALL LoOP")
        self.assertEqual(french_quality.cell(1, 2, "OP"), "ME1 OP2")
        self.assertEqual(french_quality.cell(4, 3, "OP"), "ME4 OP3")
        self.assertEqual(french_quality.cell(5, 5, "OP"), "BIG HiOP")
        self.assertEqual(french_quality.cell(5, 1, "INV"), "BIG LoINV")
        cols = _biv_cols("OP")
        cmap = french_quality.resolve_bivariate_map(cols, "OP")
        self.assertEqual(len(cmap), 25)
        self.assertEqual(cmap[(4, 5)], "ME4 HiOP")

    def test_download_trims_divides_and_missing_raises(self):
        months = ["196307", "200512", "200601"]
        blobs = {
            french_quality.OP_ZIP: _zipped(_make_biv_text("OP", months, ret_val=2.0)),
            french_quality.INV_ZIP: _zipped(_make_biv_text("INV", months, ret_val=3.0)),
            french_quality.NI_ZIP: _zipped(_make_ni_text(months, include_cap=True, neg_alias="Neg")),
        }
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            french_quality.download(dest, fetch=blobs.__getitem__)
            op = french_quality.load_op(dest)
            ni = french_quality.load_ni(dest)
            self.assertEqual(op["returns"].index.max(), pd.Period("2005-12", "M"))
            self.assertAlmostEqual(op["returns"].iloc[0, 0], 0.02, places=12)
            self.assertFalse(ni["equal_weight_fallback"])
            self.assertEqual(ni["col_map"]["<0"], "Neg")
            # Second call skips download
            french_quality.download(dest, fetch=lambda _n: (_ for _ in ()).throw(AssertionError("re-fetched")))

        bad_text = "Header\r\n" + _block("Wrong Title", _biv_cols("OP"), [("196307", [1.0] * 25)])
        with self.assertRaises(ValueError):
            french_quality.parse_dataset("op", bad_text)

    def test_ni_fallback_flagged_when_cap_blocks_absent(self):
        months = ["196307", "196308", "200601"]
        blobs = {
            french_quality.OP_ZIP: _zipped(_make_biv_text("OP", months)),
            french_quality.INV_ZIP: _zipped(_make_biv_text("INV", months)),
            french_quality.NI_ZIP: _zipped(_make_ni_text(months, include_cap=False)),
        }
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            french_quality.download(dest, fetch=blobs.__getitem__)
            ni = french_quality.load_ni(dest)
            self.assertTrue(ni["equal_weight_fallback"])
            self.assertIsNone(ni["firms"])
            self.assertIsNone(ni["size"])
            self.assertEqual(ni["returns"].index.max(), pd.Period("1963-08", "M"))
            # Skips re-download because meta marks fallback
            french_quality.download(dest, fetch=lambda _n: (_ for _ in ()).throw(AssertionError("re-fetched")))


class TestCleanSpyMechanics(unittest.TestCase):
    def test_cap_weighting_uses_row_t_and_masks_nan_zero(self):
        idx = pd.period_range("1990-01", periods=2, freq="M")
        ret = pd.DataFrame({"A": [0.10, 0.0], "B": [0.0, 0.20], "C": [np.nan, 0.50]}, index=idx)
        firms = pd.DataFrame({"A": [3.0, 1.0], "B": [1.0, 0.0], "C": [10.0, 10.0]}, index=idx)
        size = pd.DataFrame({"A": [10.0, 10.0], "B": [10.0, 10.0], "C": [10.0, 10.0]}, index=idx)
        w = clean_spy.cap_weighted_return(ret, firms, size, ["A", "B", "C"])
        # Row 0: C masked (NaN return), A cap=30, B cap=10 -> 0.10*30/40 = 0.075
        self.assertAlmostEqual(w.iloc[0], 0.075, places=12)
        # Row 1: B masked (0 firms), A cap=10, C cap=100 -> 0.50*100/110
        self.assertAlmostEqual(w.iloc[1], 0.50 * 100.0 / 110.0, places=12)

    def test_timing_assertion_passes_and_raises(self):
        rng = np.random.default_rng(1)
        idx = pd.period_range("1970-01", periods=60, freq="M")
        r = rng.normal(0.01, 0.05, size=len(idx))
        # Beginning-of-month cap: cap[t] grows with r[t-1]
        cap_bom = np.empty(len(idx))
        cap_bom[0] = 100.0
        for t in range(1, len(idx)):
            cap_bom[t] = cap_bom[t - 1] * (1.0 + r[t - 1])
        ret_df = pd.DataFrame({"A": r}, index=idx)
        firms_df = pd.DataFrame({"A": 1.0}, index=idx)
        size_bom = pd.DataFrame({"A": cap_bom}, index=idx)
        res = clean_spy.check_timing("BOM", ret_df, firms_df, size_bom, ["A"])
        self.assertTrue(res["ok"])
        self.assertGreater(res["corr_prev"], 0.99)

        # End-of-month cap: cap[t] grows with r[t] -> must raise!
        cap_eom = 100.0 * np.cumprod(1.0 + r)
        size_eom = pd.DataFrame({"A": cap_eom}, index=idx)
        with self.assertRaises(ValueError):
            clean_spy.check_timing("EOM", ret_df, firms_df, size_eom, ["A"])

    def test_june_reset_drift_and_july_costs(self):
        # 1990-06 (no reset, no july cost), 1990-07 (reset + 10bp july cost)
        idx = pd.period_range("1990-06", periods=2, freq="M")
        sl = pd.DataFrame({"a": [0.10, 0.0], "b": [0.0, 0.0], "c": [0.0, 0.0]}, index=idx)
        p = clean_spy.simulate_blended_portfolio(sl, cost_per_side=0.0006, annual_cost=0.0010)
        # 1990-06: start 1/3 each, gross = 0.10/3, no cost
        self.assertAlmostEqual(p.iloc[0], 0.10 / 3.0, places=12)
        # Drifted weights entering 1990-07:
        v = np.array([1.10 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
        w = v / v.sum()
        target = np.full(3, 1.0 / 3.0)
        expected_cost = 0.0006 * float(np.sum(np.abs(target - w))) + 0.0010
        self.assertAlmostEqual(p.iloc[1], -expected_cost, places=12)

        # Standalone sleeve pays full 10 bp/yr in July only
        sa = clean_spy.apply_annual_july_cost(sl["a"], 0.0010)
        self.assertAlmostEqual(sa.iloc[0], 0.10, places=12)
        self.assertAlmostEqual(sa.iloc[1], -0.0010, places=12)

    def test_null_reproducible_and_keep_sizes(self):
        rng = np.random.default_rng(10)
        idx = pd.period_range("1990-07", periods=24, freq="M")

        def _fake_biv(factor):
            cols = _biv_cols(factor)
            cmap = french_quality.resolve_bivariate_map(cols, factor)
            r = pd.DataFrame(rng.normal(0.008, 0.04, (len(idx), len(cols))), index=idx, columns=cols)
            f = pd.DataFrame(10.0, index=idx, columns=cols)
            s = pd.DataFrame(5.0, index=idx, columns=cols)
            return {"returns": r, "firms": f, "size": s, "cap": f * s, "col_map": cmap}

        ni_cols = list(french_quality.NI_GROUPS)
        ni_data = {
            "returns": pd.DataFrame(rng.normal(0.008, 0.04, (len(idx), len(ni_cols))), index=idx, columns=ni_cols),
            "firms": None,
            "size": None,
            "cap": None,
            "col_map": french_quality.resolve_ni_columns(ni_cols),
            "equal_weight_fallback": True,
        }
        op_d = _fake_biv("OP")
        inv_d = _fake_biv("INV")
        n1 = clean_spy.run_random_exclusion_null(op_d, inv_d, ni_data, idx, n_draws=25, seed=20261223)
        n2 = clean_spy.run_random_exclusion_null(op_d, inv_d, ni_data, idx, n_draws=25, seed=20261223)
        np.testing.assert_array_equal(n1["draws_p"], n2["draws_p"])
        np.testing.assert_array_equal(n1["draws_op"], n2["draws_op"])
        self.assertEqual(n1["op_keep_size"], 3)
        self.assertEqual(n1["inv_keep_size"], 3)
        self.assertEqual(n1["ni_keep_size"], 5)
        self.assertEqual(n1["n_formation_years"], 2)

    def test_each_kill_test_fails_alone_and_op_only_rule(self):
        # Baseline: P passes all 7, C_OP does not beat P -> three-signal / D4
        base = _passing_kill_inputs()
        res = clean_spy.evaluate_kill_tests(*base)
        self.assertTrue(res["tests"]["passed"])
        self.assertFalse(res["op_only_simplification"])
        self.assertEqual(res["selected_rule"], "three-signal")
        self.assertEqual(res["candidate"], "D4")

        # OP-only simplification triggers when C_OP passes K1-K6 AND beats P on both CAGR and Sharpe
        m, sm, p95p, p95op, sp, sop = _passing_kill_inputs()
        m["C_OP"][clean_spy.FULL_PERIOD_NAME]["cagr"] = 0.120
        m["C_OP"][clean_spy.FULL_PERIOD_NAME]["sharpe"] = 0.65
        res_op = clean_spy.evaluate_kill_tests(m, sm, p95p, p95op, sp, sop)
        self.assertTrue(res_op["op_only_simplification"])
        self.assertEqual(res_op["selected_rule"], "OP-only")
        self.assertEqual(res_op["candidate"], "D4_OP_only")

        # Each K1..K7 fails alone
        cases = [
            ("K1_cagr_plus_50bp", lambda m, sm, sp: m["P"][clean_spy.FULL_PERIOD_NAME].__setitem__("cagr", 0.104)),
            ("K2_beats_all_subperiods", lambda m, sm, sp: m["P"]["1978-01..1991-12"].__setitem__("cagr", 0.099)),
            ("K3_drawdown", lambda m, sm, sp: m["P"][clean_spy.RECENT_PERIOD_NAME].__setitem__("max_drawdown", -0.50)),
            ("K4_sharpe_and_ir", lambda m, sm, sp: m["P"][clean_spy.FULL_PERIOD_NAME].__setitem__("ir", 0.29)),
            ("K5_null_and_junk", lambda m, sm, sp: m["Junk"][clean_spy.FULL_PERIOD_NAME].__setitem__("cagr", 0.095)),
            ("K6_cost_stress", lambda m, sm, sp: sp.__setitem__(clean_spy.RECENT_PERIOD_NAME, 0.099)),
            ("K7_no_dead_sleeve", lambda m, sm, sp: sm["S_b"].__setitem__("cagr", 0.099)),
        ]
        k_keys = [c[0] for c in cases]
        for expected_fail, mutate in cases:
            m, sm, p95p, p95op, sp, sop = _passing_kill_inputs()
            mutate(m, sm, sp)
            r = clean_spy.evaluate_kill_tests(m, sm, p95p, p95op, sp, sop)
            failed = [k for k in k_keys if not r["tests"][k]]
            self.assertEqual(failed, [expected_fail], expected_fail)
            self.assertFalse(r["tests"]["passed"])
            self.assertIsNone(r["candidate"])

    def test_report_contains_survivorship_note_and_uc_uses_7_groups(self):
        self.assertEqual(len(clean_spy.NI_ALL), 7)
        self.assertEqual(clean_spy.NI_KEEP, ("<0", "Zero", "Lo 20", "Qnt 2", "Qnt 3"))
        self.assertEqual(clean_spy.NI_JUNK, ("Qnt 4", "Hi 20"))
        self.assertEqual(set(clean_spy.NI_KEEP) | set(clean_spy.NI_JUNK), set(clean_spy.NI_ALL))
        self.assertEqual(set(clean_spy.NI_KEEP) & set(clean_spy.NI_JUNK), set())

        m, sm, p95p, p95op, sp, sop = _passing_kill_inputs()
        kt = clean_spy.evaluate_kill_tests(m, sm, p95p, p95op, sp, sop)
        fake_res = {
            "eval_range": "1963-07..2005-12",
            "n_months": 510,
            "ni_equal_weight_fallback": True,
            "timing": [{"name": "OP", "skipped": False, "corr_prev": 0.99, "corr_same": 0.01, "lead": 0.98, "ok": True}],
            "metrics": m,
            "sleeve_metrics": sm,
            "stress_cagr_p": sp,
            "stress_cagr_op": sop,
            "null": {
                "n_draws": 1000,
                "seed": 20261223,
                "n_formation_years": 43,
                "p_summary": {k: 0.10 for k in ("p5", "p25", "p50", "p75", "p90", "p95", "p99")},
                "op_summary": {k: 0.10 for k in ("p5", "p25", "p50", "p75", "p90", "p95", "p99")},
                "p_percentile": 98.0,
                "op_percentile": 90.0,
            },
            **kt,
        }
        text = clean_spy.format_report(fake_res)
        self.assertIn(SURVIVORSHIP_NOTE, text)
        self.assertIn("EQUAL-WEIGHT FALLBACK", text)


if __name__ == "__main__":
    unittest.main()
