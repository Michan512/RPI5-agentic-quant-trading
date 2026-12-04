"""Tests for research.agent.dossier and its Session integration (synthetic data only)."""

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import research.strategies.vol_target as VT
from research.agent import config, dossier, session as session_mod
from research.agent.config import RESEARCHER, SessionBudget
from research.agent.llm import ScriptedClient
from research.agent.session import Session
from shared.strategy import PriceView, Strategy
from shared.universe import SURVIVORSHIP_NOTE, etf
from tests.test_agent import fake_run_job, free_ledger, metrics, proposal

GOOD = inspect.getsource(VT).replace('name = "vol_target_15"', 'name = "vol_target_test"')


def _synthetic_panel() -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2006-01-02", "2024-06-28")
    tickers = [etf("broad_index"), etf("short_bond")]
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0003, 0.01, size=(len(dates), len(tickers)))
    closes = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=tickers)
    vol = pd.DataFrame(1e6, index=dates, columns=tickers)
    return {
        "open": closes.copy(),
        "high": closes.copy(),
        "low": closes.copy(),
        "close": closes,
        "volume": vol,
    }


def _section(text: str, heading: str, next_heading: str | None) -> str:
    start = text.index(heading)
    if next_heading is None:
        return text[start:]
    end = text.index(next_heading, start + len(heading))
    return text[start:end]


class TestDossier(unittest.TestCase):
    def setUp(self):
        self.panel = _synthetic_panel()
        self.spy = etf("broad_index")
        self.shy = etf("short_bond")

    def test_build_contains_expected_content_and_no_holdout_dates(self):
        text = dossier.build(tickers=[self.spy], panel=self.panel)
        self.assertIn("PRICE DOSSIER", text)
        self.assertIn("broad_index", text)
        self.assertIn(SURVIVORSHIP_NOTE, text)
        for rule_name in (
            "buy and hold",
            "trailing stop 10%, back in after 1 month",
            "trailing stop 20%, back in after 1 month",
            "take profit +20%, back in after 1 month",
            "trend: hold above the 200-day average",
            "trend + trailing stop 10%",
        ):
            self.assertIn(rule_name, text)
        self.assertNotIn("2024", text)

    def test_holdout_rows_cannot_affect_output(self):
        text1 = dossier.build(tickers=[self.spy], panel=self.panel)
        panel2 = {k: df.copy() for k, df in self.panel.items()}
        for f in ("open", "high", "low", "close"):
            panel2[f].loc[panel2[f].index >= "2024-01-01"] *= 3.0
        text2 = dossier.build(tickers=[self.spy], panel=panel2)
        self.assertEqual(text1, text2)

    def test_exit_study_uses_research_only(self):
        text1 = dossier.build(tickers=[self.spy], panel=self.panel)
        panel2 = {k: df.copy() for k, df in self.panel.items()}
        mask = (panel2["close"].index >= "2020-01-01") & (panel2["close"].index <= "2023-12-31")
        factor = pd.Series(np.linspace(1.0, 2.0, int(mask.sum())), index=panel2["close"].index[mask])
        for f in ("open", "high", "low", "close"):
            panel2[f].loc[mask] = panel2[f].loc[mask].mul(factor, axis=0)
        text2 = dossier.build(tickers=[self.spy], panel=panel2)

        exit1 = _section(text1, "### Exit study", None)
        exit2 = _section(text2, "### Exit study", None)
        self.assertEqual(exit1, exit2)

        cal1 = _section(text1, "### Calendar years", "### Deepest drawdowns")
        cal2 = _section(text2, "### Calendar years", "### Deepest drawdowns")
        self.assertNotEqual(cal1, cal2)

    def test_drawdown_episodes(self):
        idx = pd.bdate_range("2020-01-01", periods=7)
        s = pd.Series([100.0, 120.0, 90.0, 130.0, 65.0, 70.0, 140.0], index=idx)
        eps = dossier._drawdown_episodes(s, n=5)
        self.assertEqual(len(eps), 2)
        self.assertAlmostEqual(eps[0]["depth"], -0.50)
        self.assertEqual(eps[0]["peak_date"], idx[3])
        self.assertEqual(eps[0]["trough_date"], idx[4])
        self.assertEqual(eps[0]["days_to_trough"], 1)
        self.assertEqual(eps[0]["days_to_recover"], 2)

        self.assertAlmostEqual(eps[1]["depth"], -0.25)
        self.assertEqual(eps[1]["peak_date"], idx[1])
        self.assertEqual(eps[1]["trough_date"], idx[2])
        self.assertEqual(eps[1]["days_to_trough"], 1)
        self.assertEqual(eps[1]["days_to_recover"], 1)

    def test_held_tickers_with_fake_registry(self):
        shy = self.shy

        class TinyShortBond(Strategy):
            name = "x"
            rebalance = "monthly"

            def target_weights(self, data: PriceView) -> pd.Series:
                return pd.Series({shy: 1.0})

        approved = [{"strategy": "x", "allocation": 1.0}]
        registry = {"x": TinyShortBond}

        with mock.patch.object(config, "RESEARCH_FOCUS", None):
            got = dossier.held_tickers(approved=approved, registry=registry, panel=self.panel)
        self.assertEqual(got, [self.shy])

        with mock.patch.object(config, "RESEARCH_FOCUS", "spy_timing"):
            got = dossier.held_tickers(approved=approved, registry=registry, panel=self.panel)
        self.assertEqual(got, sorted([self.shy, self.spy]))


class TestDossierSession(unittest.TestCase):
    RES = {"research": metrics(0.12, -0.3), "validation": metrics(0.15, -0.2)}

    def test_dossier_goes_into_idea_prompt_not_brief(self):
        logged = []
        client = ScriptedClient(RESEARCHER, free_ledger(), [proposal(GOOD), "lesson"])
        s = Session(
            client,
            SessionBudget(iterations=1, fix_attempts=1),
            data_dir=Path("."),
            run_job=fake_run_job({"vol_target_test": self.RES}),
            log_trial=lambda **kw: logged.append(kw) or 7,
            price_dossier=True,
        )
        with mock.patch.object(dossier, "build", return_value="PRICE DOSSIER test text"), \
             mock.patch.object(Session, "_report"):
            s.run()
        brief, propose = client.calls[0]
        self.assertIn("PRICE DOSSIER test text", propose)
        self.assertNotIn("PRICE DOSSIER test text", brief)
        self.assertTrue(logged[0]["extra"]["price_dossier"])

    def test_failed_dossier_does_not_stop_session(self):
        logged = []
        client = ScriptedClient(RESEARCHER, free_ledger(), [proposal(GOOD), "lesson"])
        with tempfile.TemporaryDirectory() as tmp:
            s = Session(
                client,
                SessionBudget(iterations=1, fix_attempts=1),
                data_dir=Path("."),
                run_job=fake_run_job({"vol_target_test": self.RES}),
                log_trial=lambda **kw: logged.append(kw) or 7,
                price_dossier=True,
            )
            with mock.patch.object(dossier, "build", side_effect=RuntimeError("boom")), \
                 mock.patch.object(session_mod, "SESSIONS_DIR", Path(tmp)):
                s.run()
            report = (Path(tmp) / f"{s.session_id}.md").read_text(encoding="utf-8")
        self.assertEqual(len(logged), 1)
        self.assertIn("skipped", s.dossier_status)
        self.assertNotIn("price_dossier", logged[0]["extra"])
        self.assertIn("Price dossier: skipped", report)


if __name__ == "__main__":
    unittest.main()
