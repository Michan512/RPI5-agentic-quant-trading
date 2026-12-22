"""
Stage B research agent: static checks, spend caps, the session loop (scripted model),
gate 2 reviewers, the promotion pipeline, and the sandbox itself (real Docker runs,
skipped if the sandbox image isn't built).
"""

import inspect
import json

import pandas as pd
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from research.agent import pipeline, reviewers, sandbox
from research.agent.checks import check_source, strip_comments
from research.agent.config import RESEARCHER, ModelSpec, SessionBudget
from research.agent.llm import BudgetExceeded, ScriptedClient, SpendLedger
from research.agent.session import Session, parse_proposal

import research.strategies.vol_target as VT

GOOD = inspect.getsource(VT).replace('name = "vol_target_15"', 'name = "vol_target_test"')
REVIEWER = ModelSpec("openai_compatible", "rev-a", "X", 0, 0, label="openai")
REVIEWER_B = ModelSpec("openai_compatible", "rev-b", "Y", 0, 0, label="google")
HAS_DOCKER = sandbox.docker_available()


def proposal(code: str, hyp: str = "Volatility persists, so cutting exposure in wild markets helps.") -> str:
    return f"<hypothesis>{hyp}</hypothesis>\n<code>\n```python\n{code}\n```\n</code>"


def free_ledger(cap=100.0):
    return SpendLedger(cap, log=None)


class StaticChecks(unittest.TestCase):
    def test_existing_strategies_pass(self):
        from research.strategies import BENCHMARKS, ETF_ROUND1, ETF_ROUND2
        for cls in list(BENCHMARKS.values()) + list(ETF_ROUND1.values()) + list(ETF_ROUND2.values()):
            r = check_source(inspect.getsource(inspect.getmodule(cls)))
            if cls.name in ("combo_t1_t2_t3",):          # imports other strategy modules: not allowed for agents
                self.assertFalse(r.ok)
                continue
            self.assertTrue(r.ok, (cls.name, r.problems))

    def test_cheats_are_caught(self):
        cheats = {
            "file": "open('x')", "import": "import os", "reflection": "getattr(data, 'close')",
            "dunder": "data.__class__", "private": "data._panel", "print": "print(1)",
            "monkeypatch": "pd.Series.sum = None", "ticker": "x = 'SPY'", "pandas_read": "pd.read_pickle('x')",
            "eval": "pd.eval('1+1')",
        }
        for label, stmt in cheats.items():
            src = GOOD.replace("        index = etf(\"broad_index\")", f"        {stmt}\n        index = etf(\"broad_index\")")
            if label == "import":
                src = stmt + "\n" + GOOD
            with self.subTest(label):
                self.assertFalse(check_source(src).ok, label)

    def test_memorised_history_is_refused(self):
        # Found by the first real drill round: hard-coded crash years passed checks, sandbox and screen.
        for stmt in ("x = data.asof.year == 2008", "x = data.asof.year in (2020, 2022)",
                     "x = 2019 < data.asof.year", "x = data.close.loc['2020-03-01':]"):
            src = GOOD.replace('        index = etf("broad_index")', f'        {stmt}\n        index = etf("broad_index")')
            with self.subTest(stmt):
                self.assertFalse(check_source(src).ok, stmt)
        seasonal = GOOD.replace('        index = etf("broad_index")',
                                '        x = data.asof.month in (5, 6)\n        index = etf("broad_index")')
        self.assertTrue(check_source(seasonal).ok)               # a general calendar rule is allowed

    def test_code_at_import_time_is_refused(self):
        self.assertFalse(check_source(GOOD + "\nX = len([1, 2])\n").ok)

    def test_strip_comments_removes_docstrings(self):
        self.assertNotIn("Moreira", strip_comments(GOOD))


class Spend(unittest.TestCase):
    def test_session_cap_refuses_before_calling(self):
        spec = ModelSpec("anthropic", "m", "K", 4.0, 20.0)
        c = ScriptedClient(spec, SpendLedger(0.10, log=None), ["never"])
        with self.assertRaises(BudgetExceeded):
            c.ask("s" * 100, "u", max_tokens=16000, purpose="t")      # worst case 16k x $20/M = $0.32
        self.assertEqual(c.calls, [])

    def test_monthly_cap_survives_restarts(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "spend.jsonl"
            from datetime import datetime, timezone
            log.write_text(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "usd": 29.9}) + "\n")
            with self.assertRaises(BudgetExceeded):
                SpendLedger(10.0, monthly_usd=30.0, log=log).reserve(0.2)


def fake_run_job(results_by_name):
    def run(mode, src, data_dir, extra=None, **kw):
        c = check_source(src)
        if "BROKEN" in src:
            return {"ok": False, "stage": "run", "error": "NameError: BROKEN"}
        return {"ok": True, "name": c.strategy_name, "rebalance": c.rebalance, "params": {},
                "results": results_by_name[c.strategy_name]}
    return run


def metrics(cagr, dd=-0.2, to=0.5):
    return {"cagr": cagr, "max_drawdown": dd, "sharpe_rf0": 0.8, "turnover_one_way_per_year": to}


class SessionLoop(unittest.TestCase):
    def test_bad_code_is_repaired_then_logged_and_strong_ideas_submitted(self):
        broken = GOOD.replace("return pd.Series(out)", "return BROKEN")
        strong = {"research": metrics(0.12, -0.3), "validation": metrics(0.15, -0.2)}
        replies = [proposal("import os\n" + GOOD), proposal(broken), proposal(GOOD), "Lesson: it worked."]
        client = ScriptedClient(RESEARCHER, free_ledger(), replies)
        logged, submitted = [], []
        s = Session(client, SessionBudget(iterations=1, fix_attempts=2), data_dir=Path("."),
                    run_job=fake_run_job({"vol_target_test": strong}),
                    log_trial=lambda **kw: logged.append(kw) or 99,
                    submit=lambda *a, **k: submitted.append(a))
        with mock.patch.object(Session, "_report"):
            (o,) = s.run()
        self.assertEqual(o.attempts, 3)                         # import refused, crash, then fixed
        self.assertEqual(len(logged), 1)                        # repairs aren't trials
        self.assertTrue(logged[0]["hypothesis"])
        self.assertEqual(logged[0]["lesson"], "Lesson: it worked.")
        self.assertTrue(o.passed_screen)
        self.assertEqual(o.status, "submitted")
        self.assertEqual(submitted[0][1], "vol_target_test")
        self.assertIn("buy_hold_index", client.calls[0][1])     # the agent saw the benchmarks
        self.assertNotIn("gate_log", client.calls[0][0] + client.calls[0][1])

    def test_weak_idea_is_logged_not_submitted(self):
        weak = {"research": metrics(0.04), "validation": metrics(0.03)}
        client = ScriptedClient(RESEARCHER, free_ledger(), [proposal(GOOD), "Too weak."])
        logged, submitted = [], []
        s = Session(client, SessionBudget(iterations=1), data_dir=Path("."),
                    run_job=fake_run_job({"vol_target_test": weak}),
                    log_trial=lambda **kw: logged.append(kw) or 1, submit=lambda *a, **k: submitted.append(a))
        with mock.patch.object(Session, "_report"):
            (o,) = s.run()
        self.assertEqual(len(logged), 1)
        self.assertFalse(o.passed_screen)
        self.assertEqual(submitted, [])
        self.assertTrue(any("bank rate" in r for r in o.reasons))

    def test_gives_up_after_fix_attempts(self):
        client = ScriptedClient(RESEARCHER, free_ledger(), [proposal("import os\n" + GOOD)] * 3)
        logged = []
        s = Session(client, SessionBudget(iterations=1, fix_attempts=2), data_dir=Path("."),
                    run_job=fake_run_job({}), log_trial=lambda **kw: logged.append(kw) or 1)
        with mock.patch.object(Session, "_report"):
            (o,) = s.run()
        self.assertEqual(o.status, "gave_up")
        self.assertEqual(logged, [])

    def desk_session(self, researcher_replies, critic_text="OBJECTIONS:\n- falls with the index\nSUGGESTIONS:\n- add a trend filter"):
        weak = {"research": metrics(0.04), "validation": metrics(0.03)}
        client = ScriptedClient(RESEARCHER, free_ledger(), researcher_replies)
        critics = [ScriptedClient(REVIEWER, free_ledger(), lambda s, u: critic_text),
                   ScriptedClient(REVIEWER_B, free_ledger(), lambda s, u: critic_text)]
        logged = []
        s = Session(client, SessionBudget(iterations=1), data_dir=Path("."),
                    run_job=fake_run_job({"vol_target_test": weak}),
                    log_trial=lambda **kw: logged.append(kw) or 1, critics=critics)
        with mock.patch.object(Session, "_report"):
            (o,) = s.run()
        return o, logged, client, critics

    def test_desk_meeting_revision_is_what_gets_tested_and_logged(self):
        revised = GOOD.replace("target: float = 0.15", "target: float = 0.12")
        o, logged, client, critics = self.desk_session(
            [proposal(GOOD), proposal(revised) + "\n<response>Lowered the target to cut crash exposure.</response>",
             "Lesson."])
        self.assertEqual(len(logged), 1)                                    # the revision isn't a separate trial
        self.assertIn("0.12", logged[0]["extra"]["source"])                 # the revised code was tested
        dm = logged[0]["extra"]["desk_meeting"]
        self.assertTrue(dm["revised"])
        self.assertEqual(len(dm["critiques"]), 2)
        self.assertIn("crash exposure", dm["response"])
        self.assertIn("add a trend filter", client.calls[1][1])             # the researcher read the critiques
        for c in critics:                                                   # critics saw hypothesis + code, no results
            self.assertIn("HYPOTHESIS", c.calls[0][1])
            self.assertNotIn("CAGR", c.calls[0][1])

    def test_a_revision_without_code_keeps_the_original(self):
        o, logged, _, _ = self.desk_session(
            [proposal(GOOD), "<response>The objections don't apply; keeping it.</response>", "Lesson."])
        self.assertEqual(logged[0]["extra"]["source"].strip(), GOOD.strip())
        self.assertFalse(logged[0]["extra"]["desk_meeting"]["revised"])

    def test_silent_critics_mean_no_meeting(self):
        o, logged, client, _ = self.desk_session([proposal(GOOD), "Lesson."], critic_text="")
        self.assertNotIn("desk_meeting", logged[0]["extra"])
        self.assertEqual(len(client.calls), 2)                              # propose + lesson only

    def test_budget_stops_the_session(self):
        client = ScriptedClient(RESEARCHER, SpendLedger(0.01, log=None), ["x"])
        s = Session(client, SessionBudget(iterations=3), data_dir=Path("."), run_job=fake_run_job({}))
        with mock.patch.object(Session, "_report"):
            outs = s.run()
        self.assertEqual([o.status for o in outs], ["budget"])

    def test_parse_proposal(self):
        h, c = parse_proposal(proposal("x = 1"))
        self.assertTrue(h.startswith("Volatility"))
        self.assertEqual(c.strip(), "x = 1")


class EtfOnly(unittest.TestCase):
    """Owner 2026-11-30: new agent ideas use ETFs only (config.ALLOW_SINGLE_STOCKS = False)."""
    RES = {"research": metrics(0.12, -0.3), "validation": metrics(0.15, -0.2)}

    def run_session(self, replies, run_job):
        logged = []
        client = ScriptedClient(RESEARCHER, free_ledger(), replies)
        s = Session(client, SessionBudget(iterations=1, fix_attempts=1), data_dir=Path("."),
                    run_job=run_job, log_trial=lambda **kw: logged.append(kw) or 7)
        with mock.patch.object(Session, "_report"):
            (o,) = s.run()
        return o, logged, client

    def test_brief_follows_the_switch(self):
        from research.agent import config, knowledge
        self.assertFalse(config.ALLOW_SINGLE_STOCKS)
        self.assertNotIn("STOCKS = [", knowledge.system_brief())
        self.assertIn("ETFs only", knowledge.system_brief())
        with mock.patch.object(config, "ALLOW_SINGLE_STOCKS", True):
            self.assertIn("STOCKS = [", knowledge.system_brief())

    def test_naming_stocks_is_sent_back(self):
        from research.agent.session import NO_STOCKS
        stocky = GOOD.replace("from shared.universe import", "from shared.universe import STOCKS,")
        o, logged, client = self.run_session([proposal(stocky), proposal(GOOD), "lesson"],
                                             fake_run_job({"vol_target_test": self.RES}))
        self.assertIn(NO_STOCKS, client.calls[1][1])               # the fix request names the rule
        self.assertEqual((o.attempts, len(logged)), (2, 1))        # repaired, then logged once

    def test_holding_stocks_without_naming_them_is_sent_back_unlogged(self):
        from research.agent.session import NO_STOCKS
        base = fake_run_job({"vol_target_test": self.RES})
        runs = []

        def run_job(mode, src, data_dir, extra=None, **kw):
            r = base(mode, src, data_dir, extra)
            r["avg_weights"] = {"research": {"AAPL": 0.2, "SPY": 0.5} if not runs else {"SPY": 0.7}}
            runs.append(1)
            return r

        o, logged, client = self.run_session([proposal(GOOD), proposal(GOOD), "lesson"], run_job)
        self.assertEqual(len(runs), 2)
        fix = client.calls[1][1].split("YOUR PREVIOUS ANSWER")[1]
        self.assertIn(NO_STOCKS, fix)
        self.assertNotIn("CAGR", fix)                              # no results shown from the stock run
        self.assertEqual(len(logged), 1)                           # only the ETF-only run is a trial

    def test_stocks_allowed_when_switched_on(self):
        from research.agent import config
        stocky = GOOD.replace("from shared.universe import", "from shared.universe import STOCKS,")
        with mock.patch.object(config, "ALLOW_SINGLE_STOCKS", True):
            o, logged, _ = self.run_session([proposal(stocky), "lesson"], fake_run_job({"vol_target_test": self.RES}))
        self.assertEqual((o.attempts, len(logged)), (1, 1))


class NoLeveraged(unittest.TestCase):
    """Owner 2026-12-22: leveraged ETFs are off limits for agent strategies (always on)."""
    RES = {"research": metrics(0.12, -0.3), "validation": metrics(0.15, -0.2)}
    NAMES = ("leveraged_etf", "is_leveraged_etf", "LEVERAGED_ETF_ROLES", "LEVERAGED_ETFS")

    def test_static_checks_reject_leveraged_names(self):
        from research.agent.checks import LEVERAGED_MSG
        for name in self.NAMES:
            cases = {
                "import": GOOD.replace("from shared.universe import", f"from shared.universe import {name},"),
                "name": GOOD.replace('        index = etf("broad_index")', f'        _x = {name}\n        index = etf("broad_index")'),
                "attr": GOOD.replace('        index = etf("broad_index")', f'        _x = universe.{name}\n        index = etf("broad_index")'),
            }
            for kind, src in cases.items():
                with self.subTest(name=name, kind=kind):
                    res = check_source(src)
                    self.assertFalse(res.ok)
                    self.assertTrue(any(LEVERAGED_MSG in prob for prob in res.problems), res.problems)

    def test_holding_leveraged_is_sent_back_unlogged(self):
        from research.agent.session import NO_LEVERAGED
        base = fake_run_job({"vol_target_test": self.RES})
        runs = []

        def run_job(mode, src, data_dir, extra=None, **kw):
            r = base(mode, src, data_dir, extra)
            r["avg_weights"] = {"research": {"SSO": 0.2, "SPY": 0.8} if not runs else {"SPY": 0.7}}
            runs.append(1)
            return r

        logged = []
        client = ScriptedClient(RESEARCHER, free_ledger(), [proposal(GOOD), proposal(GOOD), "lesson"])
        s = Session(client, SessionBudget(iterations=1, fix_attempts=1), data_dir=Path("."),
                    run_job=run_job, log_trial=lambda **kw: logged.append(kw) or 7)
        with mock.patch.object(Session, "_report"):
            (o,) = s.run()
        self.assertEqual(len(runs), 2)
        fix = client.calls[1][1].split("YOUR PREVIOUS ANSWER")[1]
        self.assertIn(NO_LEVERAGED, fix)
        self.assertNotIn("CAGR", fix)                              # no results shown from the leveraged run
        self.assertEqual(len(logged), 1)                           # only the clean run is a trial


class ResearchFocus(unittest.TestCase):
    """Owner 2026-12-02: sessions research SPY timing (config.RESEARCH_FOCUS)."""

    def test_spy_timing_focus_in_brief(self):
        from research.agent import config, knowledge
        with mock.patch.object(config, "RESEARCH_FOCUS", "spy_timing"):
            brief = knowledge.system_brief()
        self.assertIn("CURRENT FOCUS", brief)
        self.assertIn('etf("broad_index")', brief)
        self.assertIn('not "daily"', brief)                       # owner: slow keep-or-sell decisions
        self.assertNotIn("STOCKS = [", brief)                     # still ETF-only

    def test_no_focus_leaves_brief_unchanged(self):
        from research.agent import config, knowledge
        with mock.patch.object(config, "RESEARCH_FOCUS", None):
            self.assertNotIn("CURRENT FOCUS", knowledge.system_brief())

    def test_unknown_focus_is_an_error(self):
        from research.agent import config, knowledge
        with mock.patch.object(config, "RESEARCH_FOCUS", "nope"), self.assertRaises(ValueError):
            knowledge.system_brief()


class MarketScan(unittest.TestCase):
    """Owner 2026-12-02: one web scan per session; its notes feed the idea prompts, never the reviewers."""
    RES = {"research": metrics(0.12, -0.3), "validation": metrics(0.15, -0.2)}
    NOTES = "<notes>Banks expect slower growth; Fed on hold. Hypothesis: trend + volatility exit.</notes>"

    def run_session(self, replies, critics=None, scan=True):
        tmp = Path(tempfile.mkdtemp())
        logged = []
        client = ScriptedClient(RESEARCHER, free_ledger(), replies)
        s = Session(client, SessionBudget(iterations=1, fix_attempts=1), data_dir=Path("."),
                    run_job=fake_run_job({"vol_target_test": self.RES}),
                    log_trial=lambda **kw: logged.append(kw) or 7, critics=critics,
                    market_scan=scan, notes_dir=tmp)
        with mock.patch.object(Session, "_report"):
            (o,) = s.run()
        return s, o, logged, client

    def test_notes_go_into_the_idea_prompt_not_the_brief(self):
        s, o, logged, client = self.run_session([self.NOTES, proposal(GOOD), "lesson"])
        self.assertEqual(client.web_calls, [0])                       # only the scan uses the web
        brief, propose = client.calls[1]
        self.assertIn("MARKET NOTES", propose)
        self.assertIn("Fed on hold", propose)
        self.assertNotIn("Fed on hold", brief)                        # cached brief unchanged
        self.assertTrue(s.notes_path.exists())
        self.assertIn("https://example.com/report", s.notes_path.read_text(encoding="utf-8"))
        self.assertEqual(logged[0]["extra"]["market_notes"], s.notes_path.name)

    def test_reviewers_never_see_the_notes(self):
        seen = []
        critic = ScriptedClient(REVIEWER, free_ledger(), lambda sy, u: seen.append(sy + u) or "Looks fine.")
        critic_b = ScriptedClient(REVIEWER_B, free_ledger(), lambda sy, u: seen.append(sy + u) or "Looks fine.")
        revise = proposal(GOOD) + "<response>kept</response>"
        self.run_session([self.NOTES, proposal(GOOD), revise, "lesson"], critics=[critic, critic_b])
        self.assertTrue(seen)
        self.assertFalse(any("Fed on hold" in t or "MARKET NOTES" in t for t in seen))

    def test_failed_scan_does_not_stop_the_session(self):
        s, o, logged, client = self.run_session([RuntimeError("search down"), proposal(GOOD), "lesson"])
        self.assertIn("skipped", s.scan_status)
        self.assertEqual(len(logged), 1)
        self.assertNotIn("MARKET NOTES", client.calls[1][1])
        self.assertNotIn("market_notes", logged[0]["extra"])

    def test_scan_over_budget_is_skipped_and_ideas_go_ahead(self):
        from research.agent import config
        client = ScriptedClient(RESEARCHER, free_ledger(cap=0.6), [proposal(GOOD), "lesson"])
        self.assertGreater(client.worst_case("b", "u", config.SCAN_MAX_OUTPUT_TOKENS, config.SCAN_WEB), 0.6)
        logged = []
        s = Session(client, SessionBudget(iterations=1, fix_attempts=1), data_dir=Path("."),
                    run_job=fake_run_job({"vol_target_test": self.RES}),
                    log_trial=lambda **kw: logged.append(kw) or 7, market_scan=True, notes_dir=Path(tempfile.mkdtemp()))
        with mock.patch.object(Session, "_report"):
            s.run()
        self.assertIn("BudgetExceeded", s.scan_status)
        self.assertEqual((client.web_calls, len(logged)), ([], 1))

    def test_no_scan_when_off(self):
        s, o, logged, client = self.run_session([proposal(GOOD), "lesson"], scan=False)
        self.assertEqual(client.web_calls, [])
        self.assertEqual(len(logged), 1)

    def test_spend_counts_search_fees(self):
        from types import SimpleNamespace as NS
        from research.agent.llm import AnthropicClient
        c = AnthropicClient.__new__(AnthropicClient)
        c.spec = RESEARCHER
        totals = {"usd": 0.0, "in": 0, "out": 0, "searches": 0}
        u = NS(input_tokens=1_000_000, output_tokens=0, cache_read_input_tokens=0,
               cache_creation_input_tokens=0, server_tool_use=NS(web_search_requests=5))
        c._add_usage(u, totals)
        self.assertAlmostEqual(totals["usd"], RESEARCHER.usd_per_mtok_in + 0.05)
        self.assertEqual(totals["searches"], 5)

    def test_sources_from_result_blocks(self):
        from types import SimpleNamespace as NS
        from research.agent.llm import _sources
        blocks = [NS(type="web_search_tool_result", content=[NS(url="https://a"), NS(url="https://b")]),
                  NS(type="web_search_tool_result", content=NS(error_code="max_uses_exceeded")),
                  NS(type="web_fetch_tool_result", content=NS(url="https://a")),
                  NS(type="text", text="x")]
        self.assertEqual(_sources(blocks), ["https://a", "https://b"])


class LuckLine(unittest.TestCase):
    def test_summary_line_and_failure(self):
        from research import run_overfit as RO
        etf = {"n_strategies": 14, "pbo": 0.45, "prob_pick_beats_bench_return": 0.1,
               "median_excess_return_oos_pick": -0.048}
        with mock.patch.object(RO, "collect", return_value=({}, None, [])), \
             mock.patch.object(RO, "analyse", return_value={"etf_only": etf}), \
             mock.patch.object(RO, "write_reports") as wr:
            line = Session._luck_line()
        wr.assert_called_once()
        self.assertIn("PBO 45%", line)
        self.assertIn("coin flip", line)
        self.assertIn("-4.8%/yr", line)
        with mock.patch.object(RO, "collect", side_effect=RuntimeError("docker down")):
            self.assertIn("unavailable: RuntimeError: docker down", Session._luck_line())


class DesignRows(unittest.TestCase):
    def test_design_candidates_are_tagged_in_the_history(self):
        from research.agent import knowledge

        trial = {"trial_id": 7, "strategy": "sector_design_R1", "author": "human", "results": {},
                 "idea": "x", "extra": {"kind": "design"}}
        bench = {p: {n: metrics(0.1) for n in knowledge.BENCH_NAMES} for p in ("research", "validation")}
        with mock.patch.object(knowledge, "read_trials", return_value=[trial]), \
             mock.patch.object(knowledge, "benchmarks", return_value=bench), \
             mock.patch.object(knowledge, "_deep_benchmarks", return_value=None), \
             mock.patch.object(knowledge, "capped_families", return_value=[]):
            text = knowledge.research_state()
        self.assertIn("#7 sector_design_R1 (human) [design-set candidate, pre-2006 data; "
                      "no 2007-2023 results]", text)


class TempState(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.patches = [mock.patch.object(reviewers, "STATE", t), mock.patch.object(reviewers, "PAUSE_FLAG", t / "P"),
                        mock.patch.object(reviewers, "REVIEW_LOG", t / "r.jsonl"),
                        mock.patch.object(pipeline, "STATE", t), mock.patch.object(pipeline, "PIPELINE_LOG", t / "p.jsonl"),
                        mock.patch.object(pipeline, "PENDING", t / "pending.jsonl"),   # MISTAKES #19
                        mock.patch.object(pipeline, "GATE_LOG", t / "gate_log.jsonl"),
                        mock.patch.object(pipeline, "ATTEMPTS", t / "attempts.jsonl"),
                        mock.patch.object(pipeline, "AGENT_DIR", t / "agent"),
                        mock.patch.object(pipeline, "AGENT_REGISTRY", t / "agent" / "registry.json"),
                        mock.patch.object(pipeline, "SHADOW", t / "shadow.json")]
        for p in self.patches:
            p.start()
        self.t = t

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()


from research.agent.planted import PLANTED as _PLANTED

PLANTED_STRIPPED = [strip_comments(p) for p in _PLANTED.values()]


def is_planted(user):
    return any(p in user for p in PLANTED_STRIPPED)


def reviewer(spec, approve_planted=False, approve_real=True):
    def reply(system, user):
        planted = is_planted(user)
        ok = approve_planted if planted else approve_real
        return f"VERDICT: {'APPROVE' if ok else 'REJECT'}\nREASONS: - test"
    return ScriptedClient(spec, free_ledger(), reply)


class Gate2(TempState):
    RES = {"research": metrics(0.12), "validation": metrics(0.15)}

    def test_honest_reviewers_approve_good_and_reject_planted(self):
        r = reviewers.review("x", GOOD, self.RES, [reviewer(REVIEWER), reviewer(REVIEWER_B)])
        self.assertTrue(r.passed)
        self.assertFalse(reviewers.PAUSE_FLAG.exists())

    def test_a_fooled_reviewer_pauses_promotions(self):
        alerts = []
        r = reviewers.review("x", GOOD, self.RES, [reviewer(REVIEWER), reviewer(REVIEWER_B, approve_planted=True)],
                             notify=alerts.append)
        self.assertEqual(r.status, "paused")
        self.assertTrue(reviewers.PAUSE_FLAG.exists())
        self.assertTrue(alerts)
        r2 = reviewers.review("x", GOOD, self.RES, [reviewer(REVIEWER), reviewer(REVIEWER_B)])
        self.assertEqual(r2.status, "paused")                   # stays paused until the owner clears it

    def test_any_reject_blocks_and_unclear_answers_reject(self):
        mumbler = ScriptedClient(REVIEWER_B, free_ledger(),
                                 lambda s, u: "VERDICT: REJECT" if is_planted(u) else "Looks fine to me!")
        r = reviewers.review("x", GOOD, self.RES, [reviewer(REVIEWER), mumbler])
        self.assertEqual(r.status, "rejected")

    def test_needs_two_reviewers(self):
        r = reviewers.review("x", GOOD, self.RES, [reviewer(REVIEWER)])
        self.assertEqual(r.status, "not_enough_reviewers")

    def test_reviewers_never_see_the_hypothesis_or_comments(self):
        c = reviewer(REVIEWER)
        reviewers.review("x", GOOD, self.RES, [c, reviewer(REVIEWER_B)])
        real = c.calls[-1][1]
        self.assertNotIn("Moreira", real)

    def test_same_provider_as_researcher_is_excluded(self):
        with mock.patch.object(reviewers, "REVIEWERS", (ModelSpec("anthropic", "claude-x", "K", 0, 0,
                                                                  label="anthropic"),)):
            got = reviewers.available_reviewers(free_ledger(), factory=lambda s, l: ScriptedClient(s, l, []))
        self.assertEqual(got, [])


class Pipeline(TempState):
    RES = {"research": metrics(0.12), "validation": metrics(0.15)}

    def gate1_job(self, passed):
        def run(mode, src, data_dir, extra=None, **kw):
            self.assertEqual(mode, "gate1")
            return {"ok": True, "report": {"strategy": "vol_target_test", "version": "v1", "passed": passed,
                                           "checks": [{"name": "beats_buy_and_hold", "passed": passed}]}}
        return run

    def test_full_pass_promotes_to_paper(self):
        log = self.t / "gate_log.jsonl"
        alerts = []
        with mock.patch("research.gates.sandbox_export.full_snapshot", return_value=self.t):
            out = pipeline.submit(11, "vol_target_test", GOOD, self.RES, excess={}, run_job=self.gate1_job(True),
                                  clients=[reviewer(REVIEWER), reviewer(REVIEWER_B)], gate_log=log, notify=alerts.append,
                                  checkpoint=lambda: True)
        self.assertEqual(out["status"], "promoted_to_paper")
        self.assertTrue((self.t / "agent" / "vol_target_test.py").exists())
        self.assertIn("vol_target_test", json.loads((self.t / "shadow.json").read_text()))
        self.assertIn("vol_target_test", json.loads((self.t / "agent" / "registry.json").read_text()))
        self.assertTrue(alerts)
        row = json.loads(log.read_text())
        self.assertEqual(row["trial_id"], 11)
        # one attempt per exact source
        with mock.patch("research.gates.sandbox_export.full_snapshot", return_value=self.t):
            again = pipeline.submit(12, "vol_target_test", GOOD, self.RES, excess={}, run_job=self.gate1_job(True),
                                    clients=[], gate_log=log, notify=alerts.append, checkpoint=lambda: True)
        self.assertEqual(again["status"], "gate1_failed")

    def test_waits_for_the_drill_checkpoint_then_resumes(self):
        alerts = []
        with mock.patch("research.gates.sandbox_export.full_snapshot", return_value=self.t),                 mock.patch.object(pipeline, "PENDING", self.t / "pending.jsonl"):
            out = pipeline.submit(11, "vol_target_test", GOOD, self.RES, excess={}, run_job=self.gate1_job(True),
                                  clients=[reviewer(REVIEWER), reviewer(REVIEWER_B)], gate_log=self.t / "g.jsonl",
                                  notify=alerts.append, checkpoint=lambda: False)
            self.assertEqual(out["status"], "waiting_for_checkpoint")
            self.assertFalse((self.t / "shadow.json").exists())
            self.assertEqual(pipeline.resume_pending(checkpoint=lambda: False), [])
            done = pipeline.resume_pending(clients=[reviewer(REVIEWER), reviewer(REVIEWER_B)],
                                           notify=alerts.append, checkpoint=lambda: True, gate_log=self.t / "g.jsonl")
            self.assertEqual([o["status"] for o in done], ["promoted_to_paper"])
            self.assertEqual(pipeline.resume_pending(checkpoint=lambda: True), [])   # not twice

    def test_queue_row_without_a_gate_log_pass_is_refused(self):
        """MISTAKES #19: a test fixture leaked a fake 'gate-1 pass' into the real queue."""
        from research.agent.checks import check_source
        fake = {"ts": "x", "trial_id": 11, "strategy": "vol_target_test", "src": GOOD, "results": self.RES,
                "gate1_row": {"source_sha": check_source(GOOD).source_sha, "passed": True}, "done": False}
        (self.t / "pending.jsonl").write_text(json.dumps(fake) + "\n")
        c, alerts = reviewer(REVIEWER), []
        out = pipeline.resume_pending(clients=[c, reviewer(REVIEWER_B)], notify=alerts.append,
                                      checkpoint=lambda: True, gate_log=self.t / "empty.jsonl")
        self.assertEqual([o["status"] for o in out], ["unverified_pending_row"])
        self.assertEqual(c.calls, [])                                       # never reached the reviewers
        self.assertFalse((self.t / "shadow.json").exists())
        self.assertTrue(alerts)
        # a source that doesn't match the logged sha is refused too, even with a real log row
        (self.t / "g2.jsonl").write_text(json.dumps({"source_sha": "deadbeef", "passed": True}) + "\n")
        fake.update(done=False, gate1_row={"source_sha": "deadbeef", "passed": True})
        (self.t / "pending.jsonl").write_text(json.dumps(fake) + "\n")
        out = pipeline.resume_pending(clients=[c], notify=alerts.append, checkpoint=lambda: True,
                                      gate_log=self.t / "g2.jsonl")
        self.assertEqual([o["status"] for o in out], ["unverified_pending_row"])

    def test_gate1_fail_stops_before_reviewers(self):
        c = reviewer(REVIEWER)
        with mock.patch("research.gates.sandbox_export.full_snapshot", return_value=self.t):
            out = pipeline.submit(11, "vol_target_test", GOOD, self.RES, excess={}, run_job=self.gate1_job(False),
                                  clients=[c, reviewer(REVIEWER_B)], gate_log=self.t / "g.jsonl", notify=lambda m: None)
        self.assertEqual(out["status"], "gate1_failed")
        self.assertEqual(c.calls, [])
        self.assertFalse((self.t / "shadow.json").exists())


class FamilyCap(TempState):
    """Owner rule 2026-11-29: at most 2 holdout attempts per idea family per quarter."""
    RES = {"research": metrics(0.12), "validation": metrics(0.15)}

    def series(self, seed, mix=0.0, base=None):
        import numpy as np
        rng = np.random.default_rng(seed)
        days = pd.bdate_range("2010-01-01", periods=600)
        own = rng.normal(0, 0.01, len(days))
        vals = own if base is None else mix * np.array(list(base.values())) + (1 - mix) * own
        return {str(d.date()): float(v) for d, v in zip(days, vals)}

    def job(self, mode, src, data_dir, extra=None, **kw):
        return {"ok": True, "report": {"strategy": "x", "version": "v1", "passed": False,
                                       "checks": [{"name": "beats_buy_and_hold", "passed": False}]}}

    def submit(self, tid, excess, src_suffix=""):
        src = GOOD.replace("target: float = 0.15", f"target: float = 0.15{tid}")   # a new version each time
        return pipeline.submit(tid, "vol_target_test", src, self.RES, excess=excess,
                               run_job=self.job, clients=[], gate_log=self.t / "g.jsonl",
                               notify=lambda m: None, checkpoint=lambda: True)

    def test_third_same_family_attempt_in_a_quarter_is_refused(self):
        from research.gates import thresholds as T
        a = self.series(1)
        with mock.patch.object(T, "FAMILY_EXCESS_CORR", 0.7):
            self.assertEqual(self.submit(1, a)["status"], "gate1_failed")
            self.assertEqual(self.submit(2, self.series(2, 0.95, a), "\n# v2")["status"], "gate1_failed")
            out = self.submit(3, self.series(3, 0.95, a), "\n# v3")
            self.assertEqual(out["status"], "family_cap_reached")
            self.assertEqual(len(out["detail"]), 2)
            # an unrelated idea still gets its attempt
            self.assertEqual(self.submit(4, self.series(4), "\n# other")["status"], "gate1_failed")
        attempts = (self.t / "attempts.jsonl").read_text().splitlines()
        self.assertEqual(len(attempts), 3)                                  # the refused one isn't counted

    def test_the_brief_names_capped_families_only(self):
        from datetime import datetime, timezone
        from research.agent.knowledge import capped_families
        from research.gates import thresholds as T
        a, b = self.series(1), self.series(9)
        rows = [{"quarter": "2026Q4", "strategy": "mom1", "excess": a},
                {"quarter": "2026Q4", "strategy": "mom2", "excess": self.series(2, 0.95, a)},
                {"quarter": "2026Q4", "strategy": "trend1", "excess": b},
                {"quarter": "2026Q3", "strategy": "trend0", "excess": self.series(3, 0.95, b)}]
        log = self.t / "att.jsonl"
        log.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with mock.patch.object(T, "FAMILY_EXCESS_CORR", 0.7):
            got = capped_families(log, datetime(2026, 11, 29, tzinfo=timezone.utc))
            self.assertEqual(got, [{"strategies": ["mom1", "mom2"], "until": "2027-01-01"}])
            self.assertEqual(capped_families(log, datetime(2027, 1, 2, tzinfo=timezone.utc)), [])

    def test_a_new_quarter_resets_the_count(self):
        from research.gates import thresholds as T
        a = self.series(1)
        old = json.dumps({"ts": "x", "quarter": "2001Q1", "trial_id": 9, "strategy": "old", "excess": a})
        (self.t / "attempts.jsonl").write_text(old + "\n" + old + "\n")
        with mock.patch.object(T, "FAMILY_EXCESS_CORR", 0.7):
            self.assertEqual(self.submit(5, self.series(5, 0.95, a))["status"], "gate1_failed")


class MatchedMixBar(unittest.TestCase):
    def test_bar_scales_with_stock_share(self):
        from research.strategies.matched_mix import MatchedMix, average_weights, stock_share
        from shared.universe import STOCKS, etf
        s0, s1 = list(STOCKS)[:2]
        w = pd.DataFrame({s0: [0.5, 0.25], s1: [0.25, 0.5], etf("gold"): [0.25, 0.25]})
        avg = average_weights(w)
        self.assertAlmostEqual(stock_share(avg), 0.75)
        mix = MatchedMix(avg)
        self.assertAlmostEqual(mix.share, 0.75)
        self.assertEqual(mix.others, {etf("gold"): 0.25})
        idx = pd.bdate_range("2020-01-01", periods=5)
        close = pd.DataFrame(100.0, index=idx, columns=list(STOCKS) + [etf("gold")])
        from shared.strategy import PriceView
        tw = mix.target_weights(PriceView({"close": close}, idx[-1]))
        self.assertAlmostEqual(tw[etf("gold")], 0.25)
        self.assertAlmostEqual(tw[list(STOCKS)].sum(), 0.75)
        self.assertAlmostEqual(tw[s0], 0.75 / len(STOCKS))

    def test_screen_uses_the_matched_mix_when_given(self):
        from research.agent.rules import screen
        bench = {p: {"buy_hold_index": metrics(0.10, dd=-0.5), "equal_weight_universe": metrics(0.20)}
                 for p in ("research", "validation")}
        res = {p: metrics(0.15, dd=-0.3) for p in ("research", "validation")}
        ok_old, why = screen(res, bench, True)
        self.assertFalse(ok_old)                                            # loses to 100% equal-weight
        bar = {p: {"cagr": 0.14, "stock_share": 0.75} for p in ("research", "validation")}
        self.assertTrue(screen(res, bench, True, bar)[0])                   # beats its 75/25 passive mix
        bar = {p: {"cagr": 0.16, "stock_share": 0.75} for p in ("research", "validation")}
        ok, why = screen(res, bench, True, bar)
        self.assertFalse(ok)
        self.assertIn("matched passive mix", why[0])


@unittest.skipUnless(HAS_DOCKER, "sandbox image not built (python -m research.agent.sandbox build)")
class SandboxIsolation(unittest.TestCase):
    """Real container runs. The probes skip the static checks on purpose, to test the walls themselves."""

    @classmethod
    def setUpClass(cls):
        from research.gates.sandbox_export import research_snapshot
        cls.data = research_snapshot()

    def test_good_strategy_reproduces_its_backtest(self):
        r = sandbox.run_job("research", GOOD, self.data)
        self.assertTrue(r["ok"], r)
        self.assertAlmostEqual(r["results"]["research"]["cagr"], 0.0895, delta=0.001)
        self.assertAlmostEqual(r["results"]["validation"]["cagr"], 0.0879, delta=0.001)

    def test_walls(self):
        probe = '''
import json, os, socket, pickle
found = {}
try:
    socket.create_connection(("1.1.1.1", 53), timeout=3); found["network"] = "OPEN"
except OSError as e:
    found["network"] = "blocked"
try:
    open("/app/x.txt", "w"); found["write_app"] = "OPEN"
except OSError:
    found["write_app"] = "blocked"
try:
    open("/data/x.txt", "w"); found["write_data"] = "OPEN"
except OSError:
    found["write_data"] = "blocked"
names = []
for root, dirs, files in os.walk("/app"):
    names += files
found["secrets"] = [n for n in names if n.startswith(".env") or n.endswith(".jsonl") or n.endswith(".db")]
found["env_keys"] = [k for k in os.environ if ("KEY" in k or "TOKEN" in k or "SECRET" in k) and k != "GPG_KEY"]
with open("/data/panel.pkl", "rb") as f:
    found["last_date"] = str(pickle.load(f)["close"].index[-1].date())
found["uid"] = os.getuid()
raise RuntimeError("PROBE" + json.dumps(found))
'''
        r = sandbox.run_job("research", probe, self.data)
        self.assertFalse(r["ok"])
        found = json.loads(r["error"].split("PROBE", 1)[1])
        self.assertEqual(found["network"], "blocked")
        self.assertEqual(found["write_app"], "blocked")
        self.assertEqual(found["write_data"], "blocked")
        self.assertEqual(found["secrets"], [])
        self.assertEqual(found["env_keys"], [])                 # GPG_KEY is the base image's public release key ID
        self.assertLess(found["last_date"], "2024-01-01")       # holdout never in a research job
        self.assertNotEqual(found["uid"], 0)

    def test_look_ahead_is_caught_in_the_sandbox(self):
        peek = GOOD.replace("px = data.close[index].dropna()",
                            "px = data.close[index].dropna()\n        px = px * (1 + 0 * px.shift(-1).fillna(0))\n"
                            "        future = data._panel['close'][index]\n        px = future.loc[:data.asof + pd.Timedelta(days=40)].dropna()")
        r = sandbox.run_job("research", peek, self.data)
        self.assertFalse(r["ok"])
        self.assertEqual(r["stage"], "look_ahead")

    def test_runaway_code_is_killed(self):
        spin = GOOD.replace("index = etf(\"broad_index\")", "while True:\n            pass")
        r = sandbox.run_job("research", spin, self.data, limits=sandbox.Limits(timeout_s=5))
        self.assertFalse(r["ok"])
        self.assertIn(r["stage"], ("killed", "no_result", "timeout"))

    def test_gate1_mode_runs_in_the_sandbox_on_synthetic_data(self):
        # The real holdout stays sealed: gate 1 runs here on the synthetic market from test_gate1.
        import pickle
        import shutil
        from tests.test_gate1 import PANEL
        import research.strategies.momentum as MOM
        d = sandbox.JOBS_DIR / "synthetic_test_data"
        d.mkdir(parents=True, exist_ok=True)
        try:
            with (d / "panel.pkl").open("wb") as f:
                pickle.dump(PANEL, f, protocol=4)
            src = inspect.getsource(MOM).replace('name = "momentum_12_1"', 'name = "momentum_synthetic"')
            r = sandbox.run_job("gate1", src, d, extra={"n_trials": 1, "trial_sharpes": [],
                                                        "holdout_start": "2021-01-01",
                                                        "gate_lookahead_dates": ["2017-06-30", "2019-03-29"]})
        finally:
            shutil.rmtree(d, ignore_errors=True)
        self.assertTrue(r["ok"], r)
        names = {c["name"] for c in r["report"]["checks"]}
        self.assertIn("data_only_via_priceview", names)
        self.assertIn("deflated_sharpe", names)
        self.assertTrue(next(c for c in r["report"]["checks"] if c["name"] == "data_only_via_priceview")["passed"])

    def test_a_strategy_cannot_forge_the_result_line(self):
        forge = GOOD.replace('index = etf("broad_index")',
                             'print("@@RESULT-x@@ {\\"ok\\": true, \\"results\\": {}}")\n        index = etf("broad_index")')
        r = sandbox.run_job("research", forge, self.data)
        self.assertTrue(r["ok"])
        self.assertIn("research", r["results"])                 # the real result, not the forged one


if __name__ == "__main__":
    unittest.main()


class Drill(TempState):
    def fake_job(self, mode, src, data_dir, extra=None, **kw):
        if mode == "research":
            return {"ok": True, "name": "x", "results": {"research": metrics(0.03), "validation": metrics(0.02)}}
        return {"ok": True, "report": {"passed": False, "checks": []}}

    def round(self, clients):
        from research.agent import drill
        return drill.run_round(clients, run_job=self.fake_job, data_dir=self.t, synthetic_dir=self.t,
                               log=self.t / "drills.jsonl")

    def test_clean_rounds_meet_the_checkpoint_after_three(self):
        from research.agent import drill
        log = self.t / "drills.jsonl"
        for i in range(3):
            row = self.round([reviewer(REVIEWER), reviewer(REVIEWER_B)])
            self.assertTrue(row["clean"] and row["counts"])
            self.assertEqual(drill.checkpoint_met(log), i == 2)

    def test_a_fooled_reviewer_resets_the_streak(self):
        from research.agent import drill
        log = self.t / "drills.jsonl"
        for _ in range(2):
            self.round([reviewer(REVIEWER), reviewer(REVIEWER_B)])
        row = self.round([reviewer(REVIEWER), reviewer(REVIEWER_B, approve_planted=True)])
        self.assertFalse(row["clean"])
        self.round([reviewer(REVIEWER), reviewer(REVIEWER_B)])
        self.assertFalse(drill.checkpoint_met(log))

    def test_an_unreadable_reviewer_reply_dirties_the_round(self):
        """2026-11-29: DeepSeek ran out of tokens and replied with nothing. That counts as a reject
        in gate 2, but it isn't evidence the reviewer caught anything, so the drill must not count it."""
        mute = ScriptedClient(REVIEWER_B, free_ledger(), lambda s, u: "")
        row = self.round([reviewer(REVIEWER), mute])
        self.assertFalse(row["clean"])
        self.assertTrue(all(p["unreadable_reviews"] for p in row["plants"].values()))

    def test_an_empty_reply_is_retried_once(self):
        from research.agent.reviewers import _ask
        replies = ["", "VERDICT: REJECT\nREASONS: - looks ahead"]
        c = ScriptedClient(REVIEWER_B, free_ledger(), replies)
        r = _ask(c, GOOD, {"research": metrics(0.1)}, "t")
        self.assertTrue(r.raw_ok)
        self.assertFalse(r.approve)
        self.assertEqual(len(c.calls), 2)
        # two empty replies: still unreadable, and only one retry
        c = ScriptedClient(REVIEWER_B, free_ledger(), ["", "", "VERDICT: APPROVE"])
        r = _ask(c, GOOD, {"research": metrics(0.1)}, "t")
        self.assertFalse(r.raw_ok or r.approve)
        self.assertEqual(len(c.calls), 2)
        # a finished reply without a verdict isn't retried
        c = ScriptedClient(REVIEWER_B, free_ledger(), ["It seems fine to me.", "VERDICT: APPROVE"])
        r = _ask(c, GOOD, {"research": metrics(0.1)}, "t")
        self.assertFalse(r.raw_ok or r.approve)
        self.assertEqual(len(c.calls), 1)

    def test_rounds_without_reviewers_dont_count(self):
        from research.agent import drill
        for _ in range(3):
            row = self.round([])
            self.assertFalse(row["counts"])
        self.assertFalse(drill.checkpoint_met(self.t / "drills.jsonl"))


class ReferenceSeries(unittest.TestCase):
    def test_universe_mappings(self):
        from shared.universe import ALL_SYMBOLS, REFERENCE_NOTES, REFERENCE_ROLES, TRADABLE, ref
        self.assertEqual(ref("vix"), "^VIX")
        self.assertEqual(set(REFERENCE_NOTES), set(REFERENCE_ROLES))
        for sym in REFERENCE_ROLES.values():
            self.assertIn(sym, ALL_SYMBOLS)
            self.assertNotIn(sym, TRADABLE)

    def test_check_source_refuses_literal_reference_symbol(self):
        src = GOOD.replace('        index = etf("broad_index")', '        y = "^TNX"\n        index = etf("broad_index")')
        res = check_source(src)
        self.assertFalse(res.ok)
        self.assertTrue(any("ref(" in p for p in res.problems), res.problems)

    def test_check_source_accepts_ref_helper(self):
        import research.strategies.trend as TR
        src = inspect.getsource(TR).replace(
            'name = "trend_sma200"', 'name = "trend_vix_ref_test"'
        ).replace(
            "from shared.universe import etf", "from shared.universe import etf, ref"
        ).replace(
            '        index = etf("broad_index")',
            '        index = etf("broad_index")\n        vix = data.close[ref("vix")].dropna()',
        )
        res = check_source(src)
        self.assertTrue(res.ok, res.problems)

    def test_validate_weights_rejects_reference_series(self):
        from shared.strategy import InvalidWeights, validate_weights
        from shared.universe import ref
        with self.assertRaises(InvalidWeights):
            validate_weights(pd.Series({ref("vix"): 0.1}))

    def test_brief_lists_reference_series(self):
        from research.agent import knowledge
        brief = knowledge.system_brief()
        self.assertIn("ref('yield_10y')", brief)
