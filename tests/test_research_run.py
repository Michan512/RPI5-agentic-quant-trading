"""The scheduled research run's launcher (deploy/windows/research_run.py): same four steps, in order,
and the keep-awake request is always released."""

import importlib.util
import unittest
from pathlib import Path
from unittest import mock

PATH = Path(__file__).resolve().parents[1] / "deploy" / "windows" / "research_run.py"
spec = importlib.util.spec_from_file_location("research_run", PATH)
RR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RR)


class ResearchRun(unittest.TestCase):
    def test_steps_in_order(self):
        mods = [s[2] for s in RR.steps("10", "6")]
        self.assertEqual(mods, ["research.data.fetcher", "research.agent.drill", "research.agent.session",
                                "research.agent.pipeline"])
        self.assertIn("--budget-usd", RR.steps("10", "6")[2])

    def test_runs_every_step_and_releases_keep_awake_even_on_failure(self):
        calls, awake = [], []
        with mock.patch.object(RR, "keep_awake", side_effect=lambda on: awake.append(on) or True), \
             mock.patch.object(RR.subprocess, "run", side_effect=lambda cmd: calls.append(cmd) or
                               mock.Mock(returncode=1 if "research.agent.drill" in cmd else 0)):
            code = RR.main(["10", "6"])
        self.assertEqual(len(calls), 4)          # a failed drill doesn't skip the session
        self.assertEqual(code, 1)
        self.assertEqual(awake, [True, False])

    def test_no_network_skips_every_step(self):
        calls = []
        with mock.patch.object(RR, "keep_awake", return_value=True), \
             mock.patch.object(RR, "network_ready", return_value=False), \
             mock.patch.object(RR.subprocess, "run", side_effect=lambda cmd: calls.append(cmd)):
            self.assertEqual(RR.main(["10", "6"]), RR.NO_NETWORK_EXIT)
        self.assertEqual(calls, [])              # no drill round can be recorded as dirty

    def test_network_ready_retries_until_dns_works(self):
        tries = iter([OSError("no dns"), OSError("no dns"), None, None])

        def resolve(host, port):
            e = next(tries)
            if e:
                raise e
        self.assertTrue(RR.network_ready(wait_s=60, resolve=resolve, sleep=lambda s: None))
        self.assertFalse(RR.network_ready(wait_s=0, resolve=lambda h, p: (_ for _ in ()).throw(OSError()),
                                          sleep=lambda s: None))

    def test_bad_arguments(self):
        self.assertEqual(RR.main(["10"]), 2)


if __name__ == "__main__":
    unittest.main()
