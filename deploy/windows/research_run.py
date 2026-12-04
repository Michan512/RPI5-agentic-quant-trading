"""
The scheduled research run's steps, run while keeping the laptop awake (owner 2026-12-04).

Called by research_session.cmd (which the "Quant research session" task starts). Windows is
asked to stay awake ("system required") for the whole run and released at the end, so the
3-minute idle sleep can't pause a session halfway through. No admin rights needed. Closing
the lid still sleeps the laptop: that's a user action Windows always honours.

    python deploy\\windows\\research_run.py <ideas> <budget_usd> [--dry-run]

Steps (each runs even if an earlier one failed, as before):
  1. fresh prices   2. drill round   3. research session   4. pending gate queue
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
from datetime import datetime

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def steps(ideas: str, budget: str) -> list[list[str]]:
    py = sys.executable
    return [
        [py, "-m", "research.data.fetcher"],
        [py, "-m", "research.agent.drill"],
        [py, "-m", "research.agent.session", "--ideas", ideas, "--budget-usd", budget],
        [py, "-m", "research.agent.pipeline", "--resume-pending"],
    ]


def keep_awake(on: bool) -> bool:
    """Ask Windows to stay awake (or release the request). Returns False if it wasn't possible."""
    if sys.platform != "win32":
        return False
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
    return ctypes.windll.kernel32.SetThreadExecutionState(flags) != 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    dry = "--dry-run" in args
    args = [a for a in args if a != "--dry-run"]
    if len(args) != 2:
        print(__doc__)
        return 2
    ideas, budget = args
    awake = keep_awake(True)
    print(f"[research_run] {datetime.now():%Y-%m-%d %H:%M} keep-awake {'on' if awake else 'NOT available'}", flush=True)
    worst = 0
    try:
        for cmd in steps(ideas, budget):
            print(f"[research_run] {' '.join(cmd[1:])}", flush=True)
            if dry:
                continue
            worst = max(worst, subprocess.run(cmd).returncode)
    finally:
        keep_awake(False)
        print(f"[research_run] {datetime.now():%Y-%m-%d %H:%M} done; keep-awake released", flush=True)
    return worst


if __name__ == "__main__":
    sys.exit(main())
