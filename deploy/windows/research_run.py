"""
The scheduled research run's steps, run while keeping the laptop awake (owner 2026-12-04).

Called by research_session.cmd (which the "Quant research session" task starts). Windows is
asked to keep the system AND the display on for the whole run, released at the end. On this
laptop (Modern Standby) the display request is what matters: once the screen goes off, even
at the lock screen, the laptop drops into standby and network goes away (found 2026-12-05).
No admin rights needed. Closing the lid still sleeps the laptop: Windows always honours that.

Before any step runs, it waits up to 10 minutes for the network (Wi-Fi reconnects slowly
after standby). With no network it skips the whole run, so the drill can't record a round
as dirty just because the reviewers were unreachable.

    python deploy\\windows\\research_run.py <ideas> <budget_usd> [--dry-run]

Steps (each runs even if an earlier one failed, as before):
  1. fresh prices   2. drill round   3. research session   4. pending gate queue
"""

from __future__ import annotations

import ctypes
import socket
import subprocess
import sys
import time
from datetime import datetime

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002
NETWORK_HOSTS = ("query1.finance.yahoo.com", "api.anthropic.com")   # prices + the researcher
NETWORK_WAIT_S = 600
NO_NETWORK_EXIT = 3


def network_ready(hosts=NETWORK_HOSTS, wait_s: float = NETWORK_WAIT_S, every_s: float = 15,
                  resolve=socket.getaddrinfo, sleep=time.sleep) -> bool:
    """True once every host resolves (DNS works), retrying for up to wait_s seconds."""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            for h in hosts:
                resolve(h, 443)
            return True
        except OSError:
            if time.monotonic() >= deadline:
                return False
            sleep(every_s)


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
    flags = ES_CONTINUOUS | ((ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED) if on else 0)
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
        if not dry and not network_ready():
            print(f"[research_run] no network after {NETWORK_WAIT_S // 60} minutes: run skipped (nothing recorded); "
                  "it will run again at the next scheduled time", flush=True)
            return NO_NETWORK_EXIT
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
