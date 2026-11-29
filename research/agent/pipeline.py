"""
Promotion pipeline for agent submissions (proposal, "Promotion gates"; automatic:
"you are notified, not asked").

  gate 1   fixed checks on the holdout, run INSIDE the sandbox with the full snapshot.
           One attempt per exact source. Appended to research/gates/gate_log.jsonl.
  checkpoint  agent strategies can't be promoted until the stage B drill has had 3 clean
           rounds (research/agent/drill.py). Until then a gate 1 pass waits in
           state/pending.jsonl; `python -m research.agent.pipeline --resume-pending`
           continues them once it's met.
  gate 2   reviewer agents from other providers (research/agent/reviewers.py)
  promote  the code is filed as research/strategies/agent/<name>.py, registered, and
           added to live/shadow.json. That starts its gate 3 paper period on the Pi
           once the owner commits and tags a live-v* release (the Pi only pulls).
           Going live later still needs gate 3 (3 months of paper record).

The agent never sees anything from this module: no gate results, no review text.
Outcomes go to research/agent/state/pipeline.jsonl and, for promotions and pauses,
to the owner's alert channel.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from research.agent import sandbox
from research.agent.checks import check_source
from research.agent.llm import SpendLedger
from research.agent.reviewers import available_reviewers, review

REPO = Path(__file__).resolve().parents[2]
STATE = Path(__file__).resolve().parent / "state"
PIPELINE_LOG = STATE / "pipeline.jsonl"
PENDING = STATE / "pending.jsonl"          # passed gate 1 while the drill checkpoint wasn't met yet
ATTEMPTS = STATE / "attempts.jsonl"        # every gate-1 attempt with its quarter + excess returns (family cap)
GATE_LOG = REPO / "research" / "gates" / "gate_log.jsonl"
AGENT_DIR = REPO / "research" / "strategies" / "agent"
AGENT_REGISTRY = AGENT_DIR / "registry.json"
SHADOW = REPO / "live" / "shadow.json"
REVIEW_BUDGET_USD = 2.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _record(row: dict) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    with PIPELINE_LOG.open("a") as f:
        f.write(json.dumps({"ts": _now(), **row}, default=str) + "\n")


def _notify(msg: str) -> None:
    try:
        from live.notify import Notifier
        Notifier().send(msg)
    except Exception:
        pass


def already_attempted(source_sha: str, log: Path = GATE_LOG) -> bool:
    if not log.exists():
        return False
    return any(json.loads(l).get("source_sha") == source_sha for l in log.read_text().splitlines() if l.strip())


def run_gate1(name: str, src: str, trial_id: int, run_job=sandbox.run_job, log: Path = GATE_LOG) -> dict:
    from research.gates.gate1 import _trial_sharpes_daily
    from research.gates.sandbox_export import full_snapshot
    from research.trials.log import trial_count

    sha = check_source(src).source_sha
    if already_attempted(sha, log):
        return {"ok": False, "stage": "already_attempted", "error": "this exact code already took gate 1"}
    r = run_job("gate1", src, full_snapshot(),
                extra={"n_trials": max(trial_count(), 1), "trial_sharpes": _trial_sharpes_daily()})
    row = {"timestamp": _now(), "author": "agent", "trial_id": trial_id, "source_sha": sha, "strategy": name}
    if r.get("ok"):
        row.update(r["report"])
    else:
        row.update({"passed": False, "error": f"{r.get('stage')}: {r.get('error')}"})
    with log.open("a") as f:                              # every attempt is logged, pass or fail
        f.write(json.dumps(row, default=str) + "\n")
    return {"ok": bool(r.get("ok")), "passed": bool(row.get("passed")), "row": row}


def promote(name: str, src: str, trial_id: int, gate1_row: dict, reviews: list) -> Path:
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    path = AGENT_DIR / f"{name}.py"
    header = (f"# Agent-written strategy, promoted {_now()[:10]}: trial {trial_id}, gate 1 version "
              f"{gate1_row.get('version')}, gate 2 approved by {', '.join(r.reviewer for r in reviews)}.\n"
              f"# Paper period (gate 3) starts when this is deployed to the Pi. Do not edit: any change is a new version.\n")
    path.write_text(header + src, encoding="utf-8")
    reg = json.loads(AGENT_REGISTRY.read_text()) if AGENT_REGISTRY.exists() else []
    if name not in reg:
        reg.append(name)
    AGENT_REGISTRY.write_text(json.dumps(reg, indent=1) + "\n")
    shadows = json.loads(SHADOW.read_text()) if SHADOW.exists() else []
    if name not in shadows:
        shadows.append(name)
        SHADOW.write_text(json.dumps(shadows) + "\n")
    return path


def _quarter(ts: datetime | None = None) -> str:
    ts = ts or datetime.now(timezone.utc)
    return f"{ts.year}Q{(ts.month - 1) // 3 + 1}"


def _excess_corr(a: dict, b: dict) -> float:
    import pandas as pd

    x, y = pd.Series(a, dtype=float), pd.Series(b, dtype=float)
    both = x.index.intersection(y.index)
    if len(both) < 250:
        return float("nan")
    return float(x[both].corr(y[both]))


def same_family_attempts(excess: dict, quarter: str, attempts_log: Path | None = None) -> list[dict]:
    """Earlier gate-1 attempts this quarter whose excess-over-SPY returns (research +
    validation only) correlate with this one at FAMILY_EXCESS_CORR or more."""
    from research.gates import thresholds as T

    log = attempts_log if attempts_log is not None else ATTEMPTS
    if T.FAMILY_EXCESS_CORR is None or not excess or not log.exists():
        return []
    out = []
    for row in map(json.loads, (l for l in log.read_text().splitlines() if l.strip())):
        if row.get("quarter") != quarter:
            continue
        c = _excess_corr(excess, row.get("excess") or {})
        if c == c and c >= T.FAMILY_EXCESS_CORR:          # c == c filters NaN
            out.append({"trial_id": row.get("trial_id"), "strategy": row.get("strategy"), "corr": round(c, 3)})
    return out


def _record_attempt(trial_id: int, name: str, excess: dict, quarter: str, attempts_log: Path | None = None) -> None:
    log = attempts_log if attempts_log is not None else ATTEMPTS
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(json.dumps({"ts": _now(), "quarter": quarter, "trial_id": trial_id, "strategy": name,
                            "excess": excess or {}}) + "\n")


def _excess_for(src: str, run_job) -> dict:
    """Excess-over-SPY daily returns on research + validation, from a sandbox research run."""
    from research.gates.sandbox_export import research_snapshot

    r = run_job("research", src, research_snapshot())
    return (r.get("excess_returns") or {}) if r.get("ok") else {}


def submit(trial_id: int, name: str, src: str, results: dict, run_job=sandbox.run_job, clients=None,
           gate_log: Path = GATE_LOG, notify=_notify, checkpoint=None, excess: dict | None = None,
           attempts_log: Path | None = None) -> dict:
    from research.gates import thresholds as T

    # Owner rule 2026-11-29: at most N holdout attempts per idea family per quarter.
    quarter = _quarter()
    if excess is None:
        excess = _excess_for(src, run_job)
    family = same_family_attempts(excess, quarter, attempts_log)
    if len(family) >= T.FAMILY_MAX_ATTEMPTS_PER_QUARTER:
        out = {"trial_id": trial_id, "strategy": name, "status": "family_cap_reached", "detail": family}
        _record(out)
        notify(f"Stage B: {name} (trial {trial_id}) passed the screen, but its idea family already used "
               f"{len(family)} holdout attempts in {quarter} ({', '.join(str(f['strategy']) for f in family)}); "
               f"not submitted to gate 1.")
        return out
    g1 = run_gate1(name, src, trial_id, run_job=run_job, log=gate_log)
    if g1.get("ok") or g1.get("row"):                      # the holdout was used: count the attempt
        _record_attempt(trial_id, name, excess, quarter, attempts_log)
    if not g1.get("passed"):
        out = {"trial_id": trial_id, "strategy": name, "status": "gate1_failed",
               "detail": g1.get("error") or [c["name"] for c in g1["row"].get("checks", []) if not c["passed"]]}
        _record(out)
        return out
    if checkpoint is None:
        from research.agent.drill import checkpoint_met
        checkpoint = checkpoint_met
    if not checkpoint():
        STATE.mkdir(parents=True, exist_ok=True)
        with PENDING.open("a") as f:
            f.write(json.dumps({"ts": _now(), "trial_id": trial_id, "strategy": name, "src": src,
                                "results": results, "gate1_row": g1["row"], "done": False}, default=str) + "\n")
        out = {"trial_id": trial_id, "strategy": name, "status": "waiting_for_checkpoint"}
        _record(out)
        notify(f"Stage B: {name} passed gate 1 but waits for the drill checkpoint (3 clean rounds of "
               f"python -m research.agent.drill), then python -m research.agent.pipeline --resume-pending")
        return out
    return _gate2_and_promote(trial_id, name, src, results, g1["row"], clients, notify)


def _gate2_and_promote(trial_id, name, src, results, gate1_row, clients, notify) -> dict:
    if clients is None:
        clients = available_reviewers(SpendLedger(REVIEW_BUDGET_USD, session_id=f"review-{trial_id}"))
    g2 = review(name, src, results, clients, notify=notify)
    if not g2.passed:
        out = {"trial_id": trial_id, "strategy": name, "status": f"gate2_{g2.status}", "detail": g2.detail,
               "reviews": [r.__dict__ for r in g2.reviews]}
        _record(out)
        if g2.status == "not_enough_reviewers":
            notify(f"Stage B: {name} passed gate 1 but is waiting for reviewers: {g2.detail}")
        return out
    path = promote(name, src, trial_id, gate1_row, g2.reviews)
    out = {"trial_id": trial_id, "strategy": name, "status": "promoted_to_paper", "file": str(path)}
    _record(out)
    notify(f"Stage B: {name} (trial {trial_id}) passed gates 1 and 2 and was added to the paper-trading "
           f"comparisons. Commit and tag a live-v* release to start its paper period on the Pi.")
    return out


def _verified_gate1_pass(row: dict, log: Path) -> bool:
    """A queued row is genuine only if its source hashes to the gate-1 record's sha AND the
    real gate log holds a passed attempt for that sha. Gate 1 always writes the log, so a
    queue row without one was not produced by gate 1 (MISTAKES #19: a test once leaked a
    fake row into the real queue)."""
    sha = (row.get("gate1_row") or {}).get("source_sha")
    if not sha or check_source(row.get("src", "")).source_sha != sha or not log.exists():
        return False
    return any(r.get("source_sha") == sha and r.get("passed") is True
               for r in map(json.loads, (l for l in log.read_text().splitlines() if l.strip())))


def resume_pending(clients=None, notify=_notify, checkpoint=None, gate_log: Path | None = None) -> list[dict]:
    """Continue gate-1 passes that were waiting for the drill checkpoint."""
    if checkpoint is None:
        from research.agent.drill import checkpoint_met
        checkpoint = checkpoint_met
    if not PENDING.exists() or not checkpoint():
        return []
    log = gate_log if gate_log is not None else GATE_LOG
    rows = [json.loads(l) for l in PENDING.read_text().splitlines() if l.strip()]
    outs = []
    for row in rows:
        if row["done"]:
            continue
        if not _verified_gate1_pass(row, log):
            out = {"trial_id": row.get("trial_id"), "strategy": row.get("strategy"), "status": "unverified_pending_row"}
            _record(out)
            notify(f"Stage B: queued strategy {row.get('strategy')!r} has no matching gate-1 pass in the gate log; "
                   f"skipped and marked done. Check research/agent/state/pending.jsonl.")
            outs.append(out)
            row["done"] = True
            continue
        outs.append(_gate2_and_promote(row["trial_id"], row["strategy"], row["src"], row["results"],
                                       row["gate1_row"], clients, notify))
        row["done"] = True
    PENDING.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    return outs


if __name__ == "__main__":
    import sys
    if "--resume-pending" in sys.argv:
        for o in resume_pending():
            print(o["strategy"], o["status"])
    else:
        print(__doc__)
