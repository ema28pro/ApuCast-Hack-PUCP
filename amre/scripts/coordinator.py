"""Persistent, LLM-free coordinator: follows the active Kaggle job, collects it, launches the next queued one
(configs/queue.json) while the approved GPU budget allows, and stops cleanly when the queue is empty.
Usage: python coordinator.py ACTIVE_JOB [--dry-run]      Never submits predictions."""
import json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "results" / "coordinator.json"


def main():
    active = sys.argv[1]
    queue = ROOT / "configs" / "queue.json"
    if "--dry-run" in sys.argv:
        print("would follow", active, "then run", [j["name"] for j in json.loads(queue.read_text())] if queue.exists() else [])
        return
    failures = 0
    while active:
        STATE.write_text(json.dumps({"active": active, "since": time.strftime("%F %T")}))
        p = subprocess.run([sys.executable, "scripts/autopilot.py", active], cwd=ROOT, capture_output=True, text=True)
        try:
            summary = json.loads((ROOT / "results" / "autopilot.json").read_text())
            assert summary["finished"] == active and p.returncode == 0
        except Exception:
            failures += 1
            print(time.strftime("%F %T"), "autopilot failed", p.stderr[-800:], flush=True)
            if failures >= 5:
                break                                   # bounded retries, never an endless loop
            time.sleep(300 * failures)
            continue
        failures = 0
        print(time.strftime("%F %T"), json.dumps(summary)[:1500], flush=True)
        nxt = summary.get("next", {})
        active = nxt.get("name") if nxt.get("launched") else None
    STATE.write_text(json.dumps({"active": None, "stopped": time.strftime("%F %T"), "failures": failures}))


if __name__ == "__main__":
    main()
