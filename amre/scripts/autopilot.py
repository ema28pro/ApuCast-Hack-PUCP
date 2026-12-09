"""Deterministic event loop (no LLM): wait for the active Kaggle job, collect it, account its real GPU hours,
recombine models, launch the next queued job within budget, then exit so the director can review.
Queue: configs/queue.json = [{"name": "r3", "hours": 1.5, "config": "configs/round3.json", "resume": "r2"}]
Never submits predictions."""
import csv, json, subprocess, sys, time
from pathlib import Path
from kaggle_ctl import KAGGLE, ref, LOG

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*a):
    p = subprocess.run(list(map(str, a)), capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    return p.returncode, p.stdout + p.stderr


def wait(name, hours=6):
    end = time.time() + hours * 3600
    while time.time() < end:
        code, out = run(KAGGLE, "kernels", "status", ref(name))
        if code == 0 and "RUNNING" not in out and "QUEUED" not in out:
            return out.strip()
        time.sleep(120)
    return "TIMEOUT"


def collect(name):
    d = ROOT / "kaggle_output" / name; d.mkdir(parents=True, exist_ok=True)
    get = lambda pat: run(KAGGLE, "kernels", "output", ref(name), "-p", d, "-o", "--file-pattern", pat)
    get(r"(report\.json|submission.*\.csv|.*\.log|jobs/.*\.json|errors/.*|resumed\.txt|search\.json)")
    rep = d / "report.json"
    if not rep.exists():
        return None
    r = json.loads(rep.read_text())
    if r.get("members"):
        m = "|".join(dict.fromkeys(r["members"] + [r["best_single"]]))
        get(rf"(oof/({m})__.*\.npz|ckpt/({m})__full__s[0-9]/model\.pt.*)")
    return r


def account(name, actual):
    """Replace the worst-case reservation of a finished run by its real use (plus start-up overhead)."""
    rows = list(csv.DictReader(open(LOG)))
    for row in rows:
        if row["name"] == name:
            row["hours"] = round(actual + 0.05, 3)
    with open(LOG, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)


def main():
    active = sys.argv[1]
    summary = {"finished": active, "status": wait(active)}
    rep = collect(active)
    if rep:
        account(active, rep["hours_used"])
        summary.update(hours_used=rep["hours_used"], complete=rep.get("complete"), failed=rep.get("failed_jobs"),
                       holdout=rep.get("holdout"), members=rep.get("members"),
                       top_dev=sorted(((n, round(v["mean_dev"], 4)) for n, v in rep["dev_table"].items()
                                       if v.get("mean_dev")), key=lambda x: -x[1])[:8])
    qf = ROOT / "configs" / "queue.json"
    queue = json.loads(qf.read_text()) if qf.exists() else []
    if queue and rep and "ERROR" not in summary["status"]:
        job = queue[0]
        a = [PY, "scripts/kaggle_ctl.py", "push", job["name"], "--hours", job["hours"]]
        if job.get("resume"):
            a += ["--resume", job["resume"]]
        if job.get("config"):
            a += ["--config", job["config"]]
        code, out = run(*a)
        summary["next"] = {"name": job["name"], "launched": code == 0, "output": out.strip()[-400:]}
        if code == 0:
            qf.write_text(json.dumps(queue[1:], indent=1))
    (ROOT / "results" / "autopilot.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, separators=(",", ":"))[:3000])


if __name__ == "__main__":
    main()
