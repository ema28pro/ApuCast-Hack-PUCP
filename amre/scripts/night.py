"""Unattended pipeline (no LLM): wait for the Kaggle jobs, account GPU hours, download predictions, build the new
submission (+00 UTC model + Atlas candidate) and test horizon-robust weighting. Never submits.
Usage: python night.py TAG JOB [JOB ...]"""
import json, subprocess, sys, time, traceback
from pathlib import Path
import autopilot
from kaggle_ctl import KAGGLE, ref

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def step(name, *args, timeout=5400):
    p = subprocess.run([PY, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    (ROOT / "results" / f"night_{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    print(time.strftime("%H:%M"), name, "exit", p.returncode, (p.stdout + p.stderr)[-900:], flush=True)
    return p.returncode == 0


def main():
    tag, jobs = sys.argv[1], sys.argv[2:]
    summary = {}
    for job in jobs:
        try:
            status = autopilot.wait(job)
            rep = autopilot.collect(job)
            if rep:
                autopilot.account(job, rep["hours_used"])
            for attempt in range(3):  # every member's predictions, including the gap folds
                subprocess.run([str(KAGGLE), "kernels", "output", ref(job), "-p", str(ROOT / "kaggle_output" / job), "-o",
                                "--file-pattern", r"oof/(e|raw|fx|k_)[^/]*\.npz"], capture_output=True, text=True, encoding="utf-8", errors="replace")
                p = subprocess.run([PY, "scripts/verify_oof.py", "--delete"], cwd=ROOT, capture_output=True, text=True)
                if p.stdout.startswith("0 broken"):
                    break
            summary[job] = {"status": status, "hours": rep and rep.get("hours_used"), "failed": rep and rep.get("failed_jobs"),
                            "top": rep and sorted(((n, round(v["mean_dev"], 4)) for n, v in rep["dev_table"].items() if v.get("mean_dev")), key=lambda x: -x[1])[:8]}
            print(time.strftime("%H:%M"), job, json.dumps(summary[job]), flush=True)
        except Exception:
            summary[job] = {"error": traceback.format_exc()[-800:]}; print(summary[job], flush=True)
        (ROOT / "results" / f"night_{tag}.json").write_text(json.dumps(summary, indent=1))
    if step("final", "scripts/final.py", f"{tag}base"):
        if step("init", "scripts/apply_init.py", f"{tag}base.csv", f"{tag}.csv"):
            (ROOT / "submissions" / f"{tag}base.csv").unlink()
            summary["submission"] = f"{tag}.csv"
            step("atlas", "scripts/blend_atlas.py", "0.3", tag)
    step("horizon", "scripts/horizon_weights.py")
    (ROOT / "results" / f"night_{tag}.json").write_text(json.dumps(summary, indent=1))
    print("NIGHT PIPELINE FINISHED", json.dumps(summary)[:2500])


if __name__ == "__main__":
    main()
