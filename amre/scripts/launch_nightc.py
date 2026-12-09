"""Unattended: when nighta finishes (a GPU slot frees), build the overnight job from its best sector networks and push it.
The pushed job then runs on Kaggle with the PC off. Respects the approved 10 h ledger. Never submits."""
import csv, json, subprocess, sys, time
from pathlib import Path
import autopilot
from kaggle_ctl import LOG, MARGIN_S, conf

ROOT = Path(__file__).resolve().parents[1]


def main():
    status = autopilot.wait("nighta")
    if "COMPLETE" not in status:
        sys.exit(f"nighta did not complete: {status}")
    time.sleep(240)  # let night.py account nighta's real hours first
    rep_file = ROOT / "kaggle_output" / "nighta" / "report.json"
    for _ in range(20):
        if rep_file.exists():
            break
        time.sleep(60)
    table = json.loads(rep_file.read_text())["dev_table"]
    configs = json.loads((ROOT / "configs" / "night_a.json").read_text())["extra_kernels"]
    nets = sorted((n for n in table if n.startswith(("e", "raw")) and n in configs and table[n].get("mean_dev")),
                  key=lambda n: -table[n]["mean_dev"])
    raw = next((n for n in nets if n.startswith("raw")), None)
    best = nets[0]
    second = raw if raw and raw != best else nets[1]
    small = lambda c: {**c, "members": 3}                      # bases are refitted many times: keep them light
    bases_extra = {"nbest": small(configs[best]), "nalt": small(configs[second])}
    common = dict(base="fusion", loss="charb", wd=0.05, drop=0.2, noise=0.02, epochs=24, clim_days=45, emb=4, mixup=0.4)
    b = ["arc", "nbest", "nalt"]
    cand = {"nx_coarse": {**common, "kind": "coarse", "width": 24, "film": False, "lr": 0.0006, "bases": b},
            "nx_unet": {**common, "kind": "unet", "width": 24, "film": False, "lr": 0.0008, "mixup": 1.0, "bases": b},
            "nx_coarse_amb": {**common, "kind": "coarse", "width": 32, "film": False, "lr": 0.0006, "drop_hours": [0],
                              "bases": ["arc", "amb", "nbest", "nalt"]}}
    used = sum(float(r["hours"]) for r in csv.DictReader(open(LOG)))
    hours = round(min(1.6, conf()["gpu_budget_hours"] - used - MARGIN_S / 3600 - 0.05), 2)
    if hours < 0.4:
        sys.exit(f"not enough approved budget left ({hours} h)")
    (ROOT / "configs" / "night_c.json").write_text(json.dumps(
        {"bases_extra": bases_extra, "kernels": {}, "candidates": cand, "search_trials": 0, "top_k": 3, "final_seeds": 2,
         "skip_holdout": True, "chosen_bases": [best, second]}, indent=1))
    p = subprocess.run([sys.executable, "scripts/kaggle_ctl.py", "push", "nightc", "--hours", str(hours), "--config",
                        "configs/night_c.json"], cwd=ROOT, capture_output=True, text=True)
    print(time.strftime("%H:%M"), "bases", best, second, "hours", hours, "\n", (p.stdout + p.stderr)[-800:], flush=True)
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
