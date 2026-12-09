"""Remote control for private Kaggle GPU jobs (they keep running with the PC off). Never submits predictions.
  check                         auth, GPU quota, entered competitions
  setup --competition SLUG      save settings
  push NAME --hours H [--pilot] [--resume PREV]   build a private script kernel and run it
  status NAME | pull NAME | budget
"""
import argparse, csv, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle")
CONF = ROOT / "configs" / "kaggle.json"
LOG = ROOT / "experiments" / "remote_runs.csv"
MARGIN_S = 900


def cli(*a, check=True):
    p = subprocess.run([str(KAGGLE), *a], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print((p.stdout + p.stderr).strip()[-3000:])
    if check and p.returncode:
        sys.exit(p.returncode)
    return p.stdout


def conf():
    return json.loads(CONF.read_text()) if CONF.exists() else sys.exit("Run: kaggle_ctl.py setup --competition SLUG")


def ref(name):
    return f"{conf()['username']}/amre-{name}"


def username():
    for line in cli("config", "view").splitlines():
        if "username" in line:
            return line.split(":", 1)[1].strip()
    sys.exit("Could not read the Kaggle username")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check"); sub.add_parser("budget")
    s = sub.add_parser("setup"); s.add_argument("--competition", required=True); s.add_argument("--budget", type=float, default=0)
    p = sub.add_parser("push"); p.add_argument("name"); p.add_argument("--hours", type=float, required=True)
    p.add_argument("--pilot", action="store_true"); p.add_argument("--resume")
    p.add_argument("--build-only", action="store_true"); p.add_argument("--config", help="JSON file with engine overrides")
    for c in ("status", "pull"):
        sub.add_parser(c).add_argument("name")
    a = ap.parse_args()

    if a.cmd == "check":
        cli("quota"); cli("competitions", "list", "--group", "entered")
    elif a.cmd == "setup":
        CONF.parent.mkdir(exist_ok=True)
        old = json.loads(CONF.read_text()) if CONF.exists() else {}
        CONF.write_text(json.dumps({"username": username(), "competition": a.competition,
                                    "gpu_budget_hours": a.budget or old.get("gpu_budget_hours", 0)}, indent=1))
    elif a.cmd == "budget":
        rows = list(csv.DictReader(open(LOG))) if LOG.exists() else []
        print("approved:", conf()["gpu_budget_hours"], "h | reserved by runs:", sum(float(r["hours"]) for r in rows), "h")
        cli("quota", check=False)
    elif a.cmd == "push":
        c = conf(); rows = list(csv.DictReader(open(LOG))) if LOG.exists() else []
        reserved = sum(float(r["hours"]) for r in rows)
        worst = a.hours + MARGIN_S / 3600  # the budget counts the hard timeout, margin included
        if not a.build_only and reserved + worst > c["gpu_budget_hours"] + 1e-9:
            sys.exit(f"Blocked: {reserved:.2f}+{worst:.2f} h exceeds the approved budget of {c['gpu_budget_hours']} h")
        override = {"hours": a.hours, **({"require_resume": True} if a.resume else {}),**({"pilot": True, "candidates": {"unet": {}, "coarse_ridge": {"kind": "coarse", "width": 64, "base": "ridge"}}} if a.pilot else {})}
        if a.config:
            override.update(json.loads(Path(a.config).read_text()))
            import experiments
            dup = experiments.check(a.config, a.name, record=not a.build_only)
            if dup:
                print("Note: same configuration already registered under another name:", dup)
        d = ROOT / "kaggle_build" / a.name; d.mkdir(parents=True, exist_ok=True)
        src = (ROOT / "scripts" / "amre_train.py").read_text(encoding="utf-8")
        assert src.count("\nOVERRIDE = {}\n") == 1
        (d / "amre.py").write_text(src.replace("\nOVERRIDE = {}\n", f"\nOVERRIDE = {override!r}\n"), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": ref(a.name), "title": f"amre-{a.name}", "code_file": "amre.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": False,
            "dataset_sources": [], "competition_sources": [c["competition"]],
            "kernel_sources": [ref(a.resume)] if a.resume else [], "model_sources": []}, indent=1))
        if a.build_only:
            return print("built", d)
        out = cli("kernels", "push", "-p", str(d), "--accelerator", "NvidiaTeslaT4",
                  "--timeout", str(int(a.hours * 3600 + MARGIN_S)))
        if "successfully" not in out.lower():
            sys.exit("Push was not confirmed; nothing recorded")
        LOG.parent.mkdir(exist_ok=True); new = not LOG.exists()
        with open(LOG, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "name", "hours", "pilot", "resume"])
            w.writerow([time.strftime("%F %T"), a.name, round(worst, 3), a.pilot, a.resume or ""])
    elif a.cmd == "status":
        cli("kernels", "status", ref(a.name))
    elif a.cmd == "pull":
        d = ROOT / "kaggle_output" / a.name; d.mkdir(parents=True, exist_ok=True)
        cli("kernels", "output", ref(a.name), "-p", str(d), "-o", "--file-pattern", r"(report\.json|submission.*\.csv|.*\.log|jobs/.*\.json|errors/.*|resumed\.txt|may_a__s0/last\.pt.*)")
        rep = d / "report.json"
        if rep.exists():
            print(rep.read_text()[:4000])


if __name__ == "__main__":
    main()
