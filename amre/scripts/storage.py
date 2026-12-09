"""Deterministic storage manager. `python storage.py` only reports; `--apply` cleans what is provably safe:
  * byte-identical duplicates of Kaggle job files (every resumed job re-ships older ones) -> one real copy + hard links
  * regenerable caches/test outputs and tiny logs; CPU cache entries that duplicate a Kaggle prediction
  * submissions other than the protected ones -> gzip (lossless, verified before removing the .csv)
Never touches: data/raw, the original zip, code, configs, metrics (json/csv), model checkpoints, the teammate folder.
Refuses to run --apply while local training/analysis scripts are alive."""
import gzip, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP_PLAIN = {"sub06.csv", "sub07.csv"}  # best / submitted files stay uncompressed
SCRIPTS = ("analyze", "probe", "final.py", "combine", "postproc", "horizon", "ceiling", "april", "amre_train")


def size(p):
    seen, total = set(), 0
    for f in ([p] if p.is_file() else p.rglob("*")):
        if f.is_file():
            st = f.stat(); key = (st.st_dev, st.st_ino)
            if key not in seen:
                seen.add(key); total += st.st_size
    return total


def report():
    return {p.name: round(size(p) / 2 ** 20, 1) for p in sorted(ROOT.iterdir())}


def busy():
    cmd = "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.CommandLine }"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if any(s in l for s in SCRIPTS) and "storage.py" not in l]


def digest(f):
    h = hashlib.sha256()
    with open(f, "rb") as s:
        for chunk in iter(lambda: s.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def dedupe(folder):
    by_size = {}
    for f in folder.rglob("*"):
        if f.is_file() and f.stat().st_size > 1 << 20:
            by_size.setdefault(f.stat().st_size, []).append(f)
    saved = 0
    for files in by_size.values():
        if len(files) < 2:
            continue
        first = {}
        for f in sorted(files):
            h = digest(f)
            if h not in first:
                first[h] = f
            elif not os.path.samefile(f, first[h]):
                n = f.stat().st_size; tmp = f.with_name(f.name + ".lnk")
                os.link(first[h], tmp); os.replace(tmp, f); saved += n
    return saved


def clean():
    done = {"hardlinked_MB": round(dedupe(ROOT / "kaggle_output") / 2 ** 20, 1)}
    for rel in ["kaggle_build", "results/engine", "results/engine_test", "results/engine_smoke", "results/cpu_kernels",
                "results/flow_test", "results/r2_test", "results/r3_test"]:
        shutil.rmtree(ROOT / rel, ignore_errors=True)
    for f in (ROOT / "results").glob("pull_*.log"):
        f.unlink()
    cache = ROOT / "results" / "cache"
    shutil.rmtree(cache / "base", ignore_errors=True)  # kernel bases, rebuilt in minutes if ever needed
    kaggle = {f.name[:-4].rsplit("__s", 1)[0] for f in (ROOT / "kaggle_output").rglob("oof/*.npz")}
    n = 0
    for f in cache.glob("*.npy"):
        name = f.stem.rsplit("__", 1)[0]
        if f.stem in kaggle:  # same member already available from a Kaggle job
            f.unlink(); n += 1
    done["cache_files_removed"] = n
    z = 0
    for f in (ROOT / "submissions").glob("*.csv"):
        if f.name in KEEP_PLAIN:
            continue
        g = f.with_name(f.name + ".gz")
        with open(f, "rb") as s, gzip.open(g, "wb", compresslevel=6) as t:
            shutil.copyfileobj(s, t)
        with gzip.open(g, "rb") as t:
            assert hashlib.sha256(t.read()).hexdigest() == digest(f)
        f.unlink(); z += 1
    done["submissions_compressed"] = z
    return done


if __name__ == "__main__":
    out = {"before_MB": report()}
    if "--apply" in sys.argv:
        running = busy()
        if running:
            sys.exit("Not cleaning: local jobs are running:\n" + "\n".join(r[-120:] for r in running))
        out["actions"] = clean(); out["after_MB"] = report()
    out["total_MB"] = round(sum(out.get("after_MB", out["before_MB"]).values()), 1)
    (ROOT / "results" / "storage.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
