"""Build an audited candidate from the champion V11 and (optionally) submit it once.

Usage:
  python cand.py build NAME --off RH=0,T=0.25,U=0,V=0 [--hourly T:h0,h3,...] [--base REF]
  python cand.py submit NAME "message"
Offsets apply only to non-00 UTC rows; 00 UTC rows stay bit-identical to the champion.
Every build/submit is appended to ledger.jsonl.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
COMP = "hackathon-ia-pucp-2026"
VARS = ["RH", "T", "U", "V"]
CHAMP = "59423315"
OUT = ROOT / "candidates"
LEDGER = ROOT / "ledger.jsonl"
KAGGLE = str(Path(sys.executable).with_name("kaggle.exe"))


def log(rec: dict) -> None:
    rec["utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ids_hours():
    ids = pd.read_csv(ROOT / "data" / "sample_submission.csv", usecols=["id"], dtype={"id": str})["id"]
    return ids, ids.str.slice(8, 10).astype(int).to_numpy()


def build(name: str, offsets: dict[str, float], hourly: dict[str, list[float]], base: str,
          arrays: dict[str, np.ndarray] | None = None, off00: dict[str, float] | None = None) -> Path:
    ids, hh = ids_hours()
    champ = np.load(ROOT / "arrays" / f"{CHAMP}.f64.npy")
    x = np.load(ROOT / "arrays" / f"{base}.f64.npy").copy()
    not00 = hh != 0
    for vi, v in enumerate(VARS):
        add = np.zeros(len(x))
        add[not00] += offsets.get(v, 0.0)
        if v in hourly:
            table = dict(zip(range(0, 24, 3), hourly[v]))
            add += np.array([table[h] for h in hh]) * not00
        if arrays is not None and v in arrays:
            add += arrays[v] * not00
        x[:, vi] = x[:, vi] + add
    x[:, 0] = np.clip(x[:, 0], 0.0, 100.0)
    x = np.round(x, 4)
    x[~not00] = champ[~not00]  # 00 UTC exactly the champion
    for vi, v in enumerate(VARS):
        if off00 and v in off00:
            x[~not00, vi] = np.round(champ[~not00, vi] + off00[v], 4)
    x[:, 0] = np.clip(x[:, 0], 0.0, 100.0)
    # audit
    assert len(x) == 646800 and np.isfinite(x).all()
    assert ((x[:, 0] >= 0) & (x[:, 0] <= 100)).all()
    assert ((x[:, 1] > 200) & (x[:, 1] < 350)).all() and (np.abs(x[:, 2:]) < 100).all()
    OUT.mkdir(exist_ok=True)
    csv = OUT / f"{name}.csv"
    df = pd.DataFrame({"id": ids, **{v: x[:, i] for i, v in enumerate(VARS)}})
    df.to_csv(csv, index=False)
    back = pd.read_csv(csv, dtype={"id": str})
    assert back["id"].equals(ids)
    xb = back[VARS].to_numpy(np.float64)
    if not off00:
        assert np.array_equal(xb[~not00], champ[~not00]), "00 UTC rows differ from champion"
    diff = xb - champ
    zp = OUT / f"{name}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(csv, csv.name)
    rec = {"event": "build", "name": name, "base": base, "offsets": offsets, "hourly": hourly, "off00": off00,
           "mean_delta_00": diff[~not00].mean(0).round(5).tolist(),
           "csv_sha256": sha(csv), "mean_delta_non00": diff[not00].mean(0).round(5).tolist(),
           "rmsd_non00": np.sqrt((diff[not00] ** 2).mean(0)).round(5).tolist()}
    log(rec)
    print(json.dumps(rec, indent=1))
    return zp


def submit(name: str, msg: str, wait_s: int = 900) -> dict:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    zp = OUT / f"{name}.zip"
    csv_sha = sha(OUT / f"{name}.csv")
    prev = [json.loads(l) for l in LEDGER.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert not any(r.get("event") == "submit" and r.get("csv_sha256") == csv_sha for r in prev), "already submitted"
    before = {str(s.ref) for s in api.competition_submissions(COMP, page_size=100) or []}
    log({"event": "submit", "name": name, "csv_sha256": csv_sha, "msg": msg})
    r = subprocess.run([KAGGLE, "competitions", "submit", COMP, "-f", str(zp), "-m", msg],
                       capture_output=True, text=True)
    print(r.stdout[-500:], r.stderr[-500:])
    # never retry: find the new submission and wait for its score
    t0 = time.time()
    while time.time() - t0 < wait_s:
        subs = api.competition_submissions(COMP, page_size=100) or []
        new = [s for s in subs if str(s.ref) not in before]
        if new:
            s = new[0]
            st = str(s.status)
            if "COMPLETE" in st.upper() or "ERROR" in st.upper():
                res = {"event": "scored", "name": name, "ref": str(s.ref), "status": st,
                       "public_score": str(s.public_score), "csv_sha256": csv_sha}
                log(res)
                print(json.dumps(res))
                return res
        time.sleep(15)
    res = {"event": "timeout", "name": name, "csv_sha256": csv_sha}
    log(res)
    print("TIMEOUT: check history before doing anything else")
    return res


def parse_kv(s: str) -> dict[str, float]:
    return {k: float(v) for k, v in (p.split("=") for p in s.split(",") if p)} if s else {}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "submit"])
    ap.add_argument("name")
    ap.add_argument("msg", nargs="?", default="")
    ap.add_argument("--off", default="")
    ap.add_argument("--hourly", action="append", default=[])
    ap.add_argument("--base", default=CHAMP)
    ap.add_argument("--off00", default="")
    a = ap.parse_args()
    if a.cmd == "build":
        hourly = {h.split(":")[0]: [float(v) for v in h.split(":")[1].split(",")] for h in a.hourly}
        build(a.name, parse_kv(a.off), hourly, a.base, off00=parse_kv(a.off00) or None)
    else:
        submit(a.name, a.msg or a.name)
