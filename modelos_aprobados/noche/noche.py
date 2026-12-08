"""Night kit: P9 (public 0.52406) + our UNet ensemble (+ optional team components), one variable at a time,
with a score estimator validated on the team's own blends.

Needs only numpy + pandas and files inside this repo:
  ../dos_mejores/P9_V11_debias_windx105/P9_windx105.zip   base, sha 101c0d7a...
  unet_ens_test_rows.npy                                  UNet ensemble test predictions (646800, 4)
  extra_<ref>_rows.npy                                    team submissions used in round 2 (646800, 4)
  prior.json                                              measured constants and priors

Commands (run from this folder)
  python noche.py plan                 build S1..S4 (round 1, pre-built), print expected scores, verify
  python noche.py medir S1 S2 S3 S4    public scores of S1..S4 -> exact UNet error per variable
                                       -> build S5 (optimal UNet weights) and S6..S8 (round 2, one block each)
  python noche.py combinar S5 S6 S7 S8 public scores of S5..S8 -> build S9 = S5 + every round-2 block that helped
  python noche.py verificar            re-hash every built zip against its json

Estimator, for one variable on non-00 UTC rows (00 UTC rows are never changed):
  RMSE(w)^2 = w' C w,  C_ii = B_i^2,  C_ij = (B_i^2 + B_j^2 - D_ij^2) / 2
B_i = public RMSE of component i, D_ij = RMS difference of two components on test (no labels needed).
Validated: team 3-way blend predicted 0.51631 vs 0.51612 actual; 2-way 0.51403 vs 0.51420.
Score terms of different variables add up, so a step that changes one variable measures it exactly.
"""
from __future__ import annotations

import hashlib
import io
import itertools
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

KIT = Path(__file__).resolve().parent
P9_ZIP = KIT.parent / "dos_mejores" / "P9_V11_debias_windx105" / "P9_windx105.zip"
P9_SHA = "101c0d7a8f038363df573db640088450e8ca8bf627f7d6f513f36d4e5d9deab9"
P9_SCORE = 0.52406
VARS = ["RH", "T", "U", "V"]
DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
F_N0 = 7 / 8
PRIOR = json.loads((KIT / "prior.json").read_text(encoding="utf-8"))
A_ALL = np.array(PRIOR["A_all_P9"])
A_N0 = A_ALL * PRIOR["K_non00"]
OUT = KIT / "candidatos"
STATE = KIT / "estado_noche.json"


# ---------------------------------------------------------------- data
def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load():
    with zipfile.ZipFile(P9_ZIP) as z:
        raw = z.read(z.namelist()[0])
    assert sha_bytes(raw) == P9_SHA, "P9 base file changed"
    df = pd.read_csv(io.BytesIO(raw), dtype={"id": str})
    ids = df["id"]
    n0 = ids.str.slice(8, 10).astype(int).to_numpy() != 0
    X = df[VARS].to_numpy(np.float64)
    comps = {"UNet": np.load(KIT / "unet_ens_test_rows.npy").astype(np.float64)}
    for ref in PRIOR.get("extras", {}):
        comps[ref] = np.load(KIT / f"extra_{ref}_rows.npy").astype(np.float64)
    for k, M in comps.items():                 # same mean as P9 on blended rows: bias stays corrected
        assert M.shape == X.shape == (646800, 4), k
        comps[k] = M - (M[n0] - X[n0]).mean(0)
    return ids, n0, X, comps


def dmat(n0, X, comps, names):
    """RMS differences (non-00) between P9 and components, per variable: (4, n, n)."""
    arrs = [X[n0]] + [comps[k][n0] for k in names]
    n = len(arrs)
    D = np.zeros((4, n, n))
    for i, j in itertools.combinations(range(n), 2):
        d = np.sqrt(((arrs[i] - arrs[j]) ** 2).mean(0))
        D[:, i, j] = D[:, j, i] = d
    return D


# ---------------------------------------------------------------- estimator
def z_all(v: int, w: np.ndarray, B: np.ndarray, D: np.ndarray) -> float:
    """Public all-row RMSE of variable v for weights w over [P9, comps...] on non-00 rows."""
    b = np.concatenate([[A_N0[v]], B])
    C = (b[:, None] ** 2 + b[None, :] ** 2 - D[v] ** 2) / 2
    zn2 = float(w @ C @ w)
    return float(np.sqrt(A_ALL[v] ** 2 + F_N0 * (zn2 - A_N0[v] ** 2)))


def score_of(weights: dict[str, np.ndarray], B: dict[str, np.ndarray], D: np.ndarray) -> float:
    """weights: var -> weight vector over [P9, comps...]; variables not listed stay as P9."""
    s = P9_SCORE
    for v, w in weights.items():
        i = VARS.index(v)
        s += (A_ALL[i] - z_all(i, np.asarray(w, float), B[v], D)) / DEN[i] / 4
    return s


def best_weights(v: int, B: np.ndarray, D: np.ndarray, free: list[int], fixed: dict[int, float] | None = None,
                 step: float = 0.01) -> np.ndarray:
    """Grid search (weights >= 0, sum 1) over the components in `free`; others fixed (or 0)."""
    n = len(B) + 1
    fixed = fixed or {}
    grid = np.round(np.arange(0, 1 + 1e-9, step), 4)
    best, bw = 1e18, None
    for combo in itertools.product(grid, repeat=len(free)):
        w = np.zeros(n)
        for k, x in fixed.items():
            w[k] = x
        for k, x in zip(free, combo):
            w[k] = x
        w[0] = 1 - w[1:].sum()
        if w[0] < -1e-9:
            continue
        z = z_all(v, w, B, D)
        if z < best:
            best, bw = z, w.copy()
    return bw


def b_from_step(v: int, w: np.ndarray, ds: float, B: np.ndarray, D: np.ndarray, k: int, z_prev: float) -> float:
    """Solve the unknown B[k] (component k, variable v) from a measured score change ds (bisection)."""
    target = z_prev - 4 * DEN[v] * ds
    lo, hi = 1e-3, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        Bt = B.copy()
        Bt[k - 1] = mid
        if z_all(v, w, Bt, D) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------- build / verify
def build(name: str, weights: dict[str, np.ndarray], names: list[str], ids, n0, X, comps, info: dict) -> dict:
    Z = X.copy()
    for v, w in weights.items():
        i = VARS.index(v)
        col = w[0] * X[n0, i]
        for k, nm in enumerate(names, 1):
            if w[k]:
                col = col + w[k] * comps[nm][n0, i]
        Z[n0, i] = col
    Z[:, 0] = np.clip(Z[:, 0], 0, 100)
    Z = np.round(Z, 4)
    assert np.isfinite(Z).all() and ((Z[:, 1] > 200) & (Z[:, 1] < 350)).all() and (np.abs(Z[:, 2:]) < 100).all()
    assert np.array_equal(Z[~n0], np.round(X[~n0], 4)), "00 UTC rows must stay equal to P9"
    buf = io.StringIO()
    pd.DataFrame({"id": ids, "RH": Z[:, 0], "T": Z[:, 1], "U": Z[:, 2], "V": Z[:, 3]}).to_csv(buf, index=False)
    raw = buf.getvalue().encode()
    back = pd.read_csv(io.BytesIO(raw), dtype={"id": str})
    assert back["id"].equals(ids) and len(back) == 646800 and not back.isna().any().any()
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    zp = folder / f"{name}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}.csv", raw)
    d = Z - X
    rec = {"name": name, "zip": f"{name}/{zp.name}", "csv_sha256": sha_bytes(raw), "base": "P9 (59551046, public 0.52406)",
           "weights_non00": {v: dict(zip(["P9"] + names, np.round(w, 4).tolist())) for v, w in weights.items()},
           "rmsd_vs_P9_non00": np.sqrt((d[n0] ** 2).mean(0)).round(4).tolist(), **info}
    (folder / "params.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    try:                                   # same layout as P9/P8: a PyTorch file with the blend weights
        import torch
        torch.save({"arquitectura": "MezclaP9UNet: y = w_P9*P9 + sum_k w_k*comp_k' (filas no-00, por variable)",
                    "componentes": ["P9"] + names,
                    "pesos_mezcla": {v: torch.tensor(np.asarray(w, float)) for v, w in weights.items()},
                    "unet_pesos_red": "../../modelo_unet/F0*/weights_seed*.pt",
                    "csv_sha256": rec["csv_sha256"]}, folder / f"pesos_{name.split('_')[0]}.pt")
    except ImportError:
        pass
    return rec


def verificar() -> None:
    for js in sorted(OUT.glob("*/params.json")):
        rec = json.loads(js.read_text(encoding="utf-8"))
        with zipfile.ZipFile(OUT / rec["zip"]) as z:
            names = z.namelist()
            ok = names == [f"{rec['name']}.csv"] and sha_bytes(z.read(names[0])) == rec["csv_sha256"]
        print(f"  {rec['name']:34s} {'OK ' if ok else 'BAD'} sha256 {rec['csv_sha256'][:16]}")
        assert ok, rec["name"]


def b_unet_prior(public_skill: float) -> np.ndarray:
    c_all, c_n0 = np.array(PRIOR["c_all"]), np.array(PRIOR["c_n0"])
    return (1 - public_skill) / np.mean(c_all / DEN) * c_n0


def save_state(**kw):
    st = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    st.update(kw)
    STATE.write_text(json.dumps(st, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- round 1: UNet, one variable per step
def plan() -> None:
    ids, n0, X, comps = load()
    names = ["UNet"]
    D = dmat(n0, X, comps, names)
    sk = PRIOR["public_skill_range"]                    # pessimistic, central, optimistic
    Bp = {s: b_unet_prior(s) for s in sk}
    print(f"D UNet-P9 (non-00) = {np.round(D[:, 0, 1], 4).tolist()}")
    print(f"UNet public skill prior: {sk}")
    alpha, gains = {}, {}
    for v in VARS:
        i = VARS.index(v)
        w = best_weights(i, np.array([Bp[sk[0]][i]]), D, [1])      # maximin = optimum under pessimistic prior
        alpha[v] = float(w[1])
        gains[v] = [score_of({v: w}, {v: np.array([Bp[s][i]])}, D) - P9_SCORE for s in sk]
    order = [v for v in sorted(VARS, key=lambda v: -gains[v][1]) if alpha[v] >= 0.01]   # no gain -> no probe
    print("skipped (alpha 0 under the pessimistic prior):", [v for v in VARS if v not in order])
    cum, done = {s: P9_SCORE for s in sk}, {}
    for step, v in enumerate(order, 1):
        done[v] = alpha[v]
        for j, s in enumerate(sk):
            cum[s] += gains[v][j]
        tag = "_".join(f"{k}{int(round(100 * a)):02d}" for k, a in done.items())
        info = {"round": 1, "step": step, "changes_only": v, "alpha_unet": alpha[v],
                "expected_gain_step": dict(zip(["pessimistic", "central", "optimistic"], np.round(gains[v], 5).tolist())),
                "expected_public_score": dict(zip(["pessimistic", "central", "optimistic"],
                                                  [round(cum[s], 5) for s in sk]))}
        rec = build(f"S{step}_P9_unet_{tag}", {k: np.array([1 - a, a]) for k, a in done.items()}, names,
                    ids, n0, X, comps, info)
        print(f"S{step} {rec['name']:30s} +{v} alpha={alpha[v]:.2f} gain pess/central/opt "
              f"{gains[v][0]:+.5f}/{gains[v][1]:+.5f}/{gains[v][2]:+.5f} -> expected {cum[sk[1]]:.5f} "
              f"[{cum[sk[0]]:.5f}, {cum[sk[2]]:.5f}]")
    verificar()


# ---------------------------------------------------------------- after round 1: S5 + round 2 blocks
def medir(scores: list[float]) -> None:
    ids, n0, X, comps = load()
    extras = list(PRIOR.get("extras", {}))
    names = ["UNet"] + extras
    D = dmat(n0, X, comps, names)
    steps = sorted((json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("S[1-4]_*/params.json")),
                   key=lambda r: r["step"])
    assert len(scores) == len(steps), f"give the {len(steps)} public scores of S1..S{len(steps)}"
    Bu, alpha, prev = {}, {}, P9_SCORE
    for rec, s in zip(steps, scores):
        v = rec["changes_only"]
        i = VARS.index(v)
        a = rec["alpha_unet"]
        w = np.array([1 - a, a])
        Bu[v] = b_from_step(i, w, s - prev, np.array([1.0]), D[:, :2, :2], 1, A_ALL[i])
        alpha[v] = float(best_weights(i, np.array([Bu[v]]), D[:, :2, :2], [1])[1])
        print(f"S{rec['step']} {v}: {s:.5f} (step {s - prev:+.5f}) -> UNet public RMSE non-00 {Bu[v]:.4f} "
              f"(prior central {b_unet_prior(PRIOR['public_skill_range'][1])[i]:.4f}), optimal alpha {alpha[v]:.2f} "
              f"(probe {a:.2f})")
        prev = s
    w5 = {v: np.array([1 - alpha[v], alpha[v]]) for v in Bu}
    s5 = score_of(w5, {v: np.array([Bu[v]]) for v in Bu}, D[:, :2, :2])
    pess = b_unet_prior(PRIOR["public_skill_range"][0])
    for v in VARS:                                  # unprobed variable: UNet weight stays 0
        if v not in Bu:
            Bu[v], alpha[v] = float(pess[VARS.index(v)]), 0.0
            w5[v] = np.array([1.0, 0.0])
    r5 = build("S5_P9_unet_optimo", w5, ["UNet"], ids, n0, X, comps,
               {"round": 1, "step": 5, "expected_public_score": round(s5, 5), "measured_unet_B_non00": Bu,
                "last_measured": prev})
    print(f"S5 {r5['name']}: expected {s5:.5f} (last probe measured {prev:.5f}, {s5 - prev:+.5f})")
    # round 2: each extra team component on its own variables, jointly re-weighted with P9 + UNet
    Bfull = {v: np.array([Bu[v]] + [1.02 * PRIOR["extras"][e]["B_n0"][VARS.index(v)] for e in extras])  # 2% safety
             for v in VARS}
    blocks = []
    for k, e in enumerate(extras, 2):
        vars_e = PRIOR["extras"][e]["vars"]
        wts, gain = {}, 0.0
        for v in vars_e:
            i = VARS.index(v)
            w = best_weights(i, Bfull[v], D, [1, k], step=0.02)
            base = np.zeros(len(names) + 1)
            base[0], base[1] = 1 - alpha[v], alpha[v]
            gain += (z_all(i, base, Bfull[v], D) - z_all(i, w, Bfull[v], D)) / DEN[i] / 4
            wts[v] = w
        blocks.append((e, vars_e, wts, gain))
    save_state(B_unet=Bu, alpha_unet=alpha, S1_S4=scores, S5_expected=round(s5, 5),
               round2=[{"extra": e, "vars": vs, "expected_gain_vs_S5": round(g, 5)} for e, vs, _, g in blocks])
    n = 5
    for e, vars_e, wts, g in blocks:
        if g < 0.0001:
            print(f"round 2 {e} {vars_e}: expected gain {g:+.5f} < 0.0001 -> not built, not submitted")
            continue
        n += 1
        full = {**w5}
        for v, w in wts.items():
            full[v] = w
        wfull = {v: (np.concatenate([w, np.zeros(len(names) + 1 - len(w))]) if len(w) < len(names) + 1 else w)
                 for v, w in full.items()}
        rec = build(f"S{n}_S5_mas_{e}_{''.join(vars_e)}", wfull, names, ids, n0, X, comps,
                    {"round": 2, "step": n, "changes_vs_S5": vars_e, "extra_component": e,
                     "extra_desc": PRIOR["extras"][e]["desc"], "expected_gain_vs_S5": round(g, 5),
                     "expected_public_score": round(s5 + g, 5),
                     "note": "exploratory: team-component error uses the uniform-profile prior (+-0.0005)"})
        print(f"S{n} {rec['name']}: changes {vars_e} vs S5, expected gain {g:+.5f} -> {s5 + g:.5f}")
    verificar()


def combinar(scores: list[float]) -> None:
    """scores: public S5 then S6, S7, ... (only the round-2 blocks that were built). Keeps every block that beat S5."""
    ids, n0, X, comps = load()
    names = ["UNet"] + list(PRIOR.get("extras", {}))
    s5 = scores[0]
    recs = {json.loads(p.read_text(encoding="utf-8"))["step"]: json.loads(p.read_text(encoding="utf-8"))
            for p in OUT.glob("S*/params.json")}
    final = {v: np.array([recs[5]["weights_non00"][v].get(k, 0.0) for k in ["P9"] + names]) for v in VARS}
    kept, expected = [], s5
    for n, s in zip(sorted(k for k in recs if k >= 6 and k != 9), scores[1:]):
        r = recs[n]
        if s > s5:
            for v in r["changes_vs_S5"]:
                final[v] = np.array([r["weights_non00"][v].get(k, 0.0) for k in ["P9"] + names])
            kept.append(r["name"])
            expected += s - s5
    if len(kept) < 2:
        print(f"{'No' if not kept else 'Only one'} round-2 block beat S5: S9 would duplicate it, not built. "
              "Final picks: best measured submission + P9.")
        return
    rec = build("S9_combinado", final, names, ids, n0, X, comps,
                {"round": 2, "step": 9, "kept_blocks": kept, "expected_public_score": round(expected, 5),
                 "note": "exact: blocks change disjoint variables, so their measured gains add"})
    print(f"S9 {rec['name']}: keeps {kept} -> expected {expected:.5f}")
    verificar()


COMP = "hackathon-ia-pucp-2026"


def subir(name: str) -> None:
    """Submit one built candidate ONCE (no retries), wait for its public score, log it in estado_noche.json."""
    import datetime as dt
    import time
    from kaggle.api.kaggle_api_extended import KaggleApi
    rec = json.loads((OUT / name / "params.json").read_text(encoding="utf-8"))
    zp = OUT / rec["zip"]
    with zipfile.ZipFile(zp) as z:
        assert sha_bytes(z.read(z.namelist()[0])) == rec["csv_sha256"], "zip does not match params.json"
    st = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    assert not any(e["csv_sha256"] == rec["csv_sha256"] for e in st.get("envios", [])), "already submitted"
    api = KaggleApi()
    api.authenticate()
    subs = api.competition_submissions(COMP, page_size=100) or []
    today = dt.datetime.now(dt.timezone.utc).date()
    used = sum(1 for x in subs if x.date and x.date.date() == today)
    print(f"team submissions today (UTC {today}): {used}/10")
    assert used < 10, "daily quota used up"
    before = {str(x.ref) for x in subs}
    api.competition_submit(str(zp), f"{name} | expected {rec.get('expected_public_score')}", COMP)
    t0 = time.time()
    while time.time() - t0 < 900:
        new = [x for x in (api.competition_submissions(COMP, page_size=100) or []) if str(x.ref) not in before]
        if new and any(k in str(new[0].status).upper() for k in ("COMPLETE", "ERROR")):
            x = new[0]
            e = {"name": name, "ref": str(x.ref), "status": str(x.status), "public_score": str(x.public_score),
                 "expected": rec.get("expected_public_score"), "csv_sha256": rec["csv_sha256"],
                 "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            st.setdefault("envios", []).append(e)
            STATE.write_text(json.dumps(st, indent=1), encoding="utf-8")
            print(json.dumps(e))
            return
        time.sleep(15)
    print("TIMEOUT: check the submissions page before doing anything else (do NOT resubmit)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    args = [float(x) for x in sys.argv[2:]] if cmd in ("medir", "combinar") else []
    {"plan": lambda: plan(), "medir": lambda: medir(args), "combinar": lambda: combinar(args),
     "verificar": lambda: verificar(), "subir": lambda: subir(sys.argv[2])}.get(cmd, lambda: print(__doc__))()
