"""v6 stacker: stacking no-lineal por píxel sobre predicciones out-of-fold (OOF) del equipo.

A diferencia de blend_team.py (pesos globales por variable), este stacker aprende por
PÍXEL cómo combinar las componentes (Atlas, AMRE, v4, v5, análogo, ridge, ...) usando
HistGradientBoosting por variable + contexto (hora, topografía, estación).

Por qué debería sumar:
  - Los blends lineales del equipo ya están estancados en ~0.5124 (el LB público muestra
    deltas de ±0.0002 entre variantes SRAF: ruido de hill-climb).
  - La ganancia del stacking viene de interacciones por píxel/hora que un peso global no
    captura (p. ej. en >4000 m confiar más en la componente "fría", otra combinación 00 UTC).

Contrato de entrada (todo reproducible desde la data oficial):
  Por cada componente `{nombre}`:
    - `{nombre}_oof.npz`  : keys pred (N, 70, 35, 4), times (N,) str "YYYYMMDDHH"
                            (predicciones OUT-OF-FOLD: para el corte (cal_s, eval_s), las
                            filas en [cal_s, eval_s) NO vieron train >= cal_s)
    - `{nombre}_test.csv` : formato submission de Kaggle (id, RH, T, U, V)
  Se detectan automáticamente en --preds-dir.

Uso:
    python train/v6_stacker.py --data-dir /kaggle/input/hackathon-ia-pucp-2026 \
        --preds-dir models/oof_preds --output models/v6_stack \
        --submission v6_stacked.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from apucast_v4_features import (
    VARS,
    build_sampling_grid,
    extract_hours,
    interpolate_gfs_to_wrf,
)

CUTS = (
    ("2024050900", "2024051600", "2024060100"),
    ("2024052500", "2024060100", "2024061600"),
    ("2024060900", "2024061600", "2024070100"),
)
PROXY_DENOM = np.array([25.36, 2.0652, 2.6776, 2.0876], dtype=np.float64)


def find_data_file(name: str, data_dir: Path | None) -> Path:
    if data_dir is not None:
        c = data_dir / name
        if c.exists():
            return c
    for pat in (f"/kaggle/input/**/{name}", f"../data/**/{name}", f"data/**/{name}", f"**/{name}"):
        hits = glob.glob(pat, recursive=True)
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(f"No se encontró {name}.")


# ---------------------------------------------------------------------------
# Utilidades de features
# ---------------------------------------------------------------------------

def hour_doy_feats(times: np.ndarray) -> np.ndarray:
    """(N, 7): 4 armónicos horarios + is_00 + 2 estacionales (día del año)."""
    h = extract_hours(times).astype(np.float64)
    ang1, ang2 = 2.0 * np.pi * h / 24.0, 4.0 * np.pi * h / 24.0
    hour = np.column_stack(
        [np.sin(ang1), np.cos(ang1), np.sin(ang2), np.cos(ang2), (h == 0).astype(np.float32)]
    )
    doy = np.array([pd.Timestamp(str(t)).dayofyear for t in times], dtype=np.float64)
    season = np.column_stack(
        [np.sin(2 * np.pi * doy / 365.0), np.cos(2 * np.pi * doy / 365.0)]
    )
    return np.concatenate([hour, season], axis=1).astype(np.float32)


def build_static_feats(static_npz) -> np.ndarray:
    """(70, 35, 3): dem_n, lat_n, lon_n por píxel."""
    dem = static_npz["dem"].astype(np.float64)
    wlat = static_npz["wrf_lats"].astype(np.float64)
    wlon = static_npz["wrf_lons"].astype(np.float64)
    LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
    feats = np.stack(
        [
            (dem - dem.mean()) / (dem.std() + 1e-6),
            (LAT - LAT.mean()) / (LAT.std() + 1e-6),
            (LON - LON.mean()) / (LON.std() + 1e-6),
        ],
        axis=-1,
    ).astype(np.float32)
    return feats  # (70, 35, 3)


def rows_features(
    times: np.ndarray,
    comp_at_pixel: np.ndarray,  # (R, M) preds de todas las componentes en cada fila
    stat_r: np.ndarray,         # (R, 3) estáticos por fila
    gfs_r: np.ndarray | None,   # (R, 4) contexto GFS-interp por fila
) -> np.ndarray:
    """(R, F) features del stacker. R = N_tiempos * 2450 (orden row-major por tiempo)."""
    P = 2450
    N = len(times)
    hd = hour_doy_feats(times)            # (N, 7)
    hd_rep = np.repeat(hd, P, axis=0)     # (R, 7)
    parts = [hd_rep, stat_r, comp_at_pixel]
    if gfs_r is not None:
        parts.append(gfs_r)
    return np.concatenate(parts, axis=1)


def gfs_ctx_rows(X_t: np.ndarray, grid: torch.Tensor, row_r: np.ndarray, row_c: np.ndarray) -> np.ndarray:
    """Interpola GFS (N,17,13,4) a WRF y devuelve (R, 4) en las filas (r, c) pedidas."""
    out = []
    with torch.no_grad():
        for s in range(0, len(X_t), 256):
            x = torch.from_numpy(X_t[s : s + 256])
            out.append(interpolate_gfs_to_wrf(x, grid).numpy())
    maps = np.concatenate(out, axis=0)  # (N, 70, 35, 4)
    return np.stack([maps[i, row_r[i], row_c[i]] for i in range(len(row_r))], axis=0)


def fit_simplex(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pesos no negativos que suman 1 (nnls + normalización)."""
    try:
        from scipy.optimize import nnls

        w, _ = nnls(P, y, maxiter=2000)
        return (w / max(w.sum(), 1e-8)).astype(np.float64)
    except ImportError:  # fallback: gradiente proyectado
        m = P.shape[1]
        w = np.full(m, 1.0 / m, dtype=np.float64)
        PtP = (P.T @ P) / len(y) + 1e-3 * np.eye(m)
        Pty = (P.T @ y) / len(y)
        step = 1.0 / (np.linalg.norm(PtP, ord=2) + 1e-8)
        for _ in range(1000):
            w = w - step * (PtP @ w - Pty)
            u = np.sort(w)[::-1]
            cssv = np.cumsum(u) - 1.0
            ind = np.arange(1, m + 1)
            cond = u - cssv / ind > 0
            rho = ind[cond][-1]
            theta = cssv[cond][-1] / float(rho)
            w = np.maximum(w - theta, 0.0)
        return w


def skill_var(pred: np.ndarray, true: np.ndarray, v_idx: int) -> float:
    rmse = np.sqrt(np.mean((pred.astype(np.float64) - true.astype(np.float64)) ** 2))
    return float(1.0 - rmse / PROXY_DENOM[v_idx])


# ---------------------------------------------------------------------------
# Stacking por corte
# ---------------------------------------------------------------------------

def run_cut_stacking(
    comps: list[dict],
    oof_times: np.ndarray,      # (Noof,) tiempos cubiertos por TODAS las componentes
    y_by_time: dict,            # time -> Y (70, 35, 4) fila de verdad
    X_by_time: dict,            # time -> X (17, 13, 4) GFS en t (para contexto)
    stat_feats: np.ndarray,     # (70, 35, 3)
    grid: torch.Tensor,
    cal_s: str,
    eval_s: str,
    eval_e: str,
    max_rows: int,
    seed: int = 0,
) -> dict:
    hours = extract_hours(oof_times)
    cal_mask = (oof_times >= cal_s) & (oof_times < eval_s)
    ev_mask = (oof_times >= eval_s) & (oof_times < eval_e) & ((hours % 3) == 0)
    if not cal_mask.any() or not ev_mask.any():
        return {}

    comp_cal = np.stack([c["pred"][cal_mask] for c in comps], axis=-1)  # (Nc, 70, 35, M)
    comp_ev = np.stack([c["pred"][ev_mask] for c in comps], axis=-1)
    y_cal = np.stack([y_by_time[t] for t in oof_times[cal_mask]])
    y_ev = np.stack([y_by_time[t] for t in oof_times[ev_mask]])
    x_cal = np.stack([X_by_time[t] for t in oof_times[cal_mask]])
    x_ev = np.stack([X_by_time[t] for t in oof_times[ev_mask]])

    P = 2450
    stat_cal = np.tile(stat_feats.reshape(P, 3), (len(comp_cal), 1))
    stat_ev = np.tile(stat_feats.reshape(P, 3), (len(comp_ev), 1))
    gfs_cal = gfs_ctx_rows(
        x_cal, grid,
        np.tile(np.repeat(np.arange(70), 35), len(comp_cal)),
        np.tile(np.tile(np.arange(35), 70), len(comp_cal)),
    )
    gfs_ev = gfs_ctx_rows(
        x_ev, grid,
        np.tile(np.repeat(np.arange(70), 35), len(comp_ev)),
        np.tile(np.tile(np.arange(35), 70), len(comp_ev)),
    )

    Xf_cal = rows_features(oof_times[cal_mask], comp_cal.reshape(-1, len(comps)), stat_cal, gfs_cal)
    Xf_ev = rows_features(oof_times[ev_mask], comp_ev.reshape(-1, len(comps)), stat_ev, gfs_ev)

    out = {"corte": [cal_s, eval_s, eval_e], "var": {}}
    for v_idx, v in enumerate(VARS):
        yc = y_cal[..., v_idx].reshape(-1)
        ye = y_ev[..., v_idx].reshape(-1)

        best_single = max(
            (
                c["name"],
                skill_var(c["pred"][ev_mask, ..., v_idx], y_ev[..., v_idx], v_idx),
            )
            for c in comps
        )
        P_cal = comp_cal[..., v_idx].reshape(-1, len(comps))
        w = fit_simplex(P_cal, yc)
        simplex_pred = (comp_ev[..., v_idx] * w[None, None, None, :]).sum(axis=-1).reshape(-1)
        sc_simplex = skill_var(simplex_pred, ye, v_idx)

        n = len(Xf_cal)
        idx = np.arange(n)
        rng = np.random.RandomState(seed)
        if n > max_rows:
            idx = rng.choice(n, max_rows, replace=False)
        model = HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.08,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=seed,
        )
        model.fit(Xf_cal[idx], yc[idx])
        stacked = model.predict(Xf_ev).astype(np.float32)
        sc_stacked = skill_var(stacked, ye, v_idx)

        out["var"][v] = {
            "mejor_componente": [best_single[0], round(best_single[1], 5)],
            "simplex": round(sc_simplex, 5),
            "stacker": round(sc_stacked, 5),
            "delta_stacker_vs_simplex": round(sc_stacked - sc_simplex, 5),
            "pesos_simplex": {c["name"]: round(float(x), 4) for c, x in zip(comps, w)},
        }
        print(
            f"  [{v}] single={best_single[1]:.4f} simplex={sc_simplex:.4f} "
            f"stacker={sc_stacked:.4f} (delta {sc_stacked - sc_simplex:+.5f})",
            flush=True,
        )
    out["score_simplex"] = round(float(np.mean([out["var"][v]["simplex"] for v in VARS])), 5)
    out["score_stacker"] = round(float(np.mean([out["var"][v]["stacker"] for v in VARS])), 5)
    return out


# ---------------------------------------------------------------------------
# Submission final: stacker con todo el OOF disponible
# ---------------------------------------------------------------------------

def build_submission(
    comps: list[dict],
    oof_times: np.ndarray,
    y_by_time: dict,
    X_by_time: dict,
    stat_feats: np.ndarray,
    grid: torch.Tensor,
    te_X: np.ndarray,
    te_times: np.ndarray,
    submission_path: Path,
) -> None:
    P = 2450
    comp_all = np.stack([c["pred"] for c in comps], axis=-1)  # (Noof, 70, 35, M)
    y_all = np.stack([y_by_time[t] for t in oof_times])
    x_all = np.stack([X_by_time[t] for t in oof_times])
    stat_all = np.tile(stat_feats.reshape(P, 3), (len(oof_times), 1))
    gfs_all = gfs_ctx_rows(
        x_all, grid,
        np.tile(np.repeat(np.arange(70), 35), len(oof_times)),
        np.tile(np.tile(np.arange(35), 70), len(oof_times)),
    )
    Xf_all = rows_features(oof_times, comp_all.reshape(-1, len(comps)), stat_all, gfs_all)

    # Test: reconstruir filas desde los CSVs de cada componente
    test_csv = pd.read_csv(comps[0]["test"])
    ids = test_csv["id"].values
    parts = pd.Series(ids).str.split("_", expand=True)
    ts_arr = parts[0].values
    r_arr = parts[1].astype(int).values
    c_arr = parts[2].astype(int).values

    comp_test = np.zeros((len(ids), 4, len(comps)), dtype=np.float32)
    for k, c in enumerate(comps):
        df = pd.read_csv(c["test"])
        assert (df["id"].values == ids).all(), f"IDs no coinciden en {c['name']}"
        for v_idx, v in enumerate(VARS):
            comp_test[:, v_idx, k] = df[v].values.astype(np.float32)

    pos_te = {t: i for i, t in enumerate(te_times)}
    x_te = np.stack([te_X[pos_te[t]] for t in ts_arr])
    gfs_te = gfs_ctx_rows(x_te, grid, r_arr, c_arr)
    stat_te = stat_feats[r_arr, c_arr]

    sub = pd.DataFrame({"id": ids})
    for v_idx, v in enumerate(VARS):
        Xf_test = rows_features(ts_arr, comp_test[:, v_idx, :], stat_te, gfs_te)
        yv = y_all[..., v_idx].reshape(-1)
        model = HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.08,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=0,
        )
        model.fit(Xf_all, yv)
        pred = model.predict(Xf_test).astype(np.float32)
        sub[v] = np.round(pred, 3)
    sub["RH"] = np.clip(sub["RH"], 0.0, 100.0).round(3)
    sub.to_csv(submission_path, index=False)
    print(f"\nSubmission stacker guardada: {submission_path} ({len(sub)} filas)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="v6 stacker no-lineal por píxel")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--preds-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("models/v6_stack"))
    ap.add_argument("--submission", type=Path, default=None)
    ap.add_argument("--max-rows", type=int, default=400_000)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    tr = np.load(find_data_file("train.npz", args.data_dir))
    te = np.load(find_data_file("test.npz", args.data_dir))
    st = np.load(find_data_file("static.npz", args.data_dir))
    Ytr, ttr = tr["Y"].astype(np.float32), tr["times"].astype(str)
    Xtr, Xte, tte = tr["X"].astype(np.float32), te["X"].astype(np.float32), te["times"].astype(str)
    grid = torch.from_numpy(build_sampling_grid(st))
    stat_feats = build_static_feats(st)

    comps = []
    for f in sorted(args.preds_dir.glob("*_oof.npz")):
        name = f.name.removesuffix("_oof.npz")
        z = np.load(f)
        test_csv = args.preds_dir / f"{name}_test.csv"
        comps.append(
            {
                "name": name,
                "pred": z["pred"].astype(np.float32),
                "times": z["times"].astype(str),
                "test": str(test_csv) if test_csv.exists() else None,
            }
        )
    if not comps:
        raise SystemExit(f"No se encontraron componentes *_oof.npz en {args.preds_dir}")
    for c in comps:
        print(
            f"Componente: {c['name']} ({len(c['pred'])} filas OOF, "
            f"test={'si' if c['test'] else 'NO'})",
            flush=True,
        )

    # Verificar alineación de tiempos entre componentes y con train.npz
    times0 = comps[0]["times"]
    assert all(np.array_equal(c["times"], times0) for c in comps), "Los OOF deben compartir los mismos times"
    pos_tr = {t: i for i, t in enumerate(ttr)}
    assert set(times0).issubset(pos_tr), "Hay tiempos OOF fuera de train.npz"
    y_by_time = {t: Ytr[pos_tr[t]] for t in times0}
    x_by_time = {t: Xtr[pos_tr[t]] for t in times0}

    report = {"componentes": [c["name"] for c in comps], "cortes": []}
    for cal_s, eval_s, eval_e in CUTS:
        t_c = time.perf_counter()
        cut = run_cut_stacking(
            comps, times0, y_by_time, x_by_time, stat_feats, grid,
            cal_s, eval_s, eval_e, args.max_rows,
        )
        if cut:
            report["cortes"].append(cut)
            print(
                f"  => corte {cal_s}->{eval_e}: simplex={cut['score_simplex']} "
                f"stacker={cut['score_stacker']} ({time.perf_counter() - t_c:.1f}s)",
                flush=True,
            )

    if report["cortes"]:
        report["media"] = {
            "simplex": round(float(np.mean([c["score_simplex"] for c in report["cortes"]])), 5),
            "stacker": round(float(np.mean([c["score_stacker"] for c in report["cortes"]])), 5),
        }
        print(
            f"\nMedia 3 cortes: simplex={report['media']['simplex']} "
            f"stacker={report['media']['stacker']}",
            flush=True,
        )

    (args.output / "stacker_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if args.submission is not None:
        missing = [c["name"] for c in comps if c["test"] is None]
        if missing:
            raise SystemExit(f"Faltan *_test.csv para: {missing}")
        build_submission(
            comps, times0, y_by_time, x_by_time, stat_feats, grid,
            Xte, tte, args.submission,
        )

    print(f"\nReporte: {args.output / 'stacker_report.json'} | {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
