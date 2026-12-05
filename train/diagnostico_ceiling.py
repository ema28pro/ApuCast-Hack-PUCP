"""Diagnóstico de techo (ceiling) y sesgo estacional — ApuCast v6.

Responde ANTES de invertir más GPU, en ~5-10 min de CPU:

  1. ¿Cuánto vale la interpolación directa GFS -> WRF?          (suelo de modelos residuales)
  2. ¿Cuánto vale corregir sesgo estático (hora + píxel)?        (lo "aprendible barato")
  3. ¿Cuál es el techo análogo kNN del mapeo X -> Y?             (proxy del error irreducible)
  4. ¿Infla el sesgo estacional Feb-Jun el denominador?          (free-lunch de la métrica)
  5. ¿Qué horas evalúa Kaggle? (audita sample_submission.csv) y desglose hora/altitud.

Uso (Kaggle, CPU basta):
    python train/diagnostico_ceiling.py \
        --data-dir /kaggle/input/hackathon-ia-pucp-2026 \
        --output models/v6_diag

Salida: models/v6_diag/diagnostico_ceiling.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from apucast_v4_features import (
    VARS,
    LAGS,
    CENTER_IDX,
    build_centered_windows,
    build_sampling_grid,
    compute_climatology,
    extract_hours,
    interpolate_gfs_to_wrf,
)

CUTS = (
    ("2024050900", "2024051600", "2024060100"),
    ("2024052500", "2024060100", "2024061600"),
    ("2024060900", "2024061600", "2024070100"),
)
PROXY_DENOM = np.array([25.36, 2.0652, 2.6776, 2.0876], dtype=np.float64)
LAG_M3_IDX = LAGS.index(-3)
LAG_P3_IDX = LAGS.index(3)


def find_data_file(name: str, data_dir: Path | None) -> Path:
    import glob

    if data_dir is not None:
        c = data_dir / name
        if c.exists():
            return c
    for pat in (f"/kaggle/input/**/{name}", f"../data/**/{name}", f"data/**/{name}", f"**/{name}"):
        hits = glob.glob(pat, recursive=True)
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(f"No se encontró {name}.")


def evaluate_skill(pred: np.ndarray, true: np.ndarray, denom: np.ndarray) -> dict:
    rmse = np.sqrt(np.mean((pred.astype(np.float64) - true.astype(np.float64)) ** 2, axis=(0, 1, 2)))
    ratios = rmse / denom
    return {
        "score": float(1.0 - ratios.mean()),
        "rmse": {v: float(r) for v, r in zip(VARS, rmse)},
        "skill_per_var": {v: float(1.0 - r) for v, r in zip(VARS, ratios)},
    }


def clip_physical(pred: np.ndarray) -> np.ndarray:
    out = pred.copy()
    out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
    return out


def gfs_interp_chunked(W: np.ndarray, grid: torch.Tensor, chunk: int = 256) -> np.ndarray:
    """Interpolación bilineal GFS (17,13) -> WRF (70,35) para W[:, CENTER_IDX]."""
    out = []
    with torch.no_grad():
        for s in range(0, len(W), chunk):
            x = torch.from_numpy(W[s : s + chunk, CENTER_IDX])
            out.append(interpolate_gfs_to_wrf(x, grid).numpy())
    return np.concatenate(out, axis=0)


def build_synoptic_matrix(W: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """Campo GFS en t + tendencias t-3->t y t->t+3 + armónicos horarios, aplanado."""
    flat_now = W[:, CENTER_IDX].reshape(len(W), -1)
    flat_past = (W[:, CENTER_IDX] - W[:, LAG_M3_IDX]).reshape(len(W), -1)
    flat_fut = (W[:, LAG_P3_IDX] - W[:, CENTER_IDX]).reshape(len(W), -1)
    ang1 = 2.0 * np.pi * hours / 24.0
    ang2 = 4.0 * np.pi * hours / 24.0
    hh = np.column_stack([np.sin(ang1), np.cos(ang1), np.sin(ang2), np.cos(ang2)]).astype(np.float32)
    return np.concatenate([flat_now, flat_past, flat_fut, hh], axis=1).astype(np.float64)


def analog_bank_predict(
    W_trn: np.ndarray,
    Y_trn: np.ndarray,
    h_trn: np.ndarray,
    gf_trn: np.ndarray,
    W_q: np.ndarray,
    h_q: np.ndarray,
    gf_q: np.ndarray,
    n_pca: int = 32,
    k: int = 16,
    same_hour: bool = True,
) -> np.ndarray:
    """kNN en espacio PCA sinóptico + corrección delta al nivel GFS del query.

    pred = media ponderada de Y de análogos + (GFS_interp(query) - media ponderada de GFS_interp(análogos))
    """
    F_trn = build_synoptic_matrix(W_trn, h_trn)
    F_q = build_synoptic_matrix(W_q, h_q)

    pca = PCA(n_components=min(n_pca, F_trn.shape[1]), random_state=0).fit(F_trn)
    pca_sd = np.clip(np.sqrt(pca.explained_variance_), 1e-6, None)
    Z_trn = pca.transform(F_trn) / pca_sd  # transform() ya centra
    Z_q = pca.transform(F_q) / pca_sd

    if same_hour:
        allowed = {int(h): np.flatnonzero(h_trn == h) for h in np.unique(h_trn)}

    nn = NearestNeighbors(n_neighbors=min(k, len(Z_trn)))
    nn.fit(Z_trn)
    dist, idx = nn.kneighbors(Z_q)  # (Q, k)

    pred = np.zeros((len(W_q), 70, 35, 4), dtype=np.float64)
    for i in range(len(W_q)):
        ids = idx[i]
        if same_hour:
            cand = allowed[int(h_q[i])]
            mask = np.isin(ids, cand)
            if mask.sum() >= 3:
                ids = ids[mask]
                d = dist[i][mask]
            else:
                d = dist[i]
        else:
            d = dist[i]
        bw = max(d[-1], 1e-6)  # ancho local = distancia al k-ésimo vecino
        w = np.exp(-0.5 * (d / bw) ** 2).astype(np.float64)
        w = w / w.sum()

        y_analog = (w[:, None, None, None] * Y_trn[ids].astype(np.float64)).sum(axis=0)
        g_analog = (w[:, None, None, None] * gf_trn[ids].astype(np.float64)).sum(axis=0)
        pred[i] = y_analog + (gf_q[i].astype(np.float64) - g_analog)

    return clip_physical(pred.astype(np.float32))


def static_bias_predict(W_trn, Y_trn, h_trn, gf_trn, W_q, h_q, gf_q, mode: str) -> np.ndarray:
    """Corrección estática: sesgo por hora (mode='hour') o por hora+píxel (mode='pixel')."""
    resid = Y_trn.astype(np.float64) - gf_trn.astype(np.float64)  # (N, 70, 35, 4)
    if mode == "hour":
        bias = np.zeros((24, 70, 35, 4), dtype=np.float64)
        for hh in range(24):
            m = h_trn == hh
            bias[hh] = resid[m].mean(axis=0) if m.any() else 0.0
        corr = bias[h_q]
    else:
        bias = np.zeros((24, 70, 35, 4), dtype=np.float64)
        for hh in range(24):
            m = h_trn == hh
            bias[hh] = resid[m].mean(axis=0) if m.any() else 0.0
        corr = bias[h_q]
    return clip_physical((gf_q.astype(np.float64) + corr).astype(np.float32))


def altitude_bands(dem: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "<2000": dem < 2000,
        "2000-4000": (dem >= 2000) & (dem <= 4000),
        ">4000": dem > 4000,
    }


def score_by_group(
    pred: np.ndarray, true: np.ndarray, hours: np.ndarray, dem: np.ndarray, denom: np.ndarray
) -> dict:
    out = {}
    for h in (0, 3, 6, 9, 12, 15, 18, 21):
        m = hours == h
        if m.any():
            rmse = np.sqrt(np.mean((pred[m].astype(np.float64) - true[m].astype(np.float64)) ** 2, axis=(0, 1, 2)))
            out[f"{h:02d}UTC"] = {
                "score": float(1.0 - (rmse / denom).mean()),
                "per_var": {v: float(1.0 - r) for v, r in zip(VARS, rmse / denom)},
            }
    for name, band in altitude_bands(dem).items():
        rmse = np.sqrt(np.mean((pred[:, band].astype(np.float64) - true[:, band].astype(np.float64)) ** 2, axis=(0, 1, 2)))
        out[name] = {
            "score": float(1.0 - (rmse / denom).mean()),
            "per_var": {v: float(1.0 - r) for v, r in zip(VARS, rmse / denom)},
        }
    return out


def audit_gaps(times: np.ndarray) -> dict:
    """Días faltantes y días parciales (<24h) de una serie horaria."""
    dates = np.array([str(t)[:8] for t in times])
    uniq = np.unique(dates)
    full_range = pd.date_range(uniq.min(), uniq.max(), freq="D").strftime("%Y%m%d").values
    missing = [d for d in full_range if d not in set(uniq)]
    partial = {d: int((dates == d).sum()) for d in uniq if (dates == d).sum() < 24}
    return {
        "dias_presentes": int(len(uniq)),
        "dias_faltantes": missing,
        "dias_parciales_horas": partial,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Diagnóstico de techo y sesgo estacional ApuCast")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=Path("models/v6_diag"))
    ap.add_argument("--n-pca", type=int, default=32)
    ap.add_argument("--k", type=int, default=16)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    tr = np.load(find_data_file("train.npz", args.data_dir))
    te = np.load(find_data_file("test.npz", args.data_dir))
    st = np.load(find_data_file("static.npz", args.data_dir))
    Xtr, Ytr, ttr = tr["X"].astype(np.float32), tr["Y"].astype(np.float32), tr["times"].astype(str)
    htr = extract_hours(ttr)
    grid_np = build_sampling_grid(st)
    grid = torch.from_numpy(grid_np)
    dem = st["dem"].astype(np.float64)
    Wtr = build_centered_windows(Xtr, ttr)
    gf_tr = gfs_interp_chunked(Wtr, grid)
    print(f"Data cargada en {time.perf_counter() - t0:.1f}s | train={len(Xtr)}h", flush=True)

    report: dict = {"componentes_por_corte": [], "deriva_estacional": {}, "sample_submission": {}, "huecos": {}}

    # ------------------------------------------------------------------
    # Auditoría de huecos (días sin las 24 horas)
    # ------------------------------------------------------------------
    report["huecos"] = {
        "train": audit_gaps(ttr),
        "test": audit_gaps(te["times"].astype(str)),
    }
    print(
        "Huecos train:",
        report["huecos"]["train"]["dias_presentes"], "días presentes |",
        len(report["huecos"]["train"]["dias_faltantes"]), "días faltantes |",
        len(report["huecos"]["train"]["dias_parciales_horas"]), "días parciales",
        flush=True,
    )
    print(
        "Huecos test :",
        report["huecos"]["test"]["dias_presentes"], "días presentes |",
        len(report["huecos"]["test"]["dias_faltantes"]), "días faltantes |",
        len(report["huecos"]["test"]["dias_parciales_horas"]), "días parciales",
        flush=True,
    )

    # ------------------------------------------------------------------
    # sample_submission: ¿qué horas evalúa Kaggle?
    # ------------------------------------------------------------------
    sample = pd.read_csv(find_data_file("sample_submission.csv", args.data_dir))
    parts = sample["id"].str.split("_", expand=True)
    ts = parts[0]
    hours = ts.str.slice(8, 10).astype(int)
    unique_ts = np.unique(ts.values)
    report["sample_submission"] = {
        "filas": int(len(sample)),
        "timestamps_unicos": int(len(unique_ts)),
        "filas_por_timestamp": int(parts[1].nunique()) * int(parts[2].nunique()),
        "horas_por_dia": sorted(int(h) for h in np.unique(hours.values)),
        "fecha_min": str(unique_ts.min()),
        "fecha_max": str(unique_ts.max()),
    }
    print("sample_submission:", json.dumps(report["sample_submission"]), flush=True)

    # ------------------------------------------------------------------
    # Cortes temporales (protocolo v4)
    # ------------------------------------------------------------------
    for cut_i, (cal_s, eval_s, eval_e) in enumerate(CUTS):
        trn_idx = np.flatnonzero(ttr < cal_s)
        eval_idx = np.flatnonzero((ttr >= eval_s) & (ttr < eval_e) & ((htr % 3) == 0))
        if not len(eval_idx):
            continue
        W_trn, Y_trn_, h_trn_, gf_t = Wtr[trn_idx], Ytr[trn_idx], htr[trn_idx], gf_tr[trn_idx]
        W_ev, Y_ev, h_ev, gf_e = Wtr[eval_idx], Ytr[eval_idx], htr[eval_idx], gf_tr[eval_idx]

        # Denominadores: referencia train-clim, eval-clim y proxy oficial
        clim_trn = compute_climatology(Y_trn_, ttr[trn_idx])
        clim_ev = compute_climatology(Y_ev, ttr[eval_idx])
        denom_train_ref = np.sqrt(np.mean((clim_trn[h_ev].astype(np.float64) - Y_ev.astype(np.float64)) ** 2, axis=(0, 1, 2)))
        denom_eval_ref = np.sqrt(np.mean((clim_ev[h_ev].astype(np.float64) - Y_ev.astype(np.float64)) ** 2, axis=(0, 1, 2)))

        cut = {
            "corte": [cal_s, eval_s, eval_e],
            "n_train": int(len(trn_idx)),
            "n_eval": int(len(eval_idx)),
            "denom_train_ref": {v: float(x) for v, x in zip(VARS, denom_train_ref)},
            "denom_eval_ref": {v: float(x) for v, x in zip(VARS, denom_eval_ref)},
            "denom_proxy": {v: float(x) for v, x in zip(VARS, PROXY_DENOM)},
            "free_lunch_estacional_por_var": {
                v: float((a - b) / max(a, 1e-6)) for v, a, b in zip(VARS, denom_train_ref, denom_eval_ref)
            },
        }

        # --- Componente 1: GFS interp puro ---------------------------------
        p_gfs = gf_e
        cut["gfs_interp"] = evaluate_skill(p_gfs, Y_ev, PROXY_DENOM)

        # --- Componente 2: GFS + sesgo por hora -----------------------------
        p_hb = static_bias_predict(W_trn, Y_trn_, h_trn_, gf_t, W_ev, h_ev, gf_e, "hour")
        cut["gfs_hour_bias"] = evaluate_skill(p_hb, Y_ev, PROXY_DENOM)

        # --- Componente 3: GFS + sesgo por hora+píxel -----------------------
        p_pb = static_bias_predict(W_trn, Y_trn_, h_trn_, gf_t, W_ev, h_ev, gf_e, "pixel")
        cut["gfs_pixel_bias"] = evaluate_skill(p_pb, Y_ev, PROXY_DENOM)

        # --- Componente 4: análogo kNN + delta ------------------------------
        t_a = time.perf_counter()
        p_an = analog_bank_predict(
            W_trn, Y_trn_, h_trn_, gf_t, W_ev, h_ev, gf_e,
            n_pca=args.n_pca, k=args.k, same_hour=True,
        )
        cut["analog_knn_delta"] = evaluate_skill(p_an, Y_ev, PROXY_DENOM)
        cut["analog_seconds"] = round(time.perf_counter() - t_a, 1)

        # Desglose hora/altitud del mejor componente y del suelo GFS (solo último corte)
        if cut_i == len(CUTS) - 1:
            cut["breakdown_gfs_interp"] = score_by_group(p_gfs, Y_ev, h_ev, dem, PROXY_DENOM)
            cut["breakdown_analog_delta"] = score_by_group(p_an, Y_ev, h_ev, dem, PROXY_DENOM)

        for name in ("gfs_interp", "gfs_hour_bias", "gfs_pixel_bias", "analog_knn_delta"):
            print(
                f"  [corte {cut_i + 1}] {name:<16} score={cut[name]['score']:.4f} | {cut[name]['skill_per_var']}",
                flush=True,
            )
        print(
            f"  [corte {cut_i + 1}] denom train_ref={np.round(denom_train_ref, 2)} eval_ref={np.round(denom_eval_ref, 2)}",
            flush=True,
        )
        report["componentes_por_corte"].append(cut)

    # ------------------------------------------------------------------
    # Deriva estacional de la climatología dentro del train (Feb -> Jun)
    # ------------------------------------------------------------------
    months = sorted(np.unique(np.array([t[:6] for t in ttr])))
    clim_by_month = {}
    for m in months:
        mask = np.array([t[:6] for t in ttr]) == m
        clim_by_month[m] = compute_climatology(Ytr[mask], ttr[mask])  # (24, 70, 35, 4)
    drift = {}
    for i in range(1, len(months)):
        prev, cur = months[i - 1], months[i]
        d = np.abs(clim_by_month[cur].astype(np.float64) - clim_by_month[prev].astype(np.float64))
        drift[f"{prev}->{cur}"] = {
            v: float(d[..., k].mean()) for k, v in enumerate(VARS)
        }
    total = np.abs(clim_by_month[months[-1]].astype(np.float64) - clim_by_month[months[0]].astype(np.float64))
    drift["total"] = {v: float(total[..., k].mean()) for k, v in enumerate(VARS)}
    drift["std_intermensual"] = {
        v: float(np.std(np.stack([clim_by_month[m][..., k] for m in months]), axis=0).mean())
        for k, v in enumerate(VARS)
    }
    report["deriva_estacional"] = {"meses": months, **drift}
    print("Deriva estacional Feb->Jun (media |delta| por var):", drift["total"], flush=True)

    (args.output / "diagnostico_ceiling.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nReporte guardado en {args.output / 'diagnostico_ceiling.json'}", flush=True)
    print(
        "\nInterpretación rápida:\n"
        "  - analog_knn_delta ≈ techo del mapeo X->Y. Si ~0.53-0.55, 0.60 es inalcanzable; si >0.58, hay hueco.\n"
        "  - gfs_pixel_bias ≈ lo que logras sin red neuronal. La brecha vs tu blend actual (0.512) es lo que\n"
        "    gana la CNN; si el análogo le gana a tu blend, invierte en memoria análoga + delta.\n"
        "  - free_lunch_estacional: si train_ref >> eval_ref, la métrica premia acertar la estación de test;\n"
        "    por eso el residuo PURO sobre GFS (v5) importa.\n"
        "  - breakdown: mira qué horas/bandas de altitud fallan más en el análogo -> ahí está el hueco real.",
        flush=True,
    )


if __name__ == "__main__":
    main()
