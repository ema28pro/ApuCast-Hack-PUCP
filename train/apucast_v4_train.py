"""ApuCast v4.2: Entrenamiento reproducible, backtest cronológico y ensamble de 5 familias.

Familias:
  - resunet : ResUNetSE + Bottleneck Multi-Head Self-Attention (EDSR + SpatialFiLM)
  - fno     : FNO2DResNet (Fourier Neural Operator 32-bit + ConvNeXt sin Norm + FiLM)
  - convgru : TemporalConvGRUNet (Bidirectional ConvGRU 12 lags + Dilated EDSR + FiLM)
  - lgbm    : PixelLightGBM (GBDT no-lineal por variable sobre 37 features físicos)
  - ridge   : SynopticPixelRidge (transferencia lineal por píxel con PCA sinóptico)
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from apucast_v4_features import (
    VARS,
    build_centered_windows,
    build_sampling_grid,
    build_topographic_features,
    compute_climatology,
    extract_hours,
)
from apucast_v4_models import ModelEMA, PixelLightGBM, SkillScoreLoss, SynopticPixelRidge, create_model

HAS_LGBM = importlib.util.find_spec("lightgbm") is not None
FAMILIES = ("resunet", "fno", "convgru", "lgbm", "ridge") if HAS_LGBM else ("resunet", "fno", "convgru", "ridge")

CUTS = (
    ("2024050900", "2024051600", "2024060100"),
    ("2024052500", "2024060100", "2024061600"),
    ("2024060900", "2024061600", "2024070100"),
)
PROXY_DENOM = np.array([25.36, 2.0652, 2.6776, 2.0876], dtype=np.float64)


def find_data_file(name: str, data_dir: Path | None = None) -> Path:
    if data_dir is not None:
        candidate = data_dir / name
        if candidate.exists():
            return candidate
    for pat in (f"/kaggle/input/**/{name}", f"../data/**/{name}", f"data/**/{name}", f"**/{name}"):
        hits = glob.glob(pat, recursive=True)
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(f"No se encontró {name}. Coloca la data oficial en data/ o /kaggle/input/.")


def load_dataset(data_dir: Path | None = None) -> dict:
    tr = np.load(find_data_file("train.npz", data_dir))
    te = np.load(find_data_file("test.npz", data_dir))
    st = np.load(find_data_file("static.npz", data_dir))
    sample_path = find_data_file("sample_submission.csv", data_dir)

    Xtr, Ytr, ttr = tr["X"].astype(np.float32), tr["Y"].astype(np.float32), tr["times"].astype(str)
    Xte, tte = te["X"].astype(np.float32), te["times"].astype(str)

    Wtr = build_centered_windows(Xtr, ttr)
    Wte = build_centered_windows(Xte, tte)
    grid = build_sampling_grid(st)
    topo, dz_dx_u, dz_dy_u = build_topographic_features(st)

    return {
        "Xtr": Xtr,
        "Ytr": Ytr,
        "ttr": ttr,
        "htr": extract_hours(ttr),
        "Wtr": Wtr,
        "Xte": Xte,
        "tte": tte,
        "hte": extract_hours(tte),
        "Wte": Wte,
        "grid": grid,
        "topo": topo,
        "dz_dx_u": dz_dx_u,
        "dz_dy_u": dz_dy_u,
        "sample_path": sample_path,
    }


def compute_buffers(data: dict, trn_idx: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    X_trn = data["Xtr"][trn_idx]
    Y_trn = data["Ytr"][trn_idx]
    t_trn = data["ttr"][trn_idx]
    h_trn = data["htr"][trn_idx]

    mu_x = X_trn.mean(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    sd_x = np.clip(X_trn.std(axis=(0, 1, 2), dtype=np.float64), 1e-4, None).astype(np.float32)
    clim = compute_climatology(Y_trn, t_trn)
    anom = Y_trn - clim[h_trn]
    anom_sd = np.clip(anom.std(axis=(0, 1, 2), dtype=np.float64), 1e-4, None).astype(np.float32)
    clim_rmse_trn = np.clip(np.sqrt(np.mean(anom.astype(np.float64) ** 2, axis=(0, 1, 2))), 1e-4, None).astype(np.float32)

    return {
        "grid": torch.from_numpy(data["grid"]).to(device),
        "topo": torch.from_numpy(data["topo"]).to(device),
        "dz_dx_u": torch.from_numpy(data["dz_dx_u"]).to(device),
        "dz_dy_u": torch.from_numpy(data["dz_dy_u"]).to(device),
        "mu_x": torch.from_numpy(mu_x).to(device),
        "sd_x": torch.from_numpy(sd_x).to(device),
        "clim": torch.from_numpy(clim).to(device),
        "anom_sd": torch.from_numpy(anom_sd).to(device),
        "clim_rmse_trn": torch.from_numpy(clim_rmse_trn).to(device),
    }


def make_recency_weights(n: int, lo: float = 0.75, hi: float = 1.35) -> np.ndarray:
    """Rampa suave de recencia temporal (prioriza meses recientes cercanos al invierno jul-ago)."""
    if n <= 1:
        return np.ones(n, dtype=np.float32)
    w = np.linspace(lo, hi, n, dtype=np.float32)
    return w / float(w.mean())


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


@torch.inference_mode()
def predict_model(
    model: torch.nn.Module,
    W: np.ndarray,
    hours: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    preds = []
    use_amp = device.type == "cuda"
    for s in range(0, len(W), batch_size):
        xb = torch.from_numpy(W[s : s + batch_size]).to(device, non_blocking=True)
        hb = torch.from_numpy(hours[s : s + batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            pb = model(xb, hb)
        preds.append(pb.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


def train_single_model(
    family: str,
    data: dict,
    trn_idx: np.ndarray,
    val_idx: np.ndarray | None,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    wind_speed_weight: float,
    patience: int,
    device: torch.device,
    fast_cpu: bool = False,
) -> tuple[torch.nn.Module, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    buffers = compute_buffers(data, trn_idx, device)
    model = create_model(family, buffers, fast_cpu=fast_cpu).to(device)
    ema = ModelEMA(model, decay=0.985 if len(trn_idx) > 500 else 0.95)
    criterion = SkillScoreLoss(buffers["clim_rmse_trn"], wind_speed_weight=wind_speed_weight).to(device)

    # Pesos suaves de recencia indexados por posición dentro de trn_idx (ya ordenado cronológicamente)
    rec_w = make_recency_weights(len(trn_idx), lo=0.75, hi=1.35)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, (len(trn_idx) + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.10 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rng = np.random.RandomState(seed)
    best_score = -1e9
    best_state = None
    best_epoch = epochs
    no_improve = 0
    t0 = time.perf_counter()

    if val_idx is not None and len(val_idx) > 0:
        clim_np = buffers["clim"].cpu().numpy()
        clim_val = clim_np[data["htr"][val_idx]]
        denom_val = np.clip(
            np.sqrt(np.mean((clim_val.astype(np.float64) - data["Ytr"][val_idx].astype(np.float64)) ** 2, axis=(0, 1, 2))),
            1e-4,
            None,
        )
    else:
        denom_val = None

    pos_order = np.arange(len(trn_idx))
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(pos_order)
        for s in range(0, len(pos_order), batch_size):
            p_b = pos_order[s : s + batch_size]
            b = trn_idx[p_b]
            xb = torch.from_numpy(data["Wtr"][b]).to(device, non_blocking=True)
            hb = torch.from_numpy(data["htr"][b]).to(device, non_blocking=True)
            yb = torch.from_numpy(data["Ytr"][b]).to(device, non_blocking=True)
            wb = torch.from_numpy(rec_w[p_b]).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(xb, hb)
                loss = criterion(pred, yb, sample_weights=wb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

        if val_idx is not None and len(val_idx) > 0:
            eval_net = ema.ema if ep >= max(3, epochs // 5) else model
            p_val = clip_physical(predict_model(eval_net, data["Wtr"][val_idx], data["htr"][val_idx], device))
            res = evaluate_skill(p_val, data["Ytr"][val_idx], denom_val)
            if res["score"] > best_score + 1e-4:
                best_score = res["score"]
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if patience > 0 and no_improve >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        model.load_state_dict(ema.ema.state_dict())

    elapsed = time.perf_counter() - t0
    info = {
        "family": family,
        "seed": seed,
        "params": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": int(best_epoch),
        "best_val_score": None if best_score < -1e8 else float(best_score),
        "seconds": round(elapsed, 2),
    }
    return model, info


def fit_simplex_weights(pred_list: list[np.ndarray], target: np.ndarray, l2_reg: float = 1e-3) -> dict[str, list[float]]:
    """Ajusta pesos exactos no negativos que suman 1 por cada variable (RH, T, U, V).

    FIX v4.2: centra y escala P y y antes del QP para que T (en Kelvin ~285 K)
    y RH (~60 %) tengan el mismo condicionamiento numérico que U y V.
    """
    m = len(pred_list)
    weights_per_var: dict[str, list[float]] = {}
    for v_idx, v_name in enumerate(VARS):
        y_raw = target[..., v_idx].reshape(-1).astype(np.float64)
        y_mu = float(y_raw.mean())
        y_sd = float(max(y_raw.std(), 1e-4))
        y = (y_raw - y_mu) / y_sd
        P = np.stack([(p[..., v_idx].reshape(-1).astype(np.float64) - y_mu) / y_sd for p in pred_list], axis=1)

        w = np.full(m, 1.0 / m, dtype=np.float64)
        PtP = (P.T @ P) / len(y) + l2_reg * np.eye(m)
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
        weights_per_var[v_name] = [float(x) for x in w]
    return weights_per_var


def blend_predictions(pred_list: list[np.ndarray], weights_per_var: dict[str, list[float]]) -> np.ndarray:
    out = np.zeros_like(pred_list[0], dtype=np.float32)
    for v_idx, v_name in enumerate(VARS):
        ws = weights_per_var[v_name]
        acc = np.zeros_like(pred_list[0][..., v_idx], dtype=np.float64)
        for p, w in zip(pred_list, ws):
            acc += w * p[..., v_idx].astype(np.float64)
        out[..., v_idx] = acc.astype(np.float32)
    return clip_physical(out)


def run_backtest(
    data: dict,
    families: tuple[str, ...],
    seeds: tuple[int, ...],
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    output_dir: Path,
    device: torch.device,
    fast_cpu: bool = False,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    times = data["ttr"]
    hours = data["htr"]
    sampled = (hours % 3) == 0

    all_cal_preds: dict[str, list[np.ndarray]] = {f: [] for f in families}
    all_cal_truth: list[np.ndarray] = []
    best_epochs_per_fam: dict[str, list[int]] = {f: [] for f in families if f not in ("ridge", "lgbm")}
    cut_reports = []

    for cut_idx, (cal_start, eval_start, eval_end) in enumerate(CUTS):
        trn_idx = np.flatnonzero(times < cal_start)
        cal_idx = np.flatnonzero((times >= cal_start) & (times < eval_start))
        eval_idx = np.flatnonzero((times >= eval_start) & (times < eval_end) & sampled)
        if len(trn_idx) == 0 or len(cal_idx) == 0 or len(eval_idx) == 0:
            continue

        print(f"\n=== Corte {cut_idx + 1}: train<{cal_start} ({len(trn_idx)}h) | cal={len(cal_idx)}h | eval={len(eval_idx)}h ===", flush=True)
        fam_cal_preds = {}
        fam_eval_preds = {}
        fam_metrics = {}

        for fam in families:
            if fam == "ridge":
                t0 = time.perf_counter()
                clim_trn = compute_climatology(data["Ytr"][trn_idx], times[trn_idx])
                ridge = SynopticPixelRidge(n_pca=24, alpha_frac=0.08).fit(
                    data["Wtr"][trn_idx], data["Ytr"][trn_idx], hours[trn_idx], data["grid"], clim_trn
                )
                p_cal = clip_physical(ridge.predict(data["Wtr"][cal_idx], hours[cal_idx], data["grid"]))
                p_eval = clip_physical(ridge.predict(data["Wtr"][eval_idx], hours[eval_idx], data["grid"]))
                dt = time.perf_counter() - t0
                fam_cal_preds[fam] = p_cal
                fam_eval_preds[fam] = p_eval
                all_cal_preds[fam].append(p_cal)
                fam_metrics[fam] = evaluate_skill(p_eval, data["Ytr"][eval_idx], PROXY_DENOM)
                print(f"  -> ridge eval proxy: {fam_metrics[fam]['score']:.4f} ({dt:.1f}s) | {fam_metrics[fam]['skill_per_var']}", flush=True)
                continue

            if fam == "lgbm":
                t0 = time.perf_counter()
                clim_trn = compute_climatology(data["Ytr"][trn_idx], times[trn_idx])
                rec_w = make_recency_weights(len(trn_idx), lo=0.75, hi=1.35)
                lgbm = PixelLightGBM(
                    max_rows=100_000 if fast_cpu else 240_000,
                    n_estimators=200 if fast_cpu else 450,
                    num_leaves=31 if fast_cpu else 63,
                ).fit(
                    data["Wtr"][trn_idx],
                    data["Ytr"][trn_idx],
                    hours[trn_idx],
                    data["grid"],
                    data["topo"],
                    data["dz_dx_u"],
                    data["dz_dy_u"],
                    clim_trn,
                    sample_weights=rec_w,
                )
                p_cal = clip_physical(
                    lgbm.predict(data["Wtr"][cal_idx], hours[cal_idx], data["grid"], data["topo"], data["dz_dx_u"], data["dz_dy_u"])
                )
                p_eval = clip_physical(
                    lgbm.predict(data["Wtr"][eval_idx], hours[eval_idx], data["grid"], data["topo"], data["dz_dx_u"], data["dz_dy_u"])
                )
                dt = time.perf_counter() - t0
                fam_cal_preds[fam] = p_cal
                fam_eval_preds[fam] = p_eval
                all_cal_preds[fam].append(p_cal)
                fam_metrics[fam] = evaluate_skill(p_eval, data["Ytr"][eval_idx], PROXY_DENOM)
                print(f"  -> lgbm eval proxy: {fam_metrics[fam]['score']:.4f} ({dt:.1f}s) | {fam_metrics[fam]['skill_per_var']}", flush=True)
                continue

            p_cal_seeds, p_eval_seeds = [], []
            for seed in seeds:
                model, info = train_single_model(
                    family=fam,
                    data=data,
                    trn_idx=trn_idx,
                    val_idx=cal_idx,
                    seed=seed,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=lr,
                    weight_decay=2e-4,
                    wind_speed_weight=0.06,
                    patience=patience,
                    device=device,
                    fast_cpu=fast_cpu,
                )
                best_epochs_per_fam[fam].append(info["best_epoch"])
                p_cal_seeds.append(clip_physical(predict_model(model, data["Wtr"][cal_idx], hours[cal_idx], device)))
                p_eval_seeds.append(clip_physical(predict_model(model, data["Wtr"][eval_idx], hours[eval_idx], device)))
                print(f"  [{fam} s{seed}] val={info['best_val_score']:.4f} ep={info['best_epoch']} ({info['seconds']}s)", flush=True)

            p_cal = clip_physical(np.mean(p_cal_seeds, axis=0))
            p_eval = clip_physical(np.mean(p_eval_seeds, axis=0))
            fam_cal_preds[fam] = p_cal
            fam_eval_preds[fam] = p_eval
            all_cal_preds[fam].append(p_cal)
            fam_metrics[fam] = evaluate_skill(p_eval, data["Ytr"][eval_idx], PROXY_DENOM)
            print(f"  -> {fam} ensamble eval proxy: {fam_metrics[fam]['score']:.4f} | {fam_metrics[fam]['skill_per_var']}", flush=True)

        all_cal_truth.append(data["Ytr"][cal_idx])
        cal_list = [fam_cal_preds[f] for f in families]
        eval_list = [fam_eval_preds[f] for f in families]
        w_cut = fit_simplex_weights(cal_list, data["Ytr"][cal_idx])
        blend_eval = blend_predictions(eval_list, w_cut)
        eq_eval = clip_physical(np.mean(eval_list, axis=0))

        m_eq = evaluate_skill(eq_eval, data["Ytr"][eval_idx], PROXY_DENOM)
        m_cal = evaluate_skill(blend_eval, data["Ytr"][eval_idx], PROXY_DENOM)
        print(f"  => Mezcla uniforme: {m_eq['score']:.4f} | Mezcla calibrada: {m_cal['score']:.4f} | {m_cal['skill_per_var']}", flush=True)

        cut_reports.append({
            "corte": [cal_start, eval_start, eval_end],
            "familias": fam_metrics,
            "mezcla_uniforme": m_eq,
            "mezcla_calibrada": m_cal,
            "pesos_corte": w_cut,
        })

    if all_cal_truth:
        cat_truth = np.concatenate(all_cal_truth, axis=0)
        cat_preds = [np.concatenate(all_cal_preds[f], axis=0) for f in families]
        global_weights = fit_simplex_weights(cat_preds, cat_truth)
    else:
        global_weights = {v: [1.0 / len(families)] * len(families) for v in VARS}

    optimal_epochs = {
        f: max(6, int(round(float(np.median(eps)) * 1.15))) if eps else epochs
        for f, eps in best_epochs_per_fam.items()
    }
    mean_scores = {f: float(np.mean([c["familias"][f]["score"] for c in cut_reports])) for f in families} if cut_reports else {}
    summary = {
        "version": "v4.2",
        "families": list(families),
        "seeds": list(seeds),
        "epochs_max": epochs,
        "optimal_epochs_per_family": optimal_epochs,
        "mean_proxy_score_per_family": mean_scores,
        "mean_proxy_uniform": float(np.mean([c["mezcla_uniforme"]["score"] for c in cut_reports])) if cut_reports else None,
        "mean_proxy_calibrated": float(np.mean([c["mezcla_calibrada"]["score"] for c in cut_reports])) if cut_reports else None,
        "global_weights": global_weights,
        "cuts": cut_reports,
    }
    (output_dir / "backtest_v4.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def train_full_and_submit(
    data: dict,
    families: tuple[str, ...],
    seeds: tuple[int, ...],
    epochs_per_family: dict[str, int] | int,
    batch_size: int,
    lr: float,
    weights_per_var: dict[str, list[float]],
    output_dir: Path,
    submission_path: Path,
    device: torch.device,
    fast_cpu: bool = False,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_idx = np.arange(len(data["Xtr"]))

    buffers = compute_buffers(data, all_idx, torch.device("cpu"))
    np.savez_compressed(
        output_dir / "preprocesamiento_v4.npz",
        grid=buffers["grid"].numpy(),
        topo=buffers["topo"].numpy(),
        dz_dx_u=buffers["dz_dx_u"].numpy(),
        dz_dy_u=buffers["dz_dy_u"].numpy(),
        mu_x=buffers["mu_x"].numpy(),
        sd_x=buffers["sd_x"].numpy(),
        clim=buffers["clim"].numpy(),
        anom_sd=buffers["anom_sd"].numpy(),
    )

    fam_test_preds = []
    manifest_models = []
    for fam in families:
        if fam == "ridge":
            t0 = time.perf_counter()
            clim_all = compute_climatology(data["Ytr"], data["ttr"])
            ridge = SynopticPixelRidge(n_pca=24, alpha_frac=0.08).fit(
                data["Wtr"], data["Ytr"], data["htr"], data["grid"], clim_all
            )
            ridge_path = output_dir / "ridge_full.npz"
            ridge.save(ridge_path)
            fam_test_preds.append(clip_physical(ridge.predict(data["Wte"], data["hte"], data["grid"])))
            dt = round(time.perf_counter() - t0, 2)
            manifest_models.append({
                "family": "ridge",
                "checkpoint": ridge_path.name,
                "size_mb": round(ridge_path.stat().st_size / 1e6, 2),
                "seconds": dt,
            })
            print(f"  [FULL ridge] guardado en {ridge_path.name} ({round(ridge_path.stat().st_size / 1e6, 2)} MB, {dt}s)", flush=True)
            continue

        if fam == "lgbm":
            t0 = time.perf_counter()
            clim_all = compute_climatology(data["Ytr"], data["ttr"])
            rec_w = make_recency_weights(len(data["Xtr"]), lo=0.75, hi=1.35)
            lgbm = PixelLightGBM(
                max_rows=100_000 if fast_cpu else 300_000,
                n_estimators=200 if fast_cpu else 550,
                num_leaves=31 if fast_cpu else 63,
            ).fit(
                data["Wtr"],
                data["Ytr"],
                data["htr"],
                data["grid"],
                data["topo"],
                data["dz_dx_u"],
                data["dz_dy_u"],
                clim_all,
                sample_weights=rec_w,
            )
            lgbm_path = output_dir / "lgbm_full.joblib"
            lgbm.save(lgbm_path)
            fam_test_preds.append(
                clip_physical(lgbm.predict(data["Wte"], data["hte"], data["grid"], data["topo"], data["dz_dx_u"], data["dz_dy_u"]))
            )
            dt = round(time.perf_counter() - t0, 2)
            manifest_models.append({
                "family": "lgbm",
                "checkpoint": lgbm_path.name,
                "size_mb": round(lgbm_path.stat().st_size / 1e6, 2),
                "seconds": dt,
            })
            print(f"  [FULL lgbm] guardado en {lgbm_path.name} ({round(lgbm_path.stat().st_size / 1e6, 2)} MB, {dt}s)", flush=True)
            continue

        ep_fam = epochs_per_family[fam] if isinstance(epochs_per_family, dict) else int(epochs_per_family)
        seed_preds = []
        for seed in seeds:
            model, info = train_single_model(
                family=fam,
                data=data,
                trn_idx=all_idx,
                val_idx=None,
                seed=seed,
                epochs=ep_fam,
                batch_size=batch_size,
                lr=lr,
                weight_decay=2e-4,
                wind_speed_weight=0.06,
                patience=0,
                device=device,
                fast_cpu=fast_cpu,
            )
            ckpt_path = output_dir / f"{fam}_seed{seed}.pt"
            torch.save(model.state_dict(), ckpt_path)
            info["checkpoint"] = ckpt_path.name
            info["size_mb"] = round(ckpt_path.stat().st_size / 1e6, 2)
            manifest_models.append(info)
            print(f"  [FULL {fam} s{seed}] ep={ep_fam} guardado en {ckpt_path.name} ({info['size_mb']} MB, {info['seconds']}s)", flush=True)
            seed_preds.append(clip_physical(predict_model(model, data["Wte"], data["hte"], device)))
        fam_test_preds.append(clip_physical(np.mean(seed_preds, axis=0)))

    P_final = blend_predictions(fam_test_preds, weights_per_var)
    assert np.isfinite(P_final).all(), "Predicción final contiene NaN o Inf!"

    sample = pd.read_csv(data["sample_path"])
    pos = {k: i for i, k in enumerate(data["tte"])}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values
    r = parts[1].astype(int).values
    c = parts[2].astype(int).values

    sub = pd.DataFrame({"id": sample["id"]})
    for k, v in enumerate(VARS):
        sub[v] = P_final[ti, r, c, k].round(3)

    submission_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(submission_path, index=False)
    sha256 = hashlib.sha256(submission_path.read_bytes()).hexdigest()

    manifest = {
        "version": "v4.2-multifamily",
        "families": list(families),
        "seeds": list(seeds),
        "epochs_per_family": epochs_per_family,
        "fast_cpu": fast_cpu,
        "weights_per_var": weights_per_var,
        "models": manifest_models,
        "submission": str(submission_path),
        "rows": int(len(sub)),
        "sha256": sha256,
    }
    (output_dir / "manifest_v4.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSubmission generada: {submission_path} ({len(sub)} filas, SHA-256={sha256[:16]}...)", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="ApuCast v4.2 Multi-Family Downscaling Pipeline")
    parser.add_argument("--mode", choices=("validate", "train_full", "all"), default="all")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("models/v4"))
    parser.add_argument("--submission", type=Path, default=Path("submission_v4.csv"))
    parser.add_argument("--families", nargs="+", default=list(FAMILIES), choices=("resunet", "fno", "convgru", "lgbm", "ridge"))
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--backtest-seeds", type=int, default=1)
    parser.add_argument("--final-seeds", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--fast-cpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fast_cpu = args.fast_cpu or (device.type == "cpu")
    print(f"Dispositivo: {device} | fast_cpu={fast_cpu} | familias={args.families}", flush=True)

    data = load_dataset(args.data_dir)
    bt_seeds = tuple(range(args.backtest_seeds))
    final_seeds = tuple(range(args.final_seeds))
    families = tuple(args.families)

    weights_per_var = {v: [1.0 / len(families)] * len(families) for v in VARS}
    epochs_per_family: dict[str, int] | int = args.epochs
    if args.mode in ("validate", "all"):
        bt = run_backtest(
            data=data,
            families=families,
            seeds=bt_seeds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            output_dir=args.output,
            device=device,
            fast_cpu=fast_cpu,
        )
        weights_per_var = bt["global_weights"]
        epochs_per_family = bt["optimal_epochs_per_family"]
        print("\n=== Resumen Backtest v4.2 ===")
        print("Media por familia :", bt["mean_proxy_score_per_family"])
        print("Media mezcla unif.:", bt["mean_proxy_uniform"])
        print("Media mezcla cal. :", bt["mean_proxy_calibrated"])
        print("Épocas óptimas    :", epochs_per_family)
        print("Pesos calibrados  :", json.dumps(weights_per_var, indent=2))

    if args.mode in ("train_full", "all"):
        train_full_and_submit(
            data=data,
            families=families,
            seeds=final_seeds,
            epochs_per_family=epochs_per_family,
            batch_size=args.batch_size,
            lr=args.lr,
            weights_per_var=weights_per_var,
            output_dir=args.output,
            submission_path=args.submission,
            device=device,
            fast_cpu=fast_cpu,
        )


if __name__ == "__main__":
    main()
