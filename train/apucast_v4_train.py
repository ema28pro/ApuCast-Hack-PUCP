"""ApuCast v4.3: Dinámica de fluidos + TTA multi-paso + Especialista Viento + Especialista 00 UTC + LOFO.

Familias:
  - resunet   : ResUNetMultiStep (Self-Attention + multi-paso [t-1, t, t+1] + Temporal TTA)
  - fno       : FNO2DResNet (Fourier 32-bit + ConvNeXt sin Norm + fluidos 17x13)
  - convgru   : TemporalConvGRUNet (Bidirectional ConvGRU 12 lags + Dilated EDSR)
  - wind_spec : WindSpecialistNet (ResUNet+Attn dedicado 100 % a U y V)
  - ridge     : SynopticPixelRidge (transferencia lineal cerrada por píxel)
  + utc00     : Especialistas dedicados a 00 UTC (fine-tuning resunet + ridge en h == 0)
"""

from __future__ import annotations

import argparse
import copy
import gc
import glob
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from apucast_v4_features import (
    VARS,
    build_centered_windows,
    build_neighbor_indices,
    build_sampling_grid,
    build_topographic_features,
    compute_climatology,
    extract_hours,
)
from apucast_v4_models import (
    ModelEMA,
    SectorEOFMLP,
    SkillScoreLoss,
    SynopticPixelRidge,
    WindSkillLoss,
    create_model,
)

FAMILIES = ("resunet", "fno", "convgru", "wind_spec", "eof_mlp", "ridge")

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
    prev_tr, next_tr = build_neighbor_indices(ttr)
    prev_te, next_te = build_neighbor_indices(tte)
    grid = build_sampling_grid(st)
    topo, dz_dx_u, dz_dy_u = build_topographic_features(st)

    return {
        "Xtr": Xtr,
        "Ytr": Ytr,
        "ttr": ttr,
        "htr": extract_hours(ttr),
        "Wtr": Wtr,
        "prev_tr": prev_tr,
        "next_tr": next_tr,
        "Xte": Xte,
        "tte": tte,
        "hte": extract_hours(tte),
        "Wte": Wte,
        "prev_te": prev_te,
        "next_te": next_te,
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


def make_sample_weights(hours: np.ndarray, lo: float = 0.75, hi: float = 1.35) -> np.ndarray:
    """Combina recencia temporal + prioridad a horas evaluadas por Kaggle (%3 == 0 y 00 UTC)."""
    n = len(hours)
    w = np.linspace(lo, hi, n, dtype=np.float32) if n > 1 else np.ones(n, dtype=np.float32)
    w = np.where((hours % 3) == 0, w * 1.15, w)
    w = np.where(hours == 0, w * 1.35, w)
    return (w / float(w.mean())).astype(np.float32)


def evaluate_skill(pred: np.ndarray, true: np.ndarray, denom: np.ndarray) -> dict:
    rmse = np.sqrt(np.mean((pred.astype(np.float64) - true.astype(np.float64)) ** 2, axis=(0, 1, 2)))
    ratios = rmse / denom
    return {
        "score": float(1.0 - ratios.mean()),
        "rmse": {v: float(r) for v, r in zip(VARS, rmse)},
        "skill_per_var": {v: float(1.0 - r) for v, r in zip(VARS, ratios)},
    }


def evaluate_wind_skill(pred_uv: np.ndarray, true_uv: np.ndarray, denom_uv: np.ndarray) -> float:
    rmse = np.sqrt(np.mean((pred_uv.astype(np.float64) - true_uv.astype(np.float64)) ** 2, axis=(0, 1, 2)))
    return float(1.0 - (rmse / denom_uv).mean())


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


@torch.inference_mode()
def predict_multistep_tta(
    model: torch.nn.Module,
    W_all: np.ndarray,
    hours_all: np.ndarray,
    times_all: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Temporal TTA para ResUNetMultiStep: promedia (t-1 -> +1), (t -> 0) y (t+1 -> -1).

    Respeta estrictamente el reinicio WRF de las 00 UTC (nunca mezcla 23 UTC con 00 UTC).
    """
    model.eval()
    prev_all, next_all = build_neighbor_indices(times_all)
    # Conjunto único de índices necesarios para evaluar indices + vecinos inmediatos
    need = np.unique(np.concatenate([indices, prev_all[indices], next_all[indices]]))
    pos_map = {int(idx): i for i, idx in enumerate(need)}

    ms_preds = []
    use_amp = device.type == "cuda"
    for s in range(0, len(need), batch_size):
        sub = need[s : s + batch_size]
        xb = torch.from_numpy(W_all[sub]).to(device, non_blocking=True)
        hb = torch.from_numpy(hours_all[sub]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            pb = model.forward_multistep(xb, hb)  # (B, 3, 70, 35, 4)
        ms_preds.append(pb.float().cpu().numpy())
    ms_all = np.concatenate(ms_preds, axis=0)  # (len(need), 3, 70, 35, 4)

    out = np.empty((len(indices), 70, 35, 4), dtype=np.float32)
    for out_i, idx in enumerate(indices):
        i_cur = pos_map[int(idx)]
        acc = 0.50 * ms_all[i_cur, 1].astype(np.float64)
        w_tot = 0.50

        p_idx = int(prev_all[idx])
        if p_idx != int(idx) and int(hours_all[idx]) != 0:
            acc += 0.25 * ms_all[pos_map[p_idx], 2].astype(np.float64)
            w_tot += 0.25

        n_idx = int(next_all[idx])
        if n_idx != int(idx) and int(hours_all[n_idx]) != 0:
            acc += 0.25 * ms_all[pos_map[n_idx], 0].astype(np.float64)
            w_tot += 0.25

        out[out_i] = (acc / w_tot).astype(np.float32)
    return clip_physical(out)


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
    is_wind = family == "wind_spec"
    is_ms = family == "resunet"
    criterion = (
        WindSkillLoss(buffers["clim_rmse_trn"], wind_speed_weight=0.10).to(device)
        if is_wind
        else SkillScoreLoss(buffers["clim_rmse_trn"], wind_speed_weight=0.06).to(device)
    )

    sample_w = make_sample_weights(data["htr"][trn_idx], lo=0.75, hi=1.35)
    trn_max = int(trn_idx.max())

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
            wb = torch.from_numpy(sample_w[p_b]).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if is_wind:
                    yb = torch.from_numpy(data["Ytr"][b, ..., 2:4]).to(device, non_blocking=True)
                    loss = criterion(model(xb, hb), yb, sample_weights=wb)
                elif is_ms:
                    pb_ms = model.forward_multistep(xb, hb)  # (B, 3, 70, 35, 4)
                    yb0 = torch.from_numpy(data["Ytr"][b]).to(device, non_blocking=True)
                    # Vecinos estrictamente dentro del rango de train (cero fuga hacia val)
                    b_prev = np.clip(data["prev_tr"][b], 0, trn_max)
                    b_next = np.clip(data["next_tr"][b], 0, trn_max)
                    yb_m1 = torch.from_numpy(data["Ytr"][b_prev]).to(device, non_blocking=True)
                    yb_p1 = torch.from_numpy(data["Ytr"][b_next]).to(device, non_blocking=True)
                    loss = (
                        0.55 * criterion(pb_ms[:, 1], yb0, sample_weights=wb)
                        + 0.225 * criterion(pb_ms[:, 0], yb_m1, sample_weights=wb)
                        + 0.225 * criterion(pb_ms[:, 2], yb_p1, sample_weights=wb)
                    )
                else:
                    yb = torch.from_numpy(data["Ytr"][b]).to(device, non_blocking=True)
                    loss = criterion(model(xb, hb), yb, sample_weights=wb)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

        if val_idx is not None and len(val_idx) > 0:
            eval_net = ema.ema if ep >= max(3, epochs // 5) else model
            if is_wind:
                p_val = predict_model(eval_net, data["Wtr"][val_idx], data["htr"][val_idx], device)
                sc = evaluate_wind_skill(p_val, data["Ytr"][val_idx, ..., 2:4], denom_val[2:4])
            elif is_ms:
                p_val = predict_multistep_tta(eval_net, data["Wtr"], data["htr"], data["ttr"], val_idx, device)
                sc = evaluate_skill(p_val, data["Ytr"][val_idx], denom_val)["score"]
            else:
                p_val = clip_physical(predict_model(eval_net, data["Wtr"][val_idx], data["htr"][val_idx], device))
                sc = evaluate_skill(p_val, data["Ytr"][val_idx], denom_val)["score"]

            if sc > best_score + 1e-4:
                best_score = sc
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

    del ema, optimizer, scaler, criterion, buffers, best_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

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


def finetune_00utc_specialist(
    base_resunet: torch.nn.Module,
    data: dict,
    trn_idx: np.ndarray,
    device: torch.device,
    epochs: int = 12,
    lr: float = 2.5e-4,
) -> torch.nn.Module:
    """Fine-tuning dedicado exclusivamente sobre las horas 00 UTC (WRF restart)."""
    idx00 = trn_idx[data["htr"][trn_idx] == 0]
    spec = copy.deepcopy(base_resunet).to(device)
    if len(idx00) < 8:
        return spec

    buffers = compute_buffers(data, trn_idx, device)
    criterion = SkillScoreLoss(buffers["clim_rmse_trn"], wind_speed_weight=0.06).to(device)
    optimizer = torch.optim.AdamW(spec.parameters(), lr=lr, weight_decay=5e-4)
    rec_w = np.linspace(0.8, 1.3, len(idx00), dtype=np.float32)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.RandomState(0)

    pos_order = np.arange(len(idx00))
    for _ in range(epochs):
        spec.train()
        rng.shuffle(pos_order)
        for s in range(0, len(pos_order), 16):
            p_b = pos_order[s : s + 16]
            b = idx00[p_b]
            xb = torch.from_numpy(data["Wtr"][b]).to(device, non_blocking=True)
            hb = torch.from_numpy(data["htr"][b]).to(device, non_blocking=True)
            yb = torch.from_numpy(data["Ytr"][b]).to(device, non_blocking=True)
            wb = torch.from_numpy(rec_w[p_b]).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(spec(xb, hb), yb, sample_weights=wb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(spec.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
    spec.eval()
    del optimizer, scaler, criterion, buffers
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return spec


def fit_simplex_weights_for_var(preds_var: list[np.ndarray], y_var: np.ndarray, l2_reg: float = 1e-3) -> list[float]:
    """Pesos óptimos no negativos que suman 1 para una variable (centrado y escalado)."""
    m = len(preds_var)
    y_raw = y_var.reshape(-1).astype(np.float64)
    y_mu = float(y_raw.mean())
    y_sd = float(max(y_raw.std(), 1e-4))
    y = (y_raw - y_mu) / y_sd
    P = np.stack([(p.reshape(-1).astype(np.float64) - y_mu) / y_sd for p in preds_var], axis=1)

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
    return [float(x) for x in w]


def fit_all_weights(fam_preds: dict[str, np.ndarray], target: np.ndarray, families: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """Ajusta pesos por variable. wind_spec solo participa en U y V."""
    weights: dict[str, dict[str, float]] = {}
    for v_idx, v_name in enumerate(VARS):
        active = [f for f in families if (f != "wind_spec" or v_name in ("U", "V"))]
        p_list = []
        for f in active:
            arr = fam_preds[f]
            if f == "wind_spec":
                p_list.append(arr[..., 0 if v_name == "U" else 1])
            else:
                p_list.append(arr[..., v_idx])
        ws = fit_simplex_weights_for_var(p_list, target[..., v_idx])
        weights[v_name] = {f: w for f, w in zip(active, ws)}
    return weights


def blend_by_dict(fam_preds: dict[str, np.ndarray], weights: dict[str, dict[str, float]]) -> np.ndarray:
    sample_arr = next(v for k, v in fam_preds.items() if k != "wind_spec")
    out = np.zeros_like(sample_arr, dtype=np.float32)
    for v_idx, v_name in enumerate(VARS):
        acc = np.zeros(sample_arr.shape[:3], dtype=np.float64)
        for f, w in weights[v_name].items():
            if w <= 0.0:
                continue
            arr = fam_preds[f]
            ch = arr[..., 0 if v_name == "U" else 1] if f == "wind_spec" else arr[..., v_idx]
            acc += w * ch.astype(np.float64)
        out[..., v_idx] = acc.astype(np.float32)
    return clip_physical(out)


def apply_00utc_blend(
    base_pred: np.ndarray,
    spec_preds_00: list[np.ndarray],
    hours: np.ndarray,
    weights_00: dict[str, list[float]],
) -> np.ndarray:
    out = base_pred.copy()
    m00 = hours == 0
    if not m00.any():
        return out
    all_cands = [base_pred] + spec_preds_00
    for v_idx, v_name in enumerate(VARS):
        ws = weights_00[v_name]
        acc = np.zeros_like(base_pred[m00, ..., v_idx], dtype=np.float64)
        for p, w in zip(all_cands, ws):
            acc += w * p[m00, ..., v_idx].astype(np.float64)
        out[m00, ..., v_idx] = acc.astype(np.float32)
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
    all_eval_preds: dict[str, list[np.ndarray]] = {f: [] for f in families}
    all_cal_truth, all_eval_truth, all_cal_h, all_eval_h = [], [], [], []
    all_cal_00: list[list[np.ndarray]] = [[], [], [], []]   # resunet_00, fno_00, eof_00, ridge_00
    all_eval_00: list[list[np.ndarray]] = [[], [], [], []]
    best_epochs_per_fam: dict[str, list[int]] = {f: [] for f in families if f not in ("ridge", "eof_mlp")}
    cut_reports = []

    for cut_idx, (cal_start, eval_start, eval_end) in enumerate(CUTS):
        trn_idx = np.flatnonzero(times < cal_start)
        cal_idx = np.flatnonzero((times >= cal_start) & (times < eval_start))
        eval_idx = np.flatnonzero((times >= eval_start) & (times < eval_end) & sampled)
        if len(trn_idx) == 0 or len(cal_idx) == 0 or len(eval_idx) == 0:
            continue

        print(f"\n=== Corte {cut_idx + 1}: train<{cal_start} ({len(trn_idx)}h) | cal={len(cal_idx)}h | eval={len(eval_idx)}h ===", flush=True)
        fam_cal, fam_eval, fam_metrics = {}, {}, {}
        trained_resunet = None
        trained_fno = None

        for fam in families:
            if fam == "ridge":
                t0 = time.perf_counter()
                clim_trn = compute_climatology(data["Ytr"][trn_idx], times[trn_idx])
                ridge = SynopticPixelRidge(n_pca=32, alpha_frac=0.08).fit(
                    data["Wtr"][trn_idx], data["Ytr"][trn_idx], hours[trn_idx], data["grid"], clim_trn
                )
                p_cal = clip_physical(ridge.predict(data["Wtr"][cal_idx], hours[cal_idx], data["grid"]))
                p_eval = clip_physical(ridge.predict(data["Wtr"][eval_idx], hours[eval_idx], data["grid"]))
                dt = time.perf_counter() - t0
                fam_cal[fam], fam_eval[fam] = p_cal, p_eval
                fam_metrics[fam] = evaluate_skill(p_eval, data["Ytr"][eval_idx], PROXY_DENOM)
                print(f"  -> ridge eval proxy: {fam_metrics[fam]['score']:.4f} ({dt:.1f}s) | {fam_metrics[fam]['skill_per_var']}", flush=True)
                continue

            if fam == "eof_mlp":
                t0 = time.perf_counter()
                clim_trn = compute_climatology(data["Ytr"][trn_idx], times[trn_idx])
                sw = make_sample_weights(hours[trn_idx], lo=0.75, hi=1.35)
                eof = SectorEOFMLP(n_in_pca=48, n_eof=28, hid=256, epochs=45, seed=0).fit(
                    data["Wtr"][trn_idx], data["Ytr"][trn_idx], hours[trn_idx], data["topo"][0], clim_trn, device, sw
                )
                p_cal = clip_physical(eof.predict(data["Wtr"][cal_idx], hours[cal_idx], device))
                p_eval = clip_physical(eof.predict(data["Wtr"][eval_idx], hours[eval_idx], device))
                del eof
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                dt = time.perf_counter() - t0
                fam_cal[fam], fam_eval[fam] = p_cal, p_eval
                fam_metrics[fam] = evaluate_skill(p_eval, data["Ytr"][eval_idx], PROXY_DENOM)
                print(f"  -> eof_mlp eval proxy: {fam_metrics[fam]['score']:.4f} ({dt:.1f}s) | {fam_metrics[fam]['skill_per_var']}", flush=True)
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
                    patience=patience,
                    device=device,
                    fast_cpu=fast_cpu,
                )
                best_epochs_per_fam[fam].append(info["best_epoch"])
                if fam == "resunet":
                    p_cal_seeds.append(predict_multistep_tta(model, data["Wtr"], hours, times, cal_idx, device))
                    p_eval_seeds.append(predict_multistep_tta(model, data["Wtr"], hours, times, eval_idx, device))
                    trained_resunet = model.cpu()
                elif fam == "fno":
                    p_cal_seeds.append(clip_physical(predict_model(model, data["Wtr"][cal_idx], hours[cal_idx], device)))
                    p_eval_seeds.append(clip_physical(predict_model(model, data["Wtr"][eval_idx], hours[eval_idx], device)))
                    trained_fno = model.cpu()
                elif fam == "wind_spec":
                    p_cal_seeds.append(predict_model(model, data["Wtr"][cal_idx], hours[cal_idx], device))
                    p_eval_seeds.append(predict_model(model, data["Wtr"][eval_idx], hours[eval_idx], device))
                    del model
                else:
                    p_cal_seeds.append(clip_physical(predict_model(model, data["Wtr"][cal_idx], hours[cal_idx], device)))
                    p_eval_seeds.append(clip_physical(predict_model(model, data["Wtr"][eval_idx], hours[eval_idx], device)))
                    del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"  [{fam} s{seed}] val={info['best_val_score']:.4f} ep={info['best_epoch']} ({info['seconds']}s)", flush=True)

            p_cal = np.mean(p_cal_seeds, axis=0).astype(np.float32)
            p_eval = np.mean(p_eval_seeds, axis=0).astype(np.float32)
            if fam != "wind_spec":
                p_cal, p_eval = clip_physical(p_cal), clip_physical(p_eval)
                fam_metrics[fam] = evaluate_skill(p_eval, data["Ytr"][eval_idx], PROXY_DENOM)
                print(f"  -> {fam} eval proxy: {fam_metrics[fam]['score']:.4f} | {fam_metrics[fam]['skill_per_var']}", flush=True)
            else:
                uv_sc = evaluate_wind_skill(p_eval, data["Ytr"][eval_idx, ..., 2:4], PROXY_DENOM[2:4])
                u_sc = 1.0 - float(np.sqrt(np.mean((p_eval[..., 0] - data["Ytr"][eval_idx, ..., 2]) ** 2)) / PROXY_DENOM[2])
                v_sc = 1.0 - float(np.sqrt(np.mean((p_eval[..., 1] - data["Ytr"][eval_idx, ..., 3]) ** 2)) / PROXY_DENOM[3])
                fam_metrics[fam] = {"score_uv": uv_sc, "U": u_sc, "V": v_sc}
                print(f"  -> wind_spec UV proxy: {uv_sc:.4f} | U={u_sc:.4f} V={v_sc:.4f}", flush=True)
            fam_cal[fam], fam_eval[fam] = p_cal, p_eval

        # Multi-especialista dedicado a 00 UTC (4 modelos: resunet_00, fno_00, eof_00, ridge_00)
        t00 = time.perf_counter()
        spec00_res = finetune_00utc_specialist(trained_resunet, data, trn_idx, device, epochs=12, lr=2.5e-4)
        del trained_resunet
        p_cal_00_res = clip_physical(predict_model(spec00_res, data["Wtr"][cal_idx], hours[cal_idx], device))
        p_eval_00_res = clip_physical(predict_model(spec00_res, data["Wtr"][eval_idx], hours[eval_idx], device))
        del spec00_res

        spec00_fno = finetune_00utc_specialist(trained_fno, data, trn_idx, device, epochs=10, lr=2.5e-4)
        del trained_fno
        p_cal_00_fno = clip_physical(predict_model(spec00_fno, data["Wtr"][cal_idx], hours[cal_idx], device))
        p_eval_00_fno = clip_physical(predict_model(spec00_fno, data["Wtr"][eval_idx], hours[eval_idx], device))
        del spec00_fno
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        idx00_trn = trn_idx[hours[trn_idx] == 0]
        clim_trn = compute_climatology(data["Ytr"][trn_idx], times[trn_idx])
        if len(idx00_trn) >= 12:
            eof00 = SectorEOFMLP(n_in_pca=24, n_eof=16, hid=128, epochs=40, seed=0).fit(
                data["Wtr"][idx00_trn], data["Ytr"][idx00_trn], hours[idx00_trn], data["topo"][0], clim_trn, device
            )
            p_cal_00_eof = clip_physical(eof00.predict(data["Wtr"][cal_idx], hours[cal_idx], device))
            p_eval_00_eof = clip_physical(eof00.predict(data["Wtr"][eval_idx], hours[eval_idx], device))
            del eof00

            ridge00 = SynopticPixelRidge(n_pca=18, alpha_frac=0.18).fit(
                data["Wtr"][idx00_trn], data["Ytr"][idx00_trn], hours[idx00_trn], data["grid"], clim_trn
            )
            p_cal_00_rid = clip_physical(ridge00.predict(data["Wtr"][cal_idx], hours[cal_idx], data["grid"]))
            p_eval_00_rid = clip_physical(ridge00.predict(data["Wtr"][eval_idx], hours[eval_idx], data["grid"]))
        else:
            p_cal_00_eof, p_eval_00_eof = fam_cal.get("eof_mlp", fam_cal["ridge"]), fam_eval.get("eof_mlp", fam_eval["ridge"])
            p_cal_00_rid, p_eval_00_rid = fam_cal["ridge"], fam_eval["ridge"]
        dt00 = time.perf_counter() - t00

        w_cut = fit_all_weights(fam_cal, data["Ytr"][cal_idx], families)
        blend_cal = blend_by_dict(fam_cal, w_cut)
        blend_eval = blend_by_dict(fam_eval, w_cut)

        cal_specs = [p_cal_00_res, p_cal_00_fno, p_cal_00_eof, p_cal_00_rid]
        eval_specs = [p_eval_00_res, p_eval_00_fno, p_eval_00_eof, p_eval_00_rid]

        m00_cal = hours[cal_idx] == 0
        if m00_cal.sum() >= 2:
            w00_cut = {
                v: fit_simplex_weights_for_var(
                    [blend_cal[m00_cal, ..., i]] + [sp[m00_cal, ..., i] for sp in cal_specs],
                    data["Ytr"][cal_idx][m00_cal, ..., i],
                    l2_reg=5e-2,
                )
                for i, v in enumerate(VARS)
            }
        else:
            w00_cut = {v: [0.2, 0.25, 0.2, 0.15, 0.2] for v in VARS}

        blend_eval_00 = apply_00utc_blend(blend_eval, eval_specs, hours[eval_idx], w00_cut)
        m_base = evaluate_skill(blend_eval, data["Ytr"][eval_idx], PROXY_DENOM)
        m_full = evaluate_skill(blend_eval_00, data["Ytr"][eval_idx], PROXY_DENOM)

        m00_ev = hours[eval_idx] == 0
        sc00_before = evaluate_skill(blend_eval[m00_ev], data["Ytr"][eval_idx][m00_ev], PROXY_DENOM)["score"] if m00_ev.any() else None
        sc00_after = evaluate_skill(blend_eval_00[m00_ev], data["Ytr"][eval_idx][m00_ev], PROXY_DENOM)["score"] if m00_ev.any() else None
        print(
            f"  => Mezcla base: {m_base['score']:.4f} | +4xEsp.00UTC ({dt00:.1f}s): {m_full['score']:.4f} "
            f"(00UTC: {sc00_before:.4f} -> {sc00_after:.4f}) | {m_full['skill_per_var']}",
            flush=True,
        )

        for f in families:
            all_cal_preds[f].append(fam_cal[f])
            all_eval_preds[f].append(fam_eval[f])
        all_cal_truth.append(data["Ytr"][cal_idx])
        all_eval_truth.append(data["Ytr"][eval_idx])
        all_cal_h.append(hours[cal_idx])
        all_eval_h.append(hours[eval_idx])
        for k_s in range(4):
            all_cal_00[k_s].append(cal_specs[k_s])
            all_eval_00[k_s].append(eval_specs[k_s])

        cut_reports.append({
            "corte": [cal_start, eval_start, eval_end],
            "familias": fam_metrics,
            "mezcla_base": m_base,
            "mezcla_con_00utc": m_full,
            "score_00utc_antes": sc00_before,
            "score_00utc_despues": sc00_after,
            "pesos_corte": w_cut,
            "pesos_00utc": w00_cut,
        })

    # Pesos globales y diagnóstico LOFO
    cat_cal_truth = np.concatenate(all_cal_truth, axis=0)
    cat_eval_truth = np.concatenate(all_eval_truth, axis=0)
    cat_cal_h = np.concatenate(all_cal_h, axis=0)
    cat_eval_h = np.concatenate(all_eval_h, axis=0)
    cat_cal = {f: np.concatenate(all_cal_preds[f], axis=0) for f in families}
    cat_eval = {f: np.concatenate(all_eval_preds[f], axis=0) for f in families}

    global_weights = fit_all_weights(cat_cal, cat_cal_truth, families)
    full_cal_blend = blend_by_dict(cat_cal, global_weights)
    full_eval_blend = blend_by_dict(cat_eval, global_weights)

    m00_c = cat_cal_h == 0
    cat_cal_00_list = [np.concatenate(all_cal_00[k_s], axis=0) for k_s in range(4)]
    cat_eval_00_list = [np.concatenate(all_eval_00[k_s], axis=0) for k_s in range(4)]
    global_weights_00 = (
        {
            v: fit_simplex_weights_for_var(
                [full_cal_blend[m00_c, ..., i]] + [sp[m00_c, ..., i] for sp in cat_cal_00_list],
                cat_cal_truth[m00_c, ..., i],
                l2_reg=5e-2,
            )
            for i, v in enumerate(VARS)
        }
        if m00_c.sum() >= 2
        else {v: [0.2, 0.25, 0.2, 0.15, 0.2] for v in VARS}
    )

    full_eval_00 = apply_00utc_blend(full_eval_blend, cat_eval_00_list, cat_eval_h, global_weights_00)
    base_total = evaluate_skill(full_eval_blend, cat_eval_truth, PROXY_DENOM)["score"]
    full_total = evaluate_skill(full_eval_00, cat_eval_truth, PROXY_DENOM)["score"]

    lofo = {}
    for drop_f in families:
        sub_fams = tuple(f for f in families if f != drop_f)
        if not [f for f in sub_fams if f != "wind_spec"]:
            continue
        w_sub = fit_all_weights(cat_cal, cat_cal_truth, sub_fams)
        p_sub = blend_by_dict(cat_eval, w_sub)
        sc_sub = evaluate_skill(p_sub, cat_eval_truth, PROXY_DENOM)["score"]
        lofo[drop_f] = {"score_sin_familia": sc_sub, "aporte_neto": float(base_total - sc_sub)}
    lofo["utc00_spec"] = {"score_sin_familia": base_total, "aporte_neto": float(full_total - base_total)}

    optimal_epochs = {
        f: max(6, int(round(float(np.median(eps)) * 1.15))) if eps else epochs
        for f, eps in best_epochs_per_fam.items()
    }
    summary = {
        "version": "v4.4",
        "families": list(families),
        "seeds": list(seeds),
        "optimal_epochs_per_family": optimal_epochs,
        "mean_proxy_base": float(np.mean([c["mezcla_base"]["score"] for c in cut_reports])),
        "mean_proxy_con_00utc": float(np.mean([c["mezcla_con_00utc"]["score"] for c in cut_reports])),
        "lofo_aportes": lofo,
        "global_weights": global_weights,
        "global_weights_00utc": global_weights_00,
        "cuts": cut_reports,
    }
    (output_dir / "backtest_v4_4.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def train_full_and_submit(
    data: dict,
    families: tuple[str, ...],
    seeds: tuple[int, ...],
    epochs_per_family: dict[str, int] | int,
    batch_size: int,
    lr: float,
    weights: dict[str, dict[str, float]],
    weights_00: dict[str, list[float]],
    output_dir: Path,
    submission_path: Path,
    device: torch.device,
    fast_cpu: bool = False,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_idx = np.arange(len(data["Xtr"]))
    te_idx = np.arange(len(data["Xte"]))

    buffers = compute_buffers(data, all_idx, torch.device("cpu"))
    np.savez_compressed(
        output_dir / "preprocesamiento_v4_3.npz",
        grid=buffers["grid"].numpy(),
        topo=buffers["topo"].numpy(),
        dz_dx_u=buffers["dz_dx_u"].numpy(),
        dz_dy_u=buffers["dz_dy_u"].numpy(),
        mu_x=buffers["mu_x"].numpy(),
        sd_x=buffers["sd_x"].numpy(),
        clim=buffers["clim"].numpy(),
        anom_sd=buffers["anom_sd"].numpy(),
    )

    fam_test_preds = {}
    manifest_models = []
    resunet_00_preds = []
    fno_00_preds = []

    for fam in families:
        if fam == "ridge":
            t0 = time.perf_counter()
            clim_all = compute_climatology(data["Ytr"], data["ttr"])
            ridge = SynopticPixelRidge(n_pca=32, alpha_frac=0.08).fit(
                data["Wtr"], data["Ytr"], data["htr"], data["grid"], clim_all
            )
            ridge_path = output_dir / "ridge_full.npz"
            ridge.save(ridge_path)
            fam_test_preds[fam] = clip_physical(ridge.predict(data["Wte"], data["hte"], data["grid"]))
            dt = round(time.perf_counter() - t0, 2)
            manifest_models.append({"family": "ridge", "checkpoint": ridge_path.name, "size_mb": round(ridge_path.stat().st_size / 1e6, 2), "seconds": dt})
            print(f"  [FULL ridge] guardado ({dt}s)", flush=True)
            continue

        if fam == "eof_mlp":
            t0 = time.perf_counter()
            clim_all = compute_climatology(data["Ytr"], data["ttr"])
            sw = make_sample_weights(data["htr"], lo=0.75, hi=1.35)
            eof_preds = []
            for seed in seeds:
                eof = SectorEOFMLP(n_in_pca=48, n_eof=28, hid=256, epochs=45, seed=seed).fit(
                    data["Wtr"], data["Ytr"], data["htr"], data["topo"][0], clim_all, device, sw
                )
                eof_path = output_dir / f"eof_mlp_seed{seed}.pt"
                eof.save(eof_path)
                eof_preds.append(clip_physical(eof.predict(data["Wte"], data["hte"], device)))
                del eof
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            fam_test_preds[fam] = clip_physical(np.mean(eof_preds, axis=0))
            dt = round(time.perf_counter() - t0, 2)
            manifest_models.append({"family": "eof_mlp", "seeds": list(seeds), "seconds": dt})
            print(f"  [FULL eof_mlp] {len(seeds)} semillas guardadas ({dt}s)", flush=True)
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
                patience=0,
                device=device,
                fast_cpu=fast_cpu,
            )
            ckpt_path = output_dir / f"{fam}_seed{seed}.pt"
            torch.save(model.state_dict(), ckpt_path)
            info["checkpoint"] = ckpt_path.name
            info["size_mb"] = round(ckpt_path.stat().st_size / 1e6, 2)
            manifest_models.append(info)
            print(f"  [FULL {fam} s{seed}] ep={ep_fam} ({info['size_mb']} MB, {info['seconds']}s)", flush=True)

            if fam == "resunet":
                seed_preds.append(predict_multistep_tta(model, data["Wte"], data["hte"], data["tte"], te_idx, device))
                spec00 = finetune_00utc_specialist(model, data, all_idx, device, epochs=12, lr=2.5e-4)
                torch.save(spec00.state_dict(), output_dir / f"resunet_00utc_seed{seed}.pt")
                resunet_00_preds.append(clip_physical(predict_model(spec00, data["Wte"], data["hte"], device)))
                del spec00
            elif fam == "fno":
                seed_preds.append(clip_physical(predict_model(model, data["Wte"], data["hte"], device)))
                spec00 = finetune_00utc_specialist(model, data, all_idx, device, epochs=10, lr=2.5e-4)
                torch.save(spec00.state_dict(), output_dir / f"fno_00utc_seed{seed}.pt")
                fno_00_preds.append(clip_physical(predict_model(spec00, data["Wte"], data["hte"], device)))
                del spec00
            elif fam == "wind_spec":
                seed_preds.append(predict_model(model, data["Wte"], data["hte"], device))
            else:
                seed_preds.append(clip_physical(predict_model(model, data["Wte"], data["hte"], device)))
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        arr = np.mean(seed_preds, axis=0).astype(np.float32)
        fam_test_preds[fam] = arr if fam == "wind_spec" else clip_physical(arr)

    # EOF-MLP + Ridge dedicados a 00 UTC sobre 100% de train
    idx00_all = all_idx[data["htr"] == 0]
    clim_all = compute_climatology(data["Ytr"], data["ttr"])
    if len(idx00_all) >= 12:
        eof00 = SectorEOFMLP(n_in_pca=24, n_eof=16, hid=128, epochs=40, seed=0).fit(
            data["Wtr"][idx00_all], data["Ytr"][idx00_all], data["htr"][idx00_all], data["topo"][0], clim_all, device
        )
        eof00.save(output_dir / "eof_mlp_00utc_full.pt")
        p_te_00_eof = clip_physical(eof00.predict(data["Wte"], data["hte"], device))
        del eof00

        ridge00 = SynopticPixelRidge(n_pca=18, alpha_frac=0.18).fit(
            data["Wtr"][idx00_all], data["Ytr"][idx00_all], data["htr"][idx00_all], data["grid"], clim_all
        )
        ridge00.save(output_dir / "ridge_00utc_full.npz")
        p_te_00_rid = clip_physical(ridge00.predict(data["Wte"], data["hte"], data["grid"]))
    else:
        p_te_00_eof = fam_test_preds.get("eof_mlp", fam_test_preds["ridge"])
        p_te_00_rid = fam_test_preds["ridge"]

    p_te_00_res = clip_physical(np.mean(resunet_00_preds, axis=0))
    p_te_00_fno = clip_physical(np.mean(fno_00_preds, axis=0))
    P_base = blend_by_dict(fam_test_preds, weights)
    P_final = apply_00utc_blend(P_base, [p_te_00_res, p_te_00_fno, p_te_00_eof, p_te_00_rid], data["hte"], weights_00)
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
        "version": "v4.4-6fam-eof-kernel-4x00utc",
        "families": list(families),
        "seeds": list(seeds),
        "epochs_per_family": epochs_per_family,
        "weights": weights,
        "weights_00utc": weights_00,
        "models": manifest_models,
        "submission": str(submission_path),
        "rows": int(len(sub)),
        "sha256": sha256,
    }
    (output_dir / "manifest_v4_4.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSubmission generada: {submission_path} ({len(sub)} filas, SHA-256={sha256[:16]}...)", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="ApuCast v4.3 Pipeline")
    parser.add_argument("--mode", choices=("validate", "train_full", "all"), default="all")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("models/v4_4"))
    parser.add_argument("--submission", type=Path, default=Path("v4_4_6fam_eof_kernel_4x00utc.csv"))
    parser.add_argument("--families", nargs="+", default=list(FAMILIES), choices=FAMILIES)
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

    weights = {v: {f: 1.0 / len(families) for f in families if f != "wind_spec" or v in ("U", "V")} for v in VARS}
    weights_00 = {v: [0.2, 0.25, 0.2, 0.15, 0.2] for v in VARS}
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
        weights = bt["global_weights"]
        weights_00 = bt["global_weights_00utc"]
        epochs_per_family = bt["optimal_epochs_per_family"]
        print("\n=== Resumen Backtest v4.3 ===")
        print("Media mezcla base     :", bt["mean_proxy_base"])
        print("Media mezcla +00UTC   :", bt["mean_proxy_con_00utc"])
        print("Épocas óptimas        :", epochs_per_family)
        print("Tabla LOFO (aporte)   :", json.dumps(bt["lofo_aportes"], indent=2))
        print("Pesos globales        :", json.dumps(weights, indent=2))
        print("Pesos 00 UTC          :", json.dumps(weights_00, indent=2))

    if args.mode in ("train_full", "all"):
        train_full_and_submit(
            data=data,
            families=families,
            seeds=final_seeds,
            epochs_per_family=epochs_per_family,
            batch_size=args.batch_size,
            lr=args.lr,
            weights=weights,
            weights_00=weights_00,
            output_dir=args.output,
            submission_path=args.submission,
            device=device,
            fast_cpu=fast_cpu,
        )


if __name__ == "__main__":
    main()
