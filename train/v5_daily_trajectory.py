"""v5 · Daily-Trajectory 24h Spatio-Temporal Seq2Seq Downscaling.

Cambio estructural respecto a v4:
  - En lugar de predecir horas aisladas, agrupa cada día UTC completo (24 horas: 00..23 UTC)
    tal como corre el modelo físico WRF en AIRE-ANDINO (test.npz = 33.0 días exactos).
  - Entrega explícitamente la condición inicial X(00 UTC) y el drift acumulado X(t) - X(00 UTC)
    a cada hora del día, con BiGRU temporal en la caja sinóptica 17x13 y atención espacio-temporal
    (Spatial + Temporal Self-Attention sobre las 24h) en el bottleneck 18x9.
  - Anclaje residual PURO sobre GFS_interp (elimina el sesgo estacional Feb-Jun -> Jul-Ago)
    + cabeza dedicada a 00 UTC integrada en el mismo modelo.
  - Imprime diagnóstico hora por hora (00, 03, 06, 09, 12, 15, 18, 21 UTC) para auditar dónde
    está el error real.
"""

from __future__ import annotations

import argparse
import copy
import gc
import glob
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from apucast_v4_features import (
    VARS,
    build_sampling_grid,
    build_topographic_features,
    compute_dewpoint_proxy,
    compute_synoptic_fluid_maps,
    extract_hours,
    interpolate_gfs_to_wrf,
)
from apucast_v4_models import (
    BottleneckSelfAttention2D,
    EDSRBlock,
    ModelEMA,
    SpatialFiLM,
)

CUTS = (
    ("2024050900", "2024051600", "2024060100"),
    ("2024052500", "2024060100", "2024061600"),
    ("2024060900", "2024061600", "2024070100"),
)
PROXY_DENOM = np.array([25.36, 2.0652, 2.6776, 2.0876], dtype=np.float64)


def find_data_file(name: str, data_dir: Path | None = None) -> Path:
    if data_dir is not None:
        c = data_dir / name
        if c.exists():
            return c
    for pat in (f"/kaggle/input/**/{name}", f"../data/**/{name}", f"data/**/{name}", f"**/{name}"):
        hits = glob.glob(pat, recursive=True)
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(f"No se encontró {name}.")


def pack_into_days(
    X: np.ndarray,
    times: np.ndarray,
    Y: np.ndarray | None = None,
) -> dict:
    """Agrupa la serie horaria en días UTC completos: (D, 24, 17, 13, 4).

    Para días con algún hueco horario en train, rellena X con la hora válida más cercana
    del mismo día y marca mask[d, h] = False para no calcular pérdida en horas faltantes.
    """
    dates = np.array([str(t)[:8] for t in times])
    hours = extract_hours(times)
    unique_dates = np.unique(dates)
    D = len(unique_dates)
    date_to_d = {d: i for i, d in enumerate(unique_dates)}

    X_day = np.zeros((D, 24, 17, 13, 4), dtype=np.float32)
    Y_day = np.zeros((D, 24, 70, 35, 4), dtype=np.float32) if Y is not None else None
    valid = np.zeros((D, 24), dtype=bool)
    times_day = np.full((D, 24), "", dtype="<U10")
    orig_idx = np.full((D, 24), -1, dtype=np.int64)

    for i, (dt, h) in enumerate(zip(dates, hours)):
        d = date_to_d[dt]
        X_day[d, h] = X[i]
        if Y_day is not None:
            Y_day[d, h] = Y[i]
        valid[d, h] = True
        times_day[d, h] = str(times[i])
        orig_idx[d, h] = i

    # Rellenar posibles huecos en X_day usando la hora válida más cercana dentro del mismo día
    for d in range(D):
        v_hours = np.flatnonzero(valid[d])
        if len(v_hours) == 24 or len(v_hours) == 0:
            continue
        for h in range(24):
            if not valid[d, h]:
                nearest = v_hours[np.argmin(np.abs(v_hours - h))]
                X_day[d, h] = X_day[d, nearest]

    return {
        "dates": unique_dates,
        "X_day": X_day,
        "Y_day": Y_day,
        "valid": valid,
        "times_day": times_day,
        "orig_idx": orig_idx,
    }


def load_daily_dataset(data_dir: Path | None = None) -> dict:
    tr = np.load(find_data_file("train.npz", data_dir))
    te = np.load(find_data_file("test.npz", data_dir))
    st = np.load(find_data_file("static.npz", data_dir))
    sample_path = find_data_file("sample_submission.csv", data_dir)

    Xtr, Ytr, ttr = tr["X"].astype(np.float32), tr["Y"].astype(np.float32), tr["times"].astype(str)
    Xte, tte = te["X"].astype(np.float32), te["times"].astype(str)

    tr_days = pack_into_days(Xtr, ttr, Ytr)
    te_days = pack_into_days(Xte, tte, None)
    grid = build_sampling_grid(st)
    topo, dz_dx_u, dz_dy_u = build_topographic_features(st)

    return {
        "tr": tr_days,
        "te": te_days,
        "Xtr": Xtr,
        "Ytr": Ytr,
        "ttr": ttr,
        "Xte": Xte,
        "tte": tte,
        "grid": grid,
        "topo": topo,
        "dz_dx_u": dz_dx_u,
        "dz_dy_u": dz_dy_u,
        "sample_path": sample_path,
    }


# ---------------------------------------------------------------------------
# Pérdida diaria enmascarada (directa al Skill Score + énfasis en 00 UTC y %3)
# ---------------------------------------------------------------------------

class DailySkillLoss(nn.Module):
    def __init__(self, clim_rmse: torch.Tensor, wind_speed_weight: float = 0.06, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("clim_rmse", clim_rmse.float().view(4))
        self.wind_speed_weight = wind_speed_weight
        self.eps = eps

    def forward(
        self,
        pred: torch.Tensor,     # (B, 24, 70, 35, 4)
        target: torch.Tensor,   # (B, 24, 70, 35, 4)
        valid: torch.Tensor,    # (B, 24) bool
        day_weights: torch.Tensor | None = None,  # (B,)
    ) -> torch.Tensor:
        B, T = valid.shape
        device = pred.device
        # Pesos horarios: %3 == 0 (horas evaluadas en Kaggle) 1.25x, 00 UTC 1.5x
        h_idx = torch.arange(T, device=device)
        hw = torch.ones(T, device=device, dtype=torch.float32)
        hw = torch.where((h_idx % 3) == 0, hw * 1.25, hw)
        hw = torch.where(h_idx == 0, hw * 1.40, hw)

        w = valid.float() * hw.view(1, T)  # (B, 24)
        if day_weights is not None:
            w = w * day_weights.float().view(B, 1)
        w_sum = w.sum() + 1e-8

        diff = pred.float() - target.float()
        sq = (diff * diff).mean(dim=(2, 3))  # (B, 24, 4)
        mse_var = (sq * w.unsqueeze(-1)).sum(dim=(0, 1)) / w_sum
        loss = (torch.sqrt(mse_var + self.eps) / self.clim_rmse).mean()

        if self.wind_speed_weight > 0.0:
            ws_p = torch.sqrt(pred[..., 2].float() ** 2 + pred[..., 3].float() ** 2 + 1e-4)
            ws_t = torch.sqrt(target[..., 2].float() ** 2 + target[..., 3].float() ** 2 + 1e-4)
            ws_sq = ((ws_p - ws_t) ** 2).mean(dim=(2, 3))  # (B, 24)
            ws_mse = (ws_sq * w).sum() / w_sum
            ws_denom = 0.5 * (self.clim_rmse[2] + self.clim_rmse[3])
            loss = loss + self.wind_speed_weight * (torch.sqrt(ws_mse + self.eps) / ws_denom)
        return loss


# ---------------------------------------------------------------------------
# Atención temporal sobre las 24 horas del día en el bottleneck (18x9)
# ---------------------------------------------------------------------------

class TemporalDayAttention(nn.Module):
    """Multi-Head Self-Attention a lo largo de las 24 horas del día en cada celda del bottleneck.

    Permite que 03, 06, ..., 21 UTC atiendan directamente a la condición inicial 00 UTC
    y a la trayectoria completa del día.
    """

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        self.time_pos = nn.Parameter(torch.zeros(1, 24, dim))
        nn.init.trunc_normal_(self.time_pos, std=0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.s1 = nn.Parameter(torch.full((1, 1, dim), 0.15))
        self.s2 = nn.Parameter(torch.full((1, 1, dim), 0.15))

    def forward(self, x: torch.Tensor, B: int, T: int = 24) -> torch.Tensor:
        # x: (B*T, C, H, W)
        _, C, H, W = x.shape
        # -> (B*H*W, T, C)
        xt = x.view(B, T, C, H, W).permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C)
        q = xt + self.time_pos[:, :T, :]
        out, _ = self.attn(q, q, q, need_weights=False)
        xt = xt + self.s1 * out
        xt = xt + self.s2 * self.ffn(xt)
        return xt.view(B, H, W, T, C).permute(0, 3, 4, 1, 2).reshape(B * T, C, H, W)


# ---------------------------------------------------------------------------
# Arquitectura v5: DailyTrajectoryUNet (24h Seq2Seq + Residuo Puro sobre GFS)
# ---------------------------------------------------------------------------

class DailyTrajectoryUNet(nn.Module):
    def __init__(
        self,
        grid: torch.Tensor,
        topo: torch.Tensor,
        dz_dx_u: torch.Tensor,
        dz_dy_u: torch.Tensor,
        mu_x: torch.Tensor,
        sd_x: torch.Tensor,
        res_sd: torch.Tensor,
        base_ch: int = 40,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.register_buffer("grid", grid.float())          # (1, 70, 35, 2)
        self.register_buffer("topo", topo.float())          # (12, 70, 35)
        self.register_buffer("dz_dx_u", dz_dx_u.float())    # (70, 35)
        self.register_buffer("dz_dy_u", dz_dy_u.float())    # (70, 35)
        self.register_buffer("mu_x", mu_x.float())          # (4,)
        self.register_buffer("sd_x", sd_x.float())          # (4,)
        self.register_buffer("res_sd", res_sd.float())      # (4,) std de (Y - GFS_interp)

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3
        self.hour_emb = nn.Embedding(24, 8)
        nn.init.normal_(self.hour_emb.weight, std=0.02)

        # Coarse 17x13 input por hora: X_norm(4) + X_00(4) + (X - X_00)(4) + dX_1h(4) + fluid(6) + time(6) = 28
        self.coarse_spatial = nn.Sequential(
            EDSRBlock(28, c1, dropout=dropout, dilation=1),
            EDSRBlock(c1, c1, dropout=dropout, dilation=2),
        )
        # BiGRU temporal sobre las 24h en cada celda de 17x13 (propaga 00 UTC a todo el día)
        self.coarse_gru = nn.GRU(c1, c1 // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.coarse_proj = EDSRBlock(c1 * 2, c1, dropout=dropout)

        # Mapa estático aprendido por hora (sesgo orográfico puro) + embedding espacial
        self.static_emb = nn.Parameter(torch.zeros(1, 8, 70, 35))

        # Fine 70x35 context:
        # c1 (upsampled) + gfs_n(4) + gfs00_n(4) + drift_from_00(4) + d1h(4) + extras(6: ws,oro,val,dew,trange,tanom)
        # + syn_fine(6) + topo(12) + time_all(14: 4 harm + is00 + lead + 8 emb) + static_emb(8) = c1 + 62
        in_fine = c1 + 62
        self.enc1 = EDSRBlock(in_fine, c1, dropout=dropout)
        self.film1 = SpatialFiLM(c1)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = EDSRBlock(c2, c2, dropout=dropout)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)

        # Bottleneck factorizado: Atención Espacial (18x9) + Atención Temporal (24h del día)
        self.bot_conv1 = EDSRBlock(c3, c3, dropout=dropout)
        self.bot_spatial_attn = BottleneckSelfAttention2D(c3, num_heads=4, H=18, W=9, dropout=dropout)
        self.bot_temporal_attn = TemporalDayAttention(c3, num_heads=4, dropout=dropout)
        self.bot_conv2 = EDSRBlock(c3, c3, dropout=dropout, dilation=2)

        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = EDSRBlock(c2 + c2, c2, dropout=dropout)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = EDSRBlock(c1 + c1, c1, dropout=dropout)

        # Cabezas duales + cabeza dedicada exclusivamente a 00 UTC (WRF restart)
        self.head_thermo = nn.Sequential(EDSRBlock(c1 + 16, c1, dropout=0.0), nn.Conv2d(c1, 2, 1))
        self.head_wind = nn.Sequential(EDSRBlock(c1 + 16, c1, dropout=0.0), nn.Conv2d(c1, 2, 1))
        self.head_00utc = nn.Sequential(EDSRBlock(c1 + 16, c1, dropout=0.0), nn.Conv2d(c1, 4, 1))

    def _time_channels(self, B: int, T: int, H: int, W: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.arange(T, device=device, dtype=torch.float32)
        ang1 = 2.0 * math.pi * h / 24.0
        ang2 = 4.0 * math.pi * h / 24.0
        is_00 = (h == 0).float()
        lead = h / 23.0  # tiempo transcurrido desde el restart WRF de las 00 UTC
        base6 = torch.stack([torch.sin(ang1), torch.cos(ang1), torch.sin(ang2), torch.cos(ang2), is_00, lead], dim=1)  # (T, 6)
        emb8 = self.hour_emb(torch.arange(T, device=device))  # (T, 8)
        t6 = base6.unsqueeze(0).expand(B, T, 6).reshape(B * T, 6, 1, 1).expand(B * T, 6, H, W)
        t14 = torch.cat([base6, emb8], dim=1).unsqueeze(0).expand(B, T, 14).reshape(B * T, 14, 1, 1).expand(B * T, 14, H, W)
        return t6, t14

    def forward(self, X_day: torch.Tensor) -> torch.Tensor:
        """X_day: (B, 24, 17, 13, 4) -> pred: (B, 24, 70, 35, 4) en unidades físicas."""
        B, T, _, _, _ = X_day.shape
        BT = B * T
        device = X_day.device

        X_00 = X_day[:, 0:1].expand(B, T, 17, 13, 4)
        X_prev = torch.cat([X_day[:, 0:1], X_day[:, :-1]], dim=1)

        X_n = (X_day - self.mu_x) / self.sd_x
        X00_n = (X_00 - self.mu_x) / self.sd_x
        d00_n = (X_day - X_00) / self.sd_x
        d1h_n = (X_day - X_prev) / self.sd_x

        X_flat = X_day.reshape(BT, 17, 13, 4)
        syn_c = compute_synoptic_fluid_maps(X_flat, self.mu_x, self.sd_x)  # (BT, 6, 17, 13)
        t6_c, _ = self._time_channels(B, T, 17, 13, device)

        coarse_in = torch.cat(
            [
                X_n.reshape(BT, 17, 13, 4).permute(0, 3, 1, 2),
                X00_n.reshape(BT, 17, 13, 4).permute(0, 3, 1, 2),
                d00_n.reshape(BT, 17, 13, 4).permute(0, 3, 1, 2),
                d1h_n.reshape(BT, 17, 13, 4).permute(0, 3, 1, 2),
                syn_c,
                t6_c,
            ],
            dim=1,
        )  # (BT, 28, 17, 13)

        fc_sp = self.coarse_spatial(coarse_in)  # (BT, c1, 17, 13)
        c1 = fc_sp.shape[1]
        # BiGRU a lo largo de las 24h en cada celda (17, 13)
        gru_in = fc_sp.view(B, T, c1, 17, 13).permute(0, 3, 4, 1, 2).reshape(B * 17 * 13, T, c1)
        gru_out, _ = self.coarse_gru(gru_in)  # (B*221, T, c1)
        fc_tm = gru_out.view(B, 17, 13, T, c1).permute(0, 3, 4, 1, 2).reshape(BT, c1, 17, 13)
        fc = self.coarse_proj(torch.cat([fc_sp, fc_tm], dim=1))  # (BT, c1, 17, 13)

        g_bt = self.grid.expand(BT, -1, -1, -1)
        f_up = F.grid_sample(fc, g_bt, mode="bilinear", align_corners=True, padding_mode="border")

        # Interpolación física directa de GFS y derivadas a 70x35
        gfs_t = interpolate_gfs_to_wrf(X_flat, self.grid)  # (BT, 70, 35, 4)
        gfs_00 = gfs_t.view(B, T, 70, 35, 4)[:, 0:1].expand(B, T, 70, 35, 4).reshape(BT, 70, 35, 4)
        gfs_prev = torch.cat(
            [gfs_t.view(B, T, 70, 35, 4)[:, 0:1], gfs_t.view(B, T, 70, 35, 4)[:, :-1]], dim=1
        ).reshape(BT, 70, 35, 4)

        # Rango diurno y anomalía térmica respecto a la media del día (proxy nubosidad/heladas)
        t_day = gfs_t[..., 1].view(B, T, 70, 35)
        t_range = (t_day.max(dim=1, keepdim=True).values - t_day.min(dim=1, keepdim=True).values).expand(B, T, 70, 35).reshape(BT, 70, 35)
        t_anom = (t_day - t_day.mean(dim=1, keepdim=True)).reshape(BT, 70, 35)

        rh, temp, u, v = gfs_t[..., 0], gfs_t[..., 1], gfs_t[..., 2], gfs_t[..., 3]
        wind_sd = 0.5 * (self.sd_x[2] + self.sd_x[3]) + 1e-6
        extras = torch.stack(
            [
                torch.sqrt(u * u + v * v + 1e-4) / wind_sd,
                (u * self.dz_dx_u + v * self.dz_dy_u) / wind_sd,
                (u * (-self.dz_dy_u) + v * self.dz_dx_u) / wind_sd,
                (compute_dewpoint_proxy(temp, rh) - self.mu_x[1]) / (self.sd_x[1] + 1e-6),
                t_range / (self.sd_x[1] + 1e-6),
                t_anom / (self.sd_x[1] + 1e-6),
            ],
            dim=1,
        )  # (BT, 6, 70, 35)

        syn_f = F.grid_sample(syn_c, g_bt, mode="bilinear", align_corners=True, padding_mode="border")  # (BT, 6, 70, 35)
        gfs_n = ((gfs_t - self.mu_x) / self.sd_x).permute(0, 3, 1, 2)
        gfs00_n = ((gfs_00 - self.mu_x) / self.sd_x).permute(0, 3, 1, 2)
        drift00_n = ((gfs_t - gfs_00) / self.sd_x).permute(0, 3, 1, 2)
        d1h_f = ((gfs_t - gfs_prev) / self.sd_x).permute(0, 3, 1, 2)
        topo_bt = self.topo.unsqueeze(0).expand(BT, -1, -1, -1)
        _, t14_f = self._time_channels(B, T, 70, 35, device)

        x_in = torch.cat(
            [f_up, gfs_n, gfs00_n, drift00_n, d1h_f, extras, syn_f, topo_bt, t14_f, self.static_emb.expand(BT, -1, -1, -1)],
            dim=1,
        )  # (BT, c1 + 62, 70, 35)

        # U-Net sin GroupNorm + SpatialFiLM + Bottleneck Espacio-Temporal (18x9 x 24h)
        x_pad = F.pad(x_in, (0, 1, 0, 2), mode="replicate")
        e1 = self.enc1(x_pad)
        e1 = torch.cat([self.film1(e1[:, :, :70, :35]), e1[:, :, :70, 35:]], dim=3)
        e1 = F.pad(e1, (0, 0, 0, 2), mode="replicate")

        e2 = self.enc2(self.down1(e1))
        b = self.bot_conv1(self.down2(e2))
        b = self.bot_spatial_attn(b)
        b = self.bot_temporal_attn(b, B=B, T=T)
        b = self.bot_conv2(b)

        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        feat = d1[:, :, :70, :35]

        skip_phys = torch.cat([feat, topo_bt, gfs_n], dim=1)
        out_gen = torch.cat([self.head_thermo(skip_phys), self.head_wind(skip_phys)], dim=1)  # (BT, 4, 70, 35)
        out_00 = self.head_00utc(skip_phys)  # (BT, 4, 70, 35)

        # Seleccionar cabeza dedicada exactamente en h == 0 (WRF restart)
        m00 = (torch.arange(T, device=device) == 0).view(1, T, 1, 1, 1).expand(B, T, 1, 1, 1).reshape(BT, 1, 1, 1)
        delta = torch.where(m00, out_00, out_gen).permute(0, 2, 3, 1) * self.res_sd

        # Residuo PURO sobre GFS_interp (inmune al cambio estacional Feb-Jun -> Jul-Ago)
        pred_bt = gfs_t + delta
        return pred_bt.view(B, T, 70, 35, 4)


# ---------------------------------------------------------------------------
# Utilidades de entrenamiento, evaluación hora por hora y submission
# ---------------------------------------------------------------------------

def clip_physical(pred: np.ndarray) -> np.ndarray:
    out = pred.copy()
    out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
    return out


def evaluate_hourly_breakdown(pred_flat: np.ndarray, true_flat: np.ndarray, hours_flat: np.ndarray, denom: np.ndarray) -> dict:
    rmse = np.sqrt(np.mean((pred_flat.astype(np.float64) - true_flat.astype(np.float64)) ** 2, axis=(0, 1, 2)))
    ratios = rmse / denom
    per_hour = {}
    for h in (0, 3, 6, 9, 12, 15, 18, 21):
        m = hours_flat == h
        if m.any():
            rh = np.sqrt(np.mean((pred_flat[m].astype(np.float64) - true_flat[m].astype(np.float64)) ** 2, axis=(0, 1, 2)))
            per_hour[f"{h:02d}UTC"] = round(float(1.0 - (rh / denom).mean()), 4)
    return {
        "score": float(1.0 - ratios.mean()),
        "skill_per_var": {v: round(float(1.0 - r), 4) for v, r in zip(VARS, ratios)},
        "per_hour": per_hour,
    }


@torch.inference_mode()
def predict_days(model: nn.Module, X_day: np.ndarray, device: torch.device, batch_days: int = 4) -> np.ndarray:
    model.eval()
    preds = []
    use_amp = device.type == "cuda"
    for s in range(0, len(X_day), batch_days):
        xb = torch.from_numpy(X_day[s : s + batch_days]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            pb = model(xb)
        preds.append(pb.float().cpu().numpy())
    return clip_physical(np.concatenate(preds, axis=0))


def compute_daily_buffers(data: dict, trn_d: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    tr = data["tr"]
    X_d = tr["X_day"][trn_d]
    Y_d = tr["Y_day"][trn_d]
    V_d = tr["valid"][trn_d]

    Xv = X_d[V_d]  # (N_valid, 17, 13, 4)
    Yv = Y_d[V_d]  # (N_valid, 70, 35, 4)
    mu_x = Xv.mean(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    sd_x = np.clip(Xv.std(axis=(0, 1, 2), dtype=np.float64), 1e-4, None).astype(np.float32)

    # Std del residuo puro (Y - GFS_interp) para escalado físico estable
    grid_t = torch.from_numpy(data["grid"])
    res_sq = np.zeros(4, dtype=np.float64)
    n_tot = 0
    for s in range(0, len(Xv), 128):
        gf = interpolate_gfs_to_wrf(torch.from_numpy(Xv[s : s + 128]), grid_t).numpy()
        diff = Yv[s : s + 128].astype(np.float64) - gf.astype(np.float64)
        res_sq += (diff * diff).sum(axis=(0, 1, 2))
        n_tot += len(diff) * 70 * 35
    res_sd = np.clip(np.sqrt(res_sq / max(1, n_tot)), 1e-3, None).astype(np.float32)

    # Climatología de referencia SOLO para normalizar los 4 términos de DailySkillLoss
    h_v = np.broadcast_to(np.arange(24)[None, :], V_d.shape)[V_d]
    clim = np.zeros((24, 70, 35, 4), dtype=np.float32)
    gmean = Yv.mean(axis=0, dtype=np.float64).astype(np.float32)
    for k in range(24):
        mk = h_v == k
        clim[k] = Yv[mk].mean(axis=0, dtype=np.float64).astype(np.float32) if mk.any() else gmean
    clim_rmse = np.clip(np.sqrt(np.mean((Yv.astype(np.float64) - clim[h_v].astype(np.float64)) ** 2, axis=(0, 1, 2))), 1e-4, None).astype(np.float32)

    return {
        "grid": torch.from_numpy(data["grid"]).to(device),
        "topo": torch.from_numpy(data["topo"]).to(device),
        "dz_dx_u": torch.from_numpy(data["dz_dx_u"]).to(device),
        "dz_dy_u": torch.from_numpy(data["dz_dy_u"]).to(device),
        "mu_x": torch.from_numpy(mu_x).to(device),
        "sd_x": torch.from_numpy(sd_x).to(device),
        "res_sd": torch.from_numpy(res_sd).to(device),
        "clim_rmse": torch.from_numpy(clim_rmse).to(device),
        "clim_np": clim,
    }


def train_daily_model(
    data: dict,
    trn_d: np.ndarray,
    val_d: np.ndarray | None,
    seed: int,
    epochs: int,
    batch_days: int,
    lr: float,
    patience: int,
    device: torch.device,
    fast_cpu: bool = False,
) -> tuple[DailyTrajectoryUNet, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Descarta días casi sin datos: pack_into_days los deja en ceros y ese input
    # basura atraviesa el GRU/atención (la pérdida los enmascara, pero el forward no).
    # La data oficial tiene días faltantes (21-25 mar, 24-27 abr, 31 may, 22 jun...).
    trn_d = trn_d[data["tr"]["valid"][trn_d].sum(axis=1) >= 8]
    assert len(trn_d) > 0, "No quedan días de train con >= 8 horas válidas"

    buf = compute_daily_buffers(data, trn_d, device)
    model = DailyTrajectoryUNet(
        grid=buf["grid"],
        topo=buf["topo"],
        dz_dx_u=buf["dz_dx_u"],
        dz_dy_u=buf["dz_dy_u"],
        mu_x=buf["mu_x"],
        sd_x=buf["sd_x"],
        res_sd=buf["res_sd"],
        base_ch=24 if fast_cpu else 40,
        dropout=0.08,
    ).to(device)
    ema = ModelEMA(model, decay=0.97 if len(trn_d) > 40 else 0.92)
    criterion = DailySkillLoss(buf["clim_rmse"], wind_speed_weight=0.06).to(device)

    day_w = np.linspace(0.75, 1.35, len(trn_d), dtype=np.float32) if len(trn_d) > 1 else np.ones(len(trn_d), dtype=np.float32)
    day_w = day_w / float(day_w.mean())

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    steps_per_epoch = max(1, (len(trn_d) + batch_days - 1) // batch_days)
    total_steps = max(1, epochs * steps_per_epoch)
    warmup = max(1, int(0.10 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tr = data["tr"]
    rng = np.random.RandomState(seed)
    best_score = -1e9
    best_state = None
    best_epoch = epochs
    no_improve = 0
    t0 = time.perf_counter()

    if val_d is not None and len(val_d) > 0:
        v_mask = tr["valid"][val_d]
        Y_val = tr["Y_day"][val_d][v_mask]
        h_val = np.broadcast_to(np.arange(24)[None, :], v_mask.shape)[v_mask]
        denom_val = np.clip(
            np.sqrt(np.mean((buf["clim_np"][h_val].astype(np.float64) - Y_val.astype(np.float64)) ** 2, axis=(0, 1, 2))),
            1e-4,
            None,
        )
    else:
        v_mask, Y_val, h_val, denom_val = None, None, None, None

    pos_order = np.arange(len(trn_d))
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(pos_order)
        for s in range(0, len(pos_order), batch_days):
            pb = pos_order[s : s + batch_days]
            d_idx = trn_d[pb]
            xb = torch.from_numpy(tr["X_day"][d_idx]).to(device, non_blocking=True)
            yb = torch.from_numpy(tr["Y_day"][d_idx]).to(device, non_blocking=True)
            vb = torch.from_numpy(tr["valid"][d_idx]).to(device, non_blocking=True)
            wb = torch.from_numpy(day_w[pb]).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(xb)
                loss = criterion(pred, yb, vb, wb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

        if val_d is not None and len(val_d) > 0:
            eval_net = ema.ema if ep >= max(5, epochs // 5) else model
            p_val = predict_days(eval_net, tr["X_day"][val_d], device, batch_days=batch_days)[v_mask]
            sc = evaluate_hourly_breakdown(p_val, Y_val, h_val, denom_val)["score"]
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

    elapsed = time.perf_counter() - t0
    info = {
        "seed": seed,
        "params": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": int(best_epoch),
        "best_val_score": None if best_score < -1e8 else float(best_score),
        "seconds": round(elapsed, 2),
    }
    del ema, optimizer, scaler, criterion, buf, best_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, info


def run_v5_backtest(
    data: dict,
    seeds: tuple[int, ...],
    epochs: int,
    batch_days: int,
    lr: float,
    patience: int,
    output_dir: Path,
    device: torch.device,
    fast_cpu: bool = False,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    tr = data["tr"]
    dates = tr["dates"]
    cut_reports = []
    best_epochs = []

    for c_i, (cal_s, eval_s, eval_e) in enumerate(CUTS):
        d_cal, d_ev_s, d_ev_e = cal_s[:8], eval_s[:8], eval_e[:8]
        trn_d = np.flatnonzero(dates < d_cal)
        cal_d = np.flatnonzero((dates >= d_cal) & (dates < d_ev_s))
        eval_d = np.flatnonzero((dates >= d_ev_s) & (dates < d_ev_e))
        if len(trn_d) == 0 or len(cal_d) == 0 or len(eval_d) == 0:
            continue

        print(f"\n=== Corte {c_i + 1}: train<{d_cal} ({len(trn_d)}d) | cal={len(cal_d)}d | eval={len(eval_d)}d ===", flush=True)
        seed_preds = []
        for seed in seeds:
            model, info = train_daily_model(
                data, trn_d, cal_d, seed, epochs, batch_days, lr, patience, device, fast_cpu=fast_cpu
            )
            best_epochs.append(info["best_epoch"])
            seed_preds.append(predict_days(model, tr["X_day"][eval_d], device, batch_days=batch_days))
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  [v5_daily s{seed}] val={info['best_val_score']:.4f} ep={info['best_epoch']} ({info['seconds']}s)", flush=True)

        pred_eval_d = clip_physical(np.mean(seed_preds, axis=0))
        # Evaluar exactamente las horas múltiplos de 3 válidas (protocolo idéntico a v3/v4)
        h_grid = np.broadcast_to(np.arange(24)[None, :], (len(eval_d), 24))
        ev_mask = tr["valid"][eval_d] & ((h_grid % 3) == 0)
        res = evaluate_hourly_breakdown(pred_eval_d[ev_mask], tr["Y_day"][eval_d][ev_mask], h_grid[ev_mask], PROXY_DENOM)
        print(f"  -> v5_daily eval proxy: {res['score']:.4f} | {res['skill_per_var']}", flush=True)
        print(f"     Por hora UTC: {res['per_hour']}", flush=True)
        cut_reports.append({"corte": [cal_s, eval_s, eval_e], **res})

    opt_ep = max(12, int(round(float(np.median(best_epochs)) * 1.15))) if best_epochs else epochs
    summary = {
        "version": "v5-daily-trajectory-24h",
        "seeds": list(seeds),
        "optimal_epochs": opt_ep,
        "mean_proxy_score": float(np.mean([c["score"] for c in cut_reports])) if cut_reports else None,
        "cuts": cut_reports,
    }
    (output_dir / "backtest_v5.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def train_v5_full_and_submit(
    data: dict,
    seeds: tuple[int, ...],
    epochs: int,
    batch_days: int,
    lr: float,
    output_dir: Path,
    submission_path: Path,
    device: torch.device,
    fast_cpu: bool = False,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_d = np.arange(len(data["tr"]["dates"]))
    te = data["te"]

    seed_preds = []
    manifest_models = []
    for seed in seeds:
        model, info = train_daily_model(
            data, all_d, None, seed, epochs, batch_days, lr, 0, device, fast_cpu=fast_cpu
        )
        ckpt = output_dir / f"v5_daily_seed{seed}.pt"
        torch.save(model.state_dict(), ckpt)
        info["checkpoint"] = ckpt.name
        info["size_mb"] = round(ckpt.stat().st_size / 1e6, 2)
        manifest_models.append(info)
        print(f"  [FULL v5_daily s{seed}] ep={epochs} ({info['size_mb']} MB, {info['seconds']}s)", flush=True)
        seed_preds.append(predict_days(model, te["X_day"], device, batch_days=batch_days))
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    P_days = clip_physical(np.mean(seed_preds, axis=0))  # (D_te, 24, 70, 35, 4)
    # Reconstruir mapa timestamp -> predicción (70, 35, 4)
    ts_to_pred = {}
    for d in range(len(te["dates"])):
        for h in range(24):
            if te["valid"][d, h]:
                ts_to_pred[str(te["times_day"][d, h])] = P_days[d, h]

    sample = pd.read_csv(data["sample_path"])
    parts = sample["id"].str.split("_", expand=True)
    ts_arr = parts[0].values
    r = parts[1].astype(int).values
    c = parts[2].astype(int).values

    unique_ts = pd.unique(ts_arr)
    ts_to_i = {t: i for i, t in enumerate(unique_ts)}
    P_stack = np.stack([ts_to_pred[t] for t in unique_ts], axis=0)
    ti = np.array([ts_to_i[t] for t in ts_arr], dtype=np.int64)

    sub = pd.DataFrame({"id": sample["id"]})
    for k, v in enumerate(VARS):
        sub[v] = P_stack[ti, r, c, k].round(3)
    assert not sub.isna().any().any(), "NaNs detectados en submission v5!"

    submission_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(submission_path, index=False)
    sha256 = hashlib.sha256(submission_path.read_bytes()).hexdigest()

    manifest = {
        "version": "v5-daily-trajectory-24h",
        "seeds": list(seeds),
        "epochs": epochs,
        "models": manifest_models,
        "submission": str(submission_path),
        "rows": int(len(sub)),
        "sha256": sha256,
    }
    (output_dir / "manifest_v5.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSubmission v5 generada: {submission_path} ({len(sub)} filas, SHA-256={sha256[:16]}...)", flush=True)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="v5 Daily-Trajectory 24h Seq2Seq")
    p.add_argument("--mode", choices=("validate", "train_full", "all"), default="all")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--output", type=Path, default=Path("models/v5"))
    p.add_argument("--submission", type=Path, default=Path("v5_daily_trajectory_24h.csv"))
    p.add_argument("--epochs", type=int, default=55)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-days", type=int, default=4)
    p.add_argument("--backtest-seeds", type=int, default=1)
    p.add_argument("--final-seeds", type=int, default=3)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--fast-cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fast_cpu = args.fast_cpu or (device.type == "cpu")
    data = load_daily_dataset(args.data_dir)
    print(f"Device: {device} | fast_cpu={fast_cpu} | Train days: {len(data['tr']['dates'])} | Test days: {len(data['te']['dates'])}", flush=True)

    opt_ep = args.epochs
    if args.mode in ("validate", "all"):
        bt = run_v5_backtest(
            data, tuple(range(args.backtest_seeds)), args.epochs, args.batch_days, args.lr, args.patience, args.output, device, fast_cpu
        )
        opt_ep = bt["optimal_epochs"]
        print("\n=== Resumen Backtest v5 ===")
        print("Media proxy 3 cortes:", bt["mean_proxy_score"])
        print("Épocas óptimas      :", opt_ep)

    if args.mode in ("train_full", "all"):
        train_v5_full_and_submit(
            data, tuple(range(args.final_seeds)), opt_ep, args.batch_days, args.lr, args.output, args.submission, device, fast_cpu
        )


if __name__ == "__main__":
    main()
