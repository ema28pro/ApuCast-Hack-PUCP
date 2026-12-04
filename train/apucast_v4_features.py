"""ApuCast v4.3: Features físicos 24h + dinámica de fluidos sinóptica en la caja 17x13.

100% basado en la data oficial de la competencia (train.npz, test.npz, static.npz)
y 100% compatible con gfs_forecast.py (Open-Meteo).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

VARS = ("RH", "T", "U", "V")
UNITS = ("%", "K", "m/s", "m/s")

# Ventana temporal de 12 pasos (ciclo 24h + persistencia ayer t-24)
LAGS = (-24, -12, -6, -3, -2, -1, 0, 1, 2, 3, 6, 12)
CENTER_IDX = LAGS.index(0)


def extract_hours(times: np.ndarray) -> np.ndarray:
    return np.array([int(str(k)[-2:]) for k in times], dtype=np.int64)


def compute_climatology(Y: np.ndarray, times: np.ndarray) -> np.ndarray:
    h = extract_hours(times)
    clim = np.empty((24,) + Y.shape[1:], dtype=np.float32)
    global_mean = Y.mean(axis=0, dtype=np.float64).astype(np.float32)
    for k in range(24):
        mask = h == k
        clim[k] = Y[mask].mean(axis=0, dtype=np.float64).astype(np.float32) if mask.any() else global_mean
    return clim


def build_centered_windows(X: np.ndarray, times: np.ndarray, lags: tuple[int, ...] = LAGS) -> np.ndarray:
    ts = pd.to_datetime([str(k) for k in times], format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    n = len(X)
    out = np.empty((n, len(lags)) + X.shape[1:], dtype=np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            idx = pos.get(k + pd.Timedelta(hours=lag), None)
            if idx is None:
                step = -1 if lag > 0 else 1
                cur = lag + step
                while cur != 0:
                    idx = pos.get(k + pd.Timedelta(hours=cur), None)
                    if idx is not None:
                        break
                    cur += step
                if idx is None:
                    idx = i
            out[i, j] = X[idx]
    return out


def build_neighbor_indices(times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Para cada índice i, devuelve (idx_prev, idx_next) para t-1 y t+1 (con fallback a i).

    Respeta el borde de reinicio WRF a las 00 UTC: no enlaza 23 UTC -> 00 UTC en TTA.
    """
    ts = pd.to_datetime([str(k) for k in times], format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    n = len(times)
    prev_idx = np.arange(n, dtype=np.int64)
    next_idx = np.arange(n, dtype=np.int64)
    for i, k in enumerate(ts):
        p = pos.get(k - pd.Timedelta(hours=1), None)
        nx = pos.get(k + pd.Timedelta(hours=1), None)
        if p is not None:
            prev_idx[i] = p
        if nx is not None:
            next_idx[i] = nx
    return prev_idx, next_idx


def build_sampling_grid(static_npz) -> np.ndarray:
    glat = static_npz["gfs_lats"]
    glon = static_npz["gfs_lons"]
    wlat = static_npz["wrf_lats"]
    wlon = static_npz["wrf_lons"]
    LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2.0 - 1.0
    gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2.0 - 1.0
    return np.stack([gx, gy], axis=-1)[None].astype(np.float32)


def _box_blur_2d(arr: np.ndarray, kernel: int) -> np.ndarray:
    t = torch.from_numpy(arr.astype(np.float32))[None, None]
    pad = kernel // 2
    t = F.pad(t, (pad, pad, pad, pad), mode="replicate")
    out = F.avg_pool2d(t, kernel_size=kernel, stride=1)
    return out[0, 0].numpy()


def build_topographic_features(static_npz) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """12 canales físicos estáticos (12, 70, 35) desde static.npz."""
    dem = static_npz["dem"].astype(np.float32)
    wlat = static_npz["wrf_lats"].astype(np.float32)
    wlon = static_npz["wrf_lons"].astype(np.float32)

    dz_dy, dz_dx = np.gradient(dem)
    slope = np.sqrt(dz_dx ** 2 + dz_dy ** 2 + 1e-6)
    aspect = np.arctan2(dz_dy, dz_dx)

    tpi3 = dem - _box_blur_2d(dem, 3)
    tpi7 = dem - _box_blur_2d(dem, 7)
    tpi15 = dem - _box_blur_2d(dem, 15)
    tpi25 = dem - _box_blur_2d(dem, 25)

    LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
    lat_n = (LAT - LAT.mean()) / (LAT.std() + 1e-6)
    lon_n = (LON - LON.mean()) / (LON.std() + 1e-6)

    def _std(a: np.ndarray) -> np.ndarray:
        return (a - a.mean()) / (a.std() + 1e-6)

    topo = np.stack(
        [
            _std(dem),
            _std(dz_dx),
            _std(dz_dy),
            _std(slope),
            np.sin(aspect).astype(np.float32),
            np.cos(aspect).astype(np.float32),
            _std(tpi3),
            _std(tpi7),
            _std(tpi15),
            _std(tpi25),
            lat_n.astype(np.float32),
            lon_n.astype(np.float32),
        ],
        axis=0,
    ).astype(np.float32)

    grad_scale = float(np.sqrt(np.mean(dz_dx ** 2 + dz_dy ** 2)) + 1e-6)
    return topo, (dz_dx / grad_scale).astype(np.float32), (dz_dy / grad_scale).astype(np.float32)


def compute_dewpoint_proxy(T_k: torch.Tensor, RH_pct: torch.Tensor) -> torch.Tensor:
    T_c = T_k - 273.15
    rh = torch.clamp(RH_pct, 1.0, 100.0) / 100.0
    a, b = 17.625, 243.04
    gamma = torch.log(rh) + (a * T_c) / (b + T_c)
    td_c = (b * gamma) / (a - gamma)
    return td_c + 273.15


def interpolate_gfs_to_wrf(X_raw: torch.Tensor, grid: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
    B = X_raw.shape[0]
    x_chw = X_raw.permute(0, 3, 1, 2)
    g = grid.expand(B, -1, -1, -1)
    fine = F.grid_sample(x_chw, g, mode=mode, align_corners=True, padding_mode="border")
    return fine.permute(0, 2, 3, 1)


def _spatial_grad_coarse(field_bhw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradientes (df/dx_east, df/dy_north) sobre la grilla GFS 17x13 (fila 0 = norte, col 0 = oeste)."""
    f = field_bhw.unsqueeze(1)  # (B, 1, 17, 13)
    fp = F.pad(f, (1, 1, 1, 1), mode="replicate")
    # dx (oeste -> este): col+1 - col-1
    df_dx = 0.5 * (fp[:, 0, 1:-1, 2:] - fp[:, 0, 1:-1, :-2])
    # dy (sur -> norte): como fila 0 = norte, norte es row-1 y sur es row+1
    df_dy = 0.5 * (fp[:, 0, :-2, 1:-1] - fp[:, 0, 2:, 1:-1])
    return df_dx, df_dy


def compute_synoptic_fluid_maps(
    x_t_coarse: torch.Tensor,
    mu_x: torch.Tensor,
    sd_x: torch.Tensor,
) -> torch.Tensor:
    """Calcula 6 campos de dinámica de fluidos sobre toda la grilla GFS 17x13 (B, 6, 17, 13).

    Canales:
      0: Divergencia del viento: dU/dx + dV/dy
      1: Vorticidad (rotacional): dV/dx - dU/dy
      2: Gradiente térmico zonal: dT/dx (brisas costa-cordillera)
      3: Gradiente térmico meridional: dT/dy
      4: Advección térmica: -(U*dT/dx + V*dT/dy) (llegada de frentes fríos/cálidos)
      5: Advección de humedad: -(U*dRH/dx + V*dRH/dy) (entrada de humedad Pacífico/Amazonía)
    """
    rh = x_t_coarse[..., 0]
    temp = x_t_coarse[..., 1]
    u = x_t_coarse[..., 2]
    v = x_t_coarse[..., 3]

    wind_sd = 0.5 * (sd_x[2] + sd_x[3]) + 1e-6
    du_dx, du_dy = _spatial_grad_coarse(u)
    dv_dx, dv_dy = _spatial_grad_coarse(v)
    dt_dx, dt_dy = _spatial_grad_coarse(temp)
    drh_dx, drh_dy = _spatial_grad_coarse(rh)

    div = (du_dx + dv_dy) / wind_sd
    vort = (dv_dx - du_dy) / wind_sd
    gt_x = dt_dx / (sd_x[1] + 1e-6)
    gt_y = dt_dy / (sd_x[1] + 1e-6)
    adv_t = -(u * dt_dx + v * dt_dy) / (wind_sd * (sd_x[1] + 1e-6))
    adv_rh = -(u * drh_dx + v * drh_dy) / (wind_sd * (sd_x[0] + 1e-6))

    return torch.stack([div, vort, gt_x, gt_y, adv_t, adv_rh], dim=1)  # (B, 6, 17, 13)


def compute_dynamic_physics_maps(
    x_win_raw: torch.Tensor,
    grid: torch.Tensor,
    dz_dx_u: torch.Tensor,
    dz_dy_u: torch.Tensor,
    mu_x: torch.Tensor,
    sd_x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Devuelve:
      - gfs_t_fine (B, 70, 35, 4)
      - syn_coarse (B, 6, 17, 13) dinámica de fluidos sinóptica
      - dyn_fine   (B, 27, 70, 35) = 21 mapas físicos 24h + 6 mapas sinópticos interpolados
    """
    idx_m24 = LAGS.index(-24)
    idx_m3 = LAGS.index(-3)
    idx_p3 = LAGS.index(3)

    gfs_t = interpolate_gfs_to_wrf(x_win_raw[:, CENTER_IDX], grid)
    gfs_m3 = interpolate_gfs_to_wrf(x_win_raw[:, idx_m3], grid)
    gfs_p3 = interpolate_gfs_to_wrf(x_win_raw[:, idx_p3], grid)
    gfs_m24 = interpolate_gfs_to_wrf(x_win_raw[:, idx_m24], grid)

    syn_coarse = compute_synoptic_fluid_maps(x_win_raw[:, CENTER_IDX], mu_x, sd_x)  # (B, 6, 17, 13)
    B = x_win_raw.shape[0]
    syn_fine = F.grid_sample(
        syn_coarse,
        grid.expand(B, -1, -1, -1),
        mode="bilinear",
        align_corners=True,
        padding_mode="border",
    )  # (B, 6, 70, 35)

    win24 = x_win_raw[:, 1:]
    t24_range_c = win24[..., 1].max(dim=1).values - win24[..., 1].min(dim=1).values
    t24_mean_c = win24[..., 1].mean(dim=1)
    rh24_mean_c = win24[..., 0].mean(dim=1)
    stats_c = torch.stack([t24_range_c, t24_mean_c, rh24_mean_c], dim=-1)
    stats_f = F.grid_sample(
        stats_c.permute(0, 3, 1, 2),
        grid.expand(B, -1, -1, -1),
        mode="bilinear",
        align_corners=True,
        padding_mode="border",
    ).permute(0, 2, 3, 1)

    rh, temp, u, v = gfs_t[..., 0], gfs_t[..., 1], gfs_t[..., 2], gfs_t[..., 3]
    u24, v24 = gfs_m24[..., 2], gfs_m24[..., 3]
    wind_sd = 0.5 * (sd_x[2] + sd_x[3]) + 1e-6

    gfs_norm = (gfs_t - mu_x) / sd_x
    d_past = (gfs_t - gfs_m3) / sd_x
    d_fut = (gfs_p3 - gfs_t) / sd_x

    ws_now = torch.sqrt(u * u + v * v + 1e-4)
    ws_m24 = torch.sqrt(u24 * u24 + v24 * v24 + 1e-4)
    extras = torch.stack(
        [
            ws_now / wind_sd,
            (u * dz_dx_u + v * dz_dy_u) / wind_sd,
            (u * (-dz_dy_u) + v * dz_dx_u) / wind_sd,
            (compute_dewpoint_proxy(temp, rh) - mu_x[1]) / (sd_x[1] + 1e-6),
            stats_f[..., 0] / (sd_x[1] + 1e-6),
            (temp - stats_f[..., 1]) / (sd_x[1] + 1e-6),
            (rh - stats_f[..., 2]) / (sd_x[0] + 1e-6),
            (temp - gfs_m24[..., 1]) / (sd_x[1] + 1e-6),
            (ws_now - ws_m24) / wind_sd,
        ],
        dim=-1,
    )
    dyn21 = torch.cat([gfs_norm, d_past, d_fut, extras], dim=-1).permute(0, 3, 1, 2)  # (B, 21, 70, 35)
    return gfs_t, syn_coarse, torch.cat([dyn21, syn_fine], dim=1)  # (B, 27, 70, 35)
