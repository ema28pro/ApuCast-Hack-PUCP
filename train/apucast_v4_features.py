"""ApuCast v4.2: Ingeniería de features físicos, ciclo diurno 24h y persistencia.

100% basado en la data oficial de la competencia (train.npz, test.npz, static.npz)
y 100% compatible con gfs_forecast.py (Open-Meteo) para el producto final.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

VARS = ("RH", "T", "U", "V")
UNITS = ("%", "K", "m/s", "m/s")

# Ventana temporal de 12 pasos cubriendo ciclo completo de 24h + persistencia ayer (t-24)
# 100% legal: GFS es entrada de pronóstico disponible en test.npz (792h) y Open-Meteo.
LAGS = (-24, -12, -6, -3, -2, -1, 0, 1, 2, 3, 6, 12)
CENTER_IDX = LAGS.index(0)


def extract_hours(times: np.ndarray) -> np.ndarray:
    """Extrae la hora UTC (0..23) de timestamps 'YYYYMMDDHH'."""
    return np.array([int(str(k)[-2:]) for k in times], dtype=np.int64)


def compute_climatology(Y: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Climatología horaria (24, 70, 35, 4) sobre las horas de entrenamiento."""
    h = extract_hours(times)
    clim = np.empty((24,) + Y.shape[1:], dtype=np.float32)
    global_mean = Y.mean(axis=0, dtype=np.float64).astype(np.float32)
    for k in range(24):
        mask = h == k
        clim[k] = Y[mask].mean(axis=0, dtype=np.float64).astype(np.float32) if mask.any() else global_mean
    return clim


def build_centered_windows(X: np.ndarray, times: np.ndarray, lags: tuple[int, ...] = LAGS) -> np.ndarray:
    """Construye ventanas temporales de 12 pasos (N, len(lags), 17, 13, 4).

    Si falta una hora por un hueco o borde, toma la hora disponible más cercana hacia t.
    """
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


def build_sampling_grid(static_npz) -> np.ndarray:
    """Construye la grilla normalizada [-1, 1] para F.grid_sample (1, 70, 35, 2)."""
    glat = static_npz["gfs_lats"]  # (17,) fila 0 = norte
    glon = static_npz["gfs_lons"]  # (13,) col 0 = oeste
    wlat = static_npz["wrf_lats"]  # (70,) fila 0 = sur
    wlon = static_npz["wrf_lons"]  # (35,) col 0 = oeste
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
    """Genera 12 canales físicos estáticos (12, 70, 35) a partir de static.npz."""
    dem = static_npz["dem"].astype(np.float32)
    wlat = static_npz["wrf_lats"].astype(np.float32)
    wlon = static_npz["wrf_lons"].astype(np.float32)

    dz_dy, dz_dx = np.gradient(dem)
    slope = np.sqrt(dz_dx ** 2 + dz_dy ** 2 + 1e-6)
    aspect = np.arctan2(dz_dy, dz_dx)
    sin_asp = np.sin(aspect)
    cos_asp = np.cos(aspect)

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
            sin_asp.astype(np.float32),
            cos_asp.astype(np.float32),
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
    dz_dx_u = (dz_dx / grad_scale).astype(np.float32)
    dz_dy_u = (dz_dy / grad_scale).astype(np.float32)
    return topo, dz_dx_u, dz_dy_u


def compute_dewpoint_proxy(T_k: torch.Tensor, RH_pct: torch.Tensor) -> torch.Tensor:
    """Punto de rocío aproximado (K) mediante fórmula de Magnus."""
    T_c = T_k - 273.15
    rh = torch.clamp(RH_pct, 1.0, 100.0) / 100.0
    a, b = 17.625, 243.04
    gamma = torch.log(rh) + (a * T_c) / (b + T_c)
    td_c = (b * gamma) / (a - gamma)
    return td_c + 273.15


def interpolate_gfs_to_wrf(
    X_raw: torch.Tensor,
    grid: torch.Tensor,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Interpola X_raw (B, 17, 13, 4) a la grilla WRF (B, 70, 35, 4)."""
    B = X_raw.shape[0]
    x_chw = X_raw.permute(0, 3, 1, 2)
    g = grid.expand(B, -1, -1, -1)
    fine = F.grid_sample(x_chw, g, mode=mode, align_corners=True, padding_mode="border")
    return fine.permute(0, 2, 3, 1)


def compute_dynamic_physics_maps(
    x_win_raw: torch.Tensor,
    grid: torch.Tensor,
    dz_dx_u: torch.Tensor,
    dz_dy_u: torch.Tensor,
    mu_x: torch.Tensor,
    sd_x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calcula gfs_t_fine (B, 70, 35, 4) y 21 mapas físicos dinámicos (B, 21, 70, 35).

    Canales dinámicos (21):
      - GFS interpolado normalizado en t (4)
      - Tendencia pasada GFS(t) - GFS(t-3) normalizada (4)
      - Tendencia futura GFS(t+3) - GFS(t) normalizada (4)
      - Velocidad del viento |V| (1)
      - Elevación orográfica U*dz/dx + V*dz/dy (1)
      - Encajonamiento tangencial U*(-dz/dy) + V*dz/dx (1)
      - Punto de rocío normalizado (1)
      - Amplitud térmica diurna 24h (proxy cielo despejado/heladas) (1)
      - Anomalía térmica vs media 24h: T(t) - T_mean_24h (1)
      - Anomalía humedad vs media 24h: RH(t) - RH_mean_24h (1)
      - Frente térmico 24h: T(t) - T(t-24) (1)
      - Cambio velocidad viento 24h: |V(t)| - |V(t-24)| (1)
    """
    idx_m24 = LAGS.index(-24)
    idx_m3 = LAGS.index(-3)
    idx_p3 = LAGS.index(3)

    gfs_t = interpolate_gfs_to_wrf(x_win_raw[:, CENTER_IDX], grid)
    gfs_m3 = interpolate_gfs_to_wrf(x_win_raw[:, idx_m3], grid)
    gfs_p3 = interpolate_gfs_to_wrf(x_win_raw[:, idx_p3], grid)
    gfs_m24 = interpolate_gfs_to_wrf(x_win_raw[:, idx_m24], grid)

    # Estadísticas 24h sobre la ventana coarse (rápido) e interpolación a 70x35
    # Usamos todos los pasos excepto t-24 (de -12 a +12 = 24 horas centradas en t)
    win24 = x_win_raw[:, 1:]  # (B, 11, 17, 13, 4)
    t24_range_c = win24[..., 1].max(dim=1).values - win24[..., 1].min(dim=1).values
    t24_mean_c = win24[..., 1].mean(dim=1)
    rh24_mean_c = win24[..., 0].mean(dim=1)
    stats_c = torch.stack([t24_range_c, t24_mean_c, rh24_mean_c], dim=-1)  # (B, 17, 13, 3)
    B = x_win_raw.shape[0]
    stats_f = F.grid_sample(
        stats_c.permute(0, 3, 1, 2),
        grid.expand(B, -1, -1, -1),
        mode="bilinear",
        align_corners=True,
        padding_mode="border",
    ).permute(0, 2, 3, 1)  # (B, 70, 35, 3)

    rh, temp, u, v = gfs_t[..., 0], gfs_t[..., 1], gfs_t[..., 2], gfs_t[..., 3]
    u24, v24 = gfs_m24[..., 2], gfs_m24[..., 3]
    wind_sd = 0.5 * (sd_x[2] + sd_x[3]) + 1e-6

    gfs_norm = (gfs_t - mu_x) / sd_x
    d_past = (gfs_t - gfs_m3) / sd_x
    d_fut = (gfs_p3 - gfs_t) / sd_x

    ws_now = torch.sqrt(u * u + v * v + 1e-4)
    ws_m24 = torch.sqrt(u24 * u24 + v24 * v24 + 1e-4)
    wind_speed = ws_now / wind_sd
    oro_lift = (u * dz_dx_u + v * dz_dy_u) / wind_sd
    valley_chan = (u * (-dz_dy_u) + v * dz_dx_u) / wind_sd
    dew_p = (compute_dewpoint_proxy(temp, rh) - mu_x[1]) / (sd_x[1] + 1e-6)

    t_diurnal_range = stats_f[..., 0] / (sd_x[1] + 1e-6)
    t_anom_24h = (temp - stats_f[..., 1]) / (sd_x[1] + 1e-6)
    rh_anom_24h = (rh - stats_f[..., 2]) / (sd_x[0] + 1e-6)
    t_pers_24h = (temp - gfs_m24[..., 1]) / (sd_x[1] + 1e-6)
    ws_pers_24h = (ws_now - ws_m24) / wind_sd

    extras = torch.stack(
        [
            wind_speed,
            oro_lift,
            valley_chan,
            dew_p,
            t_diurnal_range,
            t_anom_24h,
            rh_anom_24h,
            t_pers_24h,
            ws_pers_24h,
        ],
        dim=-1,
    )  # (B, 70, 35, 9)
    full = torch.cat([gfs_norm, d_past, d_fut, extras], dim=-1)  # (B, 70, 35, 21)
    return gfs_t, full.permute(0, 3, 1, 2)
