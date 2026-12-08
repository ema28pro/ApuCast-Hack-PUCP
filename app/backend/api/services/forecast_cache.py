"""In-memory + disk forecast cache, GFS Open-Meteo fetching, and DTO builders."""
from __future__ import annotations

import logging
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ..config import APP_DIR, Settings
from ..schemas import (
    GridBoundsDTO,
    GridMetaDTO,
    GridSnapshotDTO,
    HealthResponseDTO,
    HourlyPointStatDTO,
    LandmarkDTO,
    LayerKey,
    PointForecastDTO,
)
from ...model.services.model_runner import ModelRunner
from ...shared.interpolation import bilinear_gfs_to_wrf
from ...shared.static_grid import StaticGrid
from .risk_engine import (
    build_point_alerts,
    compute_risk_grid,
    feels_like_c,
    wind_dir_deg,
    wind_speed_kmh,
)

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from gfs_forecast import (  # noqa: E402
    LATS as GFS_LATS,
    LONS as GFS_LONS,
    get_gfs_forecast,
    make_windows,
)

logger = logging.getLogger("apucast.cache")

DAYS_ES = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]

LAYER_META: dict[LayerKey, tuple[str, float, float]] = {
    "temp": ("°C", -12.0, 26.0),
    "risk": ("0-100", 0.0, 100.0),
    "wind": ("km/h", 0.0, 65.0),
    "rh": ("%", 0.0, 100.0),
}


def _format_lima(t_utc: str, short: bool = False) -> str:
    dt_utc = datetime.strptime(str(t_utc), "%Y%m%d%H").replace(tzinfo=timezone.utc)
    dt_lima = dt_utc - timedelta(hours=5)
    if short:
        return dt_lima.strftime("%H:%M")
    day_name = DAYS_ES[dt_lima.weekday()]
    return f"{day_name} {dt_lima.strftime('%d/%m %H:00')}"


def _latest_gfs_cycle_iso(t_utc_first: str) -> str:
    dt = datetime.strptime(str(t_utc_first), "%Y%m%d%H").replace(tzinfo=timezone.utc)
    cycle_hour = (dt.hour // 6) * 6
    cycle_dt = dt.replace(hour=cycle_hour, minute=0, second=0, microsecond=0)
    return cycle_dt.strftime("%Y-%m-%dT%H:00Z")


def _crop_gfs_indices(static: StaticGrid) -> tuple[np.ndarray, np.ndarray, GridBoundsDTO]:
    """Select GFS 0.25° cells covering the WRF 3 km domain (row 0 = north)."""
    lat_mask = (GFS_LATS <= static.bounds.north + 0.25) & (
        GFS_LATS >= static.bounds.south - 0.25
    )
    lon_mask = (GFS_LONS >= static.bounds.west - 0.25) & (
        GFS_LONS <= static.bounds.east + 0.25
    )
    lat_idx = np.where(lat_mask)[0]
    lon_idx = np.where(lon_mask)[0]
    bounds = GridBoundsDTO(
        north=round(float(GFS_LATS[lat_idx[0]]), 4),
        south=round(float(GFS_LATS[lat_idx[-1]]), 4),
        west=round(float(GFS_LONS[lon_idx[0]]), 4),
        east=round(float(GFS_LONS[lon_idx[-1]]), 4),
    )
    return lat_idx, lon_idx, bounds


def _build_synthetic_gfs(forecast_hours: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic offline GFS fallback if Open-Meteo is unreachable and no disk cache exists."""
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    total_h = forecast_hours + 2
    times = np.array(
        [(now_utc + timedelta(hours=h - 2)).strftime("%Y%m%d%H") for h in range(total_h)]
    )
    X = np.zeros((total_h, 17, 13, 4), dtype=np.float32)
    lon_grid = np.linspace(0.0, 1.0, 13)[None, :]  # coast (0) -> Andes (1)
    lat_grid = np.linspace(0.0, 1.0, 17)[:, None]

    for h in range(total_h):
        dt_lima_h = (now_utc.hour + h - 2 - 5) % 24
        diurnal = np.sin((dt_lima_h - 6) / 24.0 * 2.0 * np.pi)  # min ~06:00, max ~15:00
        temp_c = 21.0 - 15.0 * lon_grid + 4.5 * diurnal - 1.5 * lat_grid
        rh = np.clip(72.0 - 18.0 * diurnal + 12.0 * lon_grid, 20.0, 98.0)
        u = -2.5 - 3.5 * lon_grid + 1.8 * diurnal
        v = 1.5 + 2.0 * np.cos(dt_lima_h / 24.0 * 2.0 * np.pi)
        X[h, :, :, 0] = rh
        X[h, :, :, 1] = temp_c + 273.15
        X[h, :, :, 2] = u
        X[h, :, :, 3] = v
    return X, times


class ForecastCache:
    """Thread-safe cache holding the latest 3 km downscaled tensors in RAM + disk backup."""

    def __init__(
        self,
        settings: Settings,
        static: StaticGrid,
        runner: ModelRunner,
        static_report: object | None = None,
    ) -> None:
        self.settings = settings
        self.static = static
        self.runner = runner
        self.static_report = static_report
        self._lock = threading.RLock()

        self.settings.cache_dir.mkdir(parents=True, exist_ok=True)
        self.gfs_disk_cache: Path = self.settings.cache_dir / "gfs_raw_cache.npz"
        self.pred_disk_cache: Path = self.settings.cache_dir / "forecast_pred_cache.npz"

        self._gfs_lat_idx, self._gfs_lon_idx, self._gfs_coarse_bounds = _crop_gfs_indices(
            static
        )

        # Populated on load/refresh (all spatial axes in API order: row 0 = NORTH)
        self.times_utc: np.ndarray = np.array([], dtype=str)
        self.timestamps_lima: list[str] = []
        self.timestamps_lima_short: list[str] = []
        self.temp_c: np.ndarray | None = None          # (H, 70, 35)
        self.rh_pct: np.ndarray | None = None          # (H, 70, 35)
        self.wind_kmh: np.ndarray | None = None        # (H, 70, 35)
        self.wind_dir: np.ndarray | None = None        # (H, 70, 35)
        self.feels_like: np.ndarray | None = None      # (H, 70, 35)
        self.risk_score: np.ndarray | None = None      # (H, 70, 35)
        self.gfs_interp_temp_c: np.ndarray | None = None  # (H, 70, 35) bilinear GFS for Δ
        self.gfs_coarse_layers: dict[LayerKey, np.ndarray] = {}  # (H, gh, gw)

        self.gfs_cycle_utc: str = ""
        self.inference_ms: int = 0
        self.total_refresh_ms: int = 0
        self.last_updated_ts: float = 0.0
        self.last_updated_utc: str = ""
        self.is_fallback_cache: bool = False
        self.gfs_status_code: str = "GFS_UNINITIALIZED"
        self.gfs_status_detail: str = ""

    def refresh(self, force_download: bool = False) -> tuple[bool, str]:
        """Fetch latest GFS (or disk/offline fallback), run model inference, and swap RAM tensors."""
        t_refresh_start = time.perf_counter()
        X_gfs: np.ndarray | None = None
        times: np.ndarray | None = None
        is_fallback = False
        msg = "Live GFS forecast refreshed."

        gfs_code = "GFS_LIVE_OK"
        if self.settings.enable_live_gfs:
            try:
                max_age = 0.0 if force_download else self.settings.refresh_interval_hours
                X_gfs, times = get_gfs_forecast(
                    forecast_hours=self.settings.forecast_hours,
                    past_hours=2,
                    cache_path=str(self.gfs_disk_cache),
                    cache_max_age_h=max_age,
                )
            except Exception as exc:
                logger.warning("Live Open-Meteo GFS fetch failed: %s", exc)
                gfs_code = "GFS_OPEN_METEO_ERROR"
                msg = f"Open-Meteo falló ({exc}); usando caché/respaldo."
        else:
            gfs_code = "GFS_LIVE_DISABLED"
            msg = "APUCAST_ENABLE_LIVE_GFS=false (modo offline)."

        if X_gfs is None and self.gfs_disk_cache.exists():
            try:
                d = np.load(self.gfs_disk_cache)
                X_gfs, times = d["X"], d["times"]
                is_fallback = True
                if gfs_code == "GFS_LIVE_OK":
                    gfs_code = "GFS_DISK_BACKUP"
                logger.info("Loaded GFS backup from %s", self.gfs_disk_cache)
            except Exception as exc:
                logger.warning("Failed reading disk GFS cache: %s", exc)

        if X_gfs is None or times is None or len(times) < 3:
            X_gfs, times = _build_synthetic_gfs(self.settings.forecast_hours)
            is_fallback = True
            gfs_code = "GFS_SYNTHETIC_FALLBACK"
            msg = "Sin conexión a Open-Meteo ni caché en disco; usando GFS sintético de respaldo."

        Xw, tw = make_windows(X_gfs, times)  # (N, 3, 17, 13, 4), row 0 = north
        # Cap to configured forecast_hours
        max_h = min(len(tw), self.settings.forecast_hours)
        Xw = Xw[:max_h]
        tw = tw[:max_h]

        # Run Kaggle model -> Y (N, 70, 35, 4) with row 0 = SOUTH
        Y_south_up, inf_ms = self.runner.predict(
            Xw,
            self.static,
            X_raw=X_gfs,
            times_raw=times,
            target_times=tw,
        )

        # Flip spatial latitude axis ONCE so API tensors are row 0 = NORTH
        Y_north_up = Y_south_up[:, ::-1, :, :].copy()

        rh = np.clip(Y_north_up[..., 0], 0.0, 100.0).astype(np.float32)
        temp_c = (Y_north_up[..., 1] - 273.15).astype(np.float32)
        u_ms = Y_north_up[..., 2].astype(np.float32)
        v_ms = Y_north_up[..., 3].astype(np.float32)

        w_kmh = wind_speed_kmh(u_ms, v_ms).astype(np.float32)
        w_dir = wind_dir_deg(u_ms, v_ms).astype(np.float32)
        fl_c = feels_like_c(temp_c, w_kmh).astype(np.float32)
        risk = compute_risk_grid(temp_c, rh, w_kmh)

        # Interpolated GFS 27 km temperature on the 70x35 grid (row 0 = north) for Δ comparison
        Xt_curr = Xw[:, -1]  # (N, 17, 13, 4), row 0 = north
        gfs_interp_su = bilinear_gfs_to_wrf(
            Xt_curr, self.static.wrf_lats_south_up, self.static.wrf_lons
        )
        gfs_interp_temp_nu = (gfs_interp_su[:, ::-1, :, 1] - 273.15).astype(np.float32)

        # Cropped coarse GFS 27 km grids (row 0 = north) for visual overlay toggle
        gfs_crop = Xt_curr[:, self._gfs_lat_idx, :, :][:, :, self._gfs_lon_idx, :]
        gfs_c_rh = np.clip(gfs_crop[..., 0], 0.0, 100.0).astype(np.float32)
        gfs_c_temp = (gfs_crop[..., 1] - 273.15).astype(np.float32)
        gfs_c_wind = wind_speed_kmh(gfs_crop[..., 2], gfs_crop[..., 3]).astype(np.float32)
        gfs_c_risk = compute_risk_grid(gfs_c_temp, gfs_c_rh, gfs_c_wind)

        ts_lima = [_format_lima(t, short=False) for t in tw]
        ts_short = [_format_lima(t, short=True) for t in tw]
        cycle_iso = _latest_gfs_cycle_iso(tw[0])

        with self._lock:
            self.times_utc = tw
            self.timestamps_lima = ts_lima
            self.timestamps_lima_short = ts_short
            self.temp_c = temp_c
            self.rh_pct = rh
            self.wind_kmh = w_kmh
            self.wind_dir = w_dir
            self.feels_like = fl_c
            self.risk_score = risk
            self.gfs_interp_temp_c = gfs_interp_temp_nu
            self.gfs_coarse_layers = {
                "temp": gfs_c_temp,
                "risk": gfs_c_risk,
                "wind": gfs_c_wind,
                "rh": gfs_c_rh,
            }
            self.gfs_cycle_utc = cycle_iso
            self.inference_ms = inf_ms
            self.total_refresh_ms = max(1, int(round((time.perf_counter() - t_refresh_start) * 1000)))
            self.last_updated_ts = time.time()
            self.last_updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            self.is_fallback_cache = is_fallback
            self.gfs_status_code = gfs_code
            self.gfs_status_detail = msg

        try:
            np.savez_compressed(
                self.pred_disk_cache,
                times_utc=tw,
                temp_c=temp_c,
                rh_pct=rh,
                wind_kmh=w_kmh,
                risk_score=risk,
            )
        except Exception as exc:
            logger.debug("Could not persist prediction cache: %s", exc)

        logger.info(
            "Forecast cache ready: hours=%d, cycle=%s, inference=%dms, fallback=%s",
            len(tw),
            cycle_iso,
            inf_ms,
            is_fallback,
        )
        return True, msg

    def get_health(self) -> HealthResponseDTO:
        with self._lock:
            age_min = (
                int((time.time() - self.last_updated_ts) // 60)
                if self.last_updated_ts > 0
                else 0
            )
            diagnostics: list[str] = []
            if self.temp_c is None:
                diagnostics.append(
                    "[CACHE_WARMING_UP] Descargando GFS e infiriendo pronóstico inicial en segundo plano."
                )
            if self.static_report is not None and not getattr(self.static_report, "ok", True):
                diagnostics.append(
                    f"[{getattr(self.static_report, 'code', 'STATIC_ERROR')}] "
                    f"{getattr(self.static_report, 'detail', '')}"
                )
            if self.runner.is_placeholder or self.runner.status_code in {
                "MODEL_REMOTE_AUTH_ERROR",
                "MODEL_REMOTE_UNREACHABLE",
                "MODEL_REMOTE_UNAVAILABLE",
            }:
                diagnostics.append(f"[{self.runner.status_code}] {self.runner.status_detail}")
            if self.is_fallback_cache:
                diagnostics.append(f"[{self.gfs_status_code}] {self.gfs_status_detail}")

            degraded = bool(diagnostics) or self.static.is_synthetic
            model_label = (
                self.runner.model_name
                if not self.runner.is_placeholder
                else f"{self.runner.model_name} (fallback-baseline)"
            )
            return HealthResponseDTO(
                status="degraded" if degraded else "ok",
                model_name=model_label,
                gfs_cycle_utc=self.gfs_cycle_utc or "unknown",
                inference_ms=self.inference_ms,
                total_refresh_ms=self.total_refresh_ms,
                last_updated_utc=self.last_updated_utc,
                cache_age_minutes=age_min,
                is_fallback_cache=self.is_fallback_cache,
                diagnostics=diagnostics,
            )

    def get_meta(self) -> GridMetaDTO:
        with self._lock:
            b = self.static.bounds
            return GridMetaDTO(
                rows=70,
                cols=35,
                cell_size_km=3,
                bounds=GridBoundsDTO(
                    north=b.north, south=b.south, west=b.west, east=b.east
                ),
                hours_available=len(self.timestamps_lima),
                timestamps_lima=list(self.timestamps_lima),
                dem=np.round(self.static.dem_north_up, 1).tolist(),
                landmarks=[
                    LandmarkDTO(
                        id=lm.id,
                        name=lm.name,
                        category=lm.category,  # type: ignore[arg-type]
                        lat=lm.lat,
                        lon=lm.lon,
                        elevation_m=lm.elevation_m,
                        row=lm.row,
                        col=lm.col,
                    )
                    for lm in self.static.landmarks
                ],
            )

    def get_grid_snapshot(self, hour_index: int, layer: LayerKey) -> GridSnapshotDTO:
        with self._lock:
            if self.temp_c is None:
                raise RuntimeError("Forecast cache is not initialized.")
            h = int(np.clip(hour_index, 0, len(self.timestamps_lima) - 1))
            layer_map: dict[LayerKey, np.ndarray] = {
                "temp": self.temp_c,
                "risk": self.risk_score,  # type: ignore[dict-item]
                "wind": self.wind_kmh,    # type: ignore[dict-item]
                "rh": self.rh_pct,        # type: ignore[dict-item]
            }
            arr = layer_map[layer][h]
            coarse = self.gfs_coarse_layers[layer][h]
            unit, _, _ = LAYER_META[layer]
            return GridSnapshotDTO(
                hour_index=h,
                timestamp_lima=self.timestamps_lima[h],
                layer=layer,
                unit=unit,
                min_val=round(float(arr.min()), 1),
                max_val=round(float(arr.max()), 1),
                values=np.round(arr, 1).tolist(),
                gfs_coarse_bounds=self._gfs_coarse_bounds,
                gfs_coarse_values=np.round(coarse, 1).tolist(),
            )

    def get_point_forecast(
        self,
        row: int | None = None,
        col: int | None = None,
        lat: float | None = None,
        lon: float | None = None,
        hour_index: int = 0,
    ) -> PointForecastDTO:
        with self._lock:
            if self.temp_c is None:
                raise RuntimeError("Forecast cache is not initialized.")

            if row is not None and col is not None:
                r = int(np.clip(row, 0, self.static.rows - 1))
                c = int(np.clip(col, 0, self.static.cols - 1))
            elif lat is not None and lon is not None:
                r, c = self.static.latlon_to_rowcol_north_up(lat, lon)
            else:
                # Default to Huaraz
                r, c = self.static.landmarks[0].row, self.static.landmarks[0].col

            p_lat, p_lon = self.static.rowcol_north_up_to_latlon(r, c)
            elev = float(self.static.dem_north_up[r, c])
            nearest = self.static.nearest_landmark_name(p_lat, p_lon)
            h_curr = int(np.clip(hour_index, 0, len(self.timestamps_lima) - 1))

            hourly: list[HourlyPointStatDTO] = []
            for h in range(len(self.timestamps_lima)):
                hourly.append(
                    HourlyPointStatDTO(
                        hour_index=h,
                        timestamp_lima=self.timestamps_lima_short[h],
                        temp_c=round(float(self.temp_c[h, r, c]), 1),
                        gfs_temp_c=round(float(self.gfs_interp_temp_c[h, r, c]), 1),  # type: ignore[index]
                        rh_pct=round(float(self.rh_pct[h, r, c]), 1),  # type: ignore[index]
                        wind_kmh=round(float(self.wind_kmh[h, r, c]), 1),  # type: ignore[index]
                        wind_dir_deg=round(float(self.wind_dir[h, r, c]), 0),  # type: ignore[index]
                        feels_like_c=round(float(self.feels_like[h, r, c]), 1),  # type: ignore[index]
                        risk_score=round(float(self.risk_score[h, r, c]), 1),  # type: ignore[index]
                    )
                )

            delta_gfs = round(
                hourly[h_curr].temp_c - hourly[h_curr].gfs_temp_c, 1
            )
            overall_risk, alerts = build_point_alerts(hourly, elev)

            return PointForecastDTO(
                row=r,
                col=c,
                lat=round(p_lat, 4),
                lon=round(p_lon, 4),
                elevation_m=round(elev, 1),
                nearest_landmark=nearest,
                current_hour_index=h_curr,
                delta_vs_gfs_c=delta_gfs,
                overall_risk=overall_risk,
                alerts=alerts,
                hourly=hourly,
            )
