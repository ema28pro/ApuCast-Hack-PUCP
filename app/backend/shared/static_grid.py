"""Static 3 km grid loader (`data/static.npz`), coordinate transforms, and Cordillera Blanca landmarks."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger("apucast.static")


@dataclass(frozen=True)
class StaticBounds:
    north: float
    south: float
    west: float
    east: float


@dataclass(frozen=True)
class StaticLandmark:
    id: str
    name: str
    category: str
    lat: float
    lon: float
    elevation_m: float
    row: int
    col: int

# Default approximate Cordillera Blanca WRF 3 km bounds (used only if data/static.npz is missing)
DEFAULT_SOUTH = -10.50
DEFAULT_NORTH = -8.40
DEFAULT_WEST = -78.20
DEFAULT_EAST = -77.00

RAW_LANDMARKS: list[dict] = [
    {"id": "huaraz", "name": "Huaraz", "category": "city", "lat": -9.5278, "lon": -77.5278, "elevation_m": 3052.0},
    {"id": "caraz", "name": "Caraz", "category": "city", "lat": -9.0469, "lon": -77.8108, "elevation_m": 2256.0},
    {"id": "yungay", "name": "Yungay", "category": "valley", "lat": -9.1394, "lon": -77.7450, "elevation_m": 2458.0},
    {"id": "carhuaz", "name": "Carhuaz", "category": "valley", "lat": -9.2819, "lon": -77.6447, "elevation_m": 2645.0},
    {"id": "laguna69", "name": "Laguna 69", "category": "lagoon", "lat": -9.0117, "lon": -77.6108, "elevation_m": 4604.0},
    {"id": "pastoruri", "name": "Nevado Pastoruri", "category": "mountain", "lat": -9.9389, "lon": -77.1931, "elevation_m": 5000.0},
    {"id": "chavin", "name": "Chavín de Huántar", "category": "valley", "lat": -9.5936, "lon": -77.1775, "elevation_m": 3180.0},
]


@dataclass
class StaticGrid:
    rows: int
    cols: int
    # Kaggle/WRF native orientation: row 0 = south
    dem_south_up: np.ndarray        # (70, 35) float32
    wrf_lats_south_up: np.ndarray   # (70,) float32 ascending
    wrf_lons: np.ndarray            # (35,) float32 ascending
    # API orientation: row 0 = north
    dem_north_up: np.ndarray        # (70, 35) float32
    lats_north_up: np.ndarray       # (70,) float32 descending
    bounds: StaticBounds
    landmarks: list[StaticLandmark]
    is_synthetic: bool

    def as_kaggle_static_dict(self) -> dict[str, np.ndarray]:
        return {
            "dem": self.dem_south_up,
            "wrf_lats": self.wrf_lats_south_up,
            "wrf_lons": self.wrf_lons,
        }

    def latlon_to_rowcol_north_up(self, lat: float, lon: float) -> tuple[int, int]:
        row = int(np.argmin(np.abs(self.lats_north_up - lat)))
        col = int(np.argmin(np.abs(self.wrf_lons - lon)))
        return int(np.clip(row, 0, self.rows - 1)), int(np.clip(col, 0, self.cols - 1))

    def rowcol_north_up_to_latlon(self, row: int, col: int) -> tuple[float, float]:
        r = int(np.clip(row, 0, self.rows - 1))
        c = int(np.clip(col, 0, self.cols - 1))
        return float(self.lats_north_up[r]), float(self.wrf_lons[c])

    def nearest_landmark_name(self, lat: float, lon: float) -> str:
        best_name = "Cordillera Blanca"
        best_dist = float("inf")
        for lm in self.landmarks:
            d = (lm.lat - lat) ** 2 + (lm.lon - lon) ** 2
            if d < best_dist:
                best_dist = d
                best_name = lm.name
        return best_name


def _build_synthetic_static() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fallback realistic elevation profile (coast west -> Cordillera Blanca peaks -> east valley)."""
    rows, cols = 70, 35
    lats_su = np.linspace(DEFAULT_SOUTH, DEFAULT_NORTH, rows, dtype=np.float32)
    lons = np.linspace(DEFAULT_WEST, DEFAULT_EAST, cols, dtype=np.float32)
    xx, yy = np.meshgrid(np.linspace(0.0, 1.0, cols), np.linspace(0.0, 1.0, rows))

    # West-to-east Andean ramp + Cordillera Negra + Callejón de Huaylas + Cordillera Blanca ridge
    base_ramp = 150.0 + 3400.0 * np.clip(xx * 1.15, 0.0, 1.0)
    cordillera_blanca = 2100.0 * np.exp(-((xx - 0.68) ** 2) / 0.018) * (
        0.85 + 0.15 * np.sin(yy * 14.0)
    )
    callejon_dip = -950.0 * np.exp(-((xx - 0.48) ** 2) / 0.008)
    dem = np.clip(base_ramp + cordillera_blanca + callejon_dip, 115.0, 5780.0).astype(
        np.float32
    )
    return dem, lats_su, lons


def load_static_grid(static_path: Path) -> StaticGrid:
    if static_path.exists():
        data = np.load(static_path)
        dem_su = data["dem"].astype(np.float32)
        lats_su = data["wrf_lats"].astype(np.float32)
        lons = data["wrf_lons"].astype(np.float32)
        # Ensure south-to-north order for lats_su
        if lats_su[0] > lats_su[-1]:
            lats_su = lats_su[::-1].copy()
            dem_su = dem_su[::-1, :].copy()
        is_synthetic = False
        logger.info("Loaded static grid from %s (shape=%s)", static_path, dem_su.shape)
    else:
        logger.warning(
            "static.npz not found at %s; using synthetic Cordillera Blanca DEM fallback.",
            static_path,
        )
        dem_su, lats_su, lons = _build_synthetic_static()
        is_synthetic = True

    rows, cols = dem_su.shape
    dem_nu = dem_su[::-1, :].copy()
    lats_nu = lats_su[::-1].copy()

    bounds = StaticBounds(
        north=round(float(lats_nu[0]), 5),
        south=round(float(lats_nu[-1]), 5),
        west=round(float(lons[0]), 5),
        east=round(float(lons[-1]), 5),
    )

    landmarks: list[StaticLandmark] = []
    for raw in RAW_LANDMARKS:
        row = int(np.argmin(np.abs(lats_nu - raw["lat"])))
        col = int(np.argmin(np.abs(lons - raw["lon"])))
        elev = float(dem_nu[row, col]) if not is_synthetic else float(raw["elevation_m"])
        landmarks.append(
            StaticLandmark(
                id=raw["id"],
                name=raw["name"],
                category=raw["category"],
                lat=round(float(raw["lat"]), 4),
                lon=round(float(raw["lon"]), 4),
                elevation_m=round(elev, 1),
                row=row,
                col=col,
            )
        )

    return StaticGrid(
        rows=rows,
        cols=cols,
        dem_south_up=dem_su,
        wrf_lats_south_up=lats_su,
        wrf_lons=lons,
        dem_north_up=dem_nu,
        lats_north_up=lats_nu,
        bounds=bounds,
        landmarks=landmarks,
        is_synthetic=is_synthetic,
    )
