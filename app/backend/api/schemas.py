"""Pydantic DTOs matching the exact TypeScript contract in the frontend (`src/types/api.ts`)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

LayerKey = Literal["temp", "risk", "wind", "rh"]
RiskLevel = Literal["low", "moderate", "high", "extreme"]
LandmarkCategory = Literal["city", "valley", "mountain", "lagoon"]
AlertType = Literal["frost", "wind", "fog", "heat", "safe"]


class GridBoundsDTO(BaseModel):
    north: float
    south: float
    west: float
    east: float


class LandmarkDTO(BaseModel):
    id: str
    name: str
    category: LandmarkCategory
    lat: float
    lon: float
    elevation_m: float
    row: int = Field(ge=0, le=69)
    col: int = Field(ge=0, le=34)


class HealthResponseDTO(BaseModel):
    status: Literal["ok", "degraded"]
    model_name: str
    gfs_cycle_utc: str
    inference_ms: int
    total_refresh_ms: int = 0
    last_updated_utc: str = ""
    cache_age_minutes: int
    is_fallback_cache: bool
    diagnostics: list[str] = Field(default_factory=list)


class GridMetaDTO(BaseModel):
    rows: Literal[70] = 70
    cols: Literal[35] = 35
    cell_size_km: Literal[3] = 3
    bounds: GridBoundsDTO
    hours_available: int
    timestamps_lima: list[str]
    dem: list[list[float]]  # [70][35], row 0 = north
    landmarks: list[LandmarkDTO]


class GridSnapshotDTO(BaseModel):
    hour_index: int
    timestamp_lima: str
    layer: LayerKey
    unit: str
    min_val: float
    max_val: float
    values: list[list[float]]  # [70][35], row 0 = north
    gfs_coarse_bounds: GridBoundsDTO
    gfs_coarse_values: list[list[float]]  # row 0 = north


class HourlyPointStatDTO(BaseModel):
    hour_index: int
    timestamp_lima: str
    temp_c: float
    gfs_temp_c: float
    rh_pct: float
    wind_kmh: float
    wind_dir_deg: float
    feels_like_c: float
    risk_score: float


class AlertItemDTO(BaseModel):
    type: AlertType
    level: RiskLevel
    title: str
    detail: str
    action: str


class PointForecastDTO(BaseModel):
    row: int = Field(ge=0, le=69)
    col: int = Field(ge=0, le=34)
    lat: float
    lon: float
    elevation_m: float
    nearest_landmark: str
    current_hour_index: int
    delta_vs_gfs_c: float
    overall_risk: RiskLevel
    alerts: list[AlertItemDTO]
    hourly: list[HourlyPointStatDTO]


class RefreshResponseDTO(BaseModel):
    refreshed: bool
    gfs_cycle_utc: str
    inference_ms: int
    total_refresh_ms: int = 0
    last_updated_utc: str = ""
    is_fallback_cache: bool
    message: str
