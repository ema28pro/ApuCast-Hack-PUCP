"""Backend configuration loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

API_DIR = Path(__file__).resolve().parent
BACKEND_DIR = API_DIR.parent
APP_DIR = BACKEND_DIR.parent
REPO_ROOT = APP_DIR.parent


def _parse_csv(value: str) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or ["*"]


def _normalize_url(value: str) -> str:
    url = value.strip().rstrip("/")
    if url and not url.startswith(("http://", "https://")):
        scheme = "http" if url.startswith(("localhost", "127.0.0.1")) else "https"
        url = f"{scheme}://{url}"
    return url


@dataclass(frozen=True)
class Settings:
    # Model & static paths
    static_npz_path: Path = Path(
        os.getenv("APUCAST_STATIC_PATH", str(REPO_ROOT / "data" / "static.npz"))
    )
    model_path: Path = Path(
        os.getenv("APUCAST_MODEL_PATH", str(REPO_ROOT / "models" / "production"))
    )
    model_name: str = os.getenv("APUCAST_MODEL_NAME", "ApuCast-3km")
    v11_max_seeds: int = int(os.getenv("APUCAST_V11_MAX_SEEDS", "1"))
    # Container 1 -> Container 2 remote inference (Render 2-container split)
    model_service_url: str = _normalize_url(os.getenv("APUCAST_MODEL_SERVICE_URL", ""))
    model_service_token: str = os.getenv("APUCAST_MODEL_TOKEN", "")
    model_service_timeout_s: float = float(
        os.getenv("APUCAST_MODEL_TIMEOUT_S", "180.0")
    )

    # Cache & GFS refresh
    cache_dir: Path = Path(
        os.getenv("APUCAST_CACHE_DIR", str(API_DIR / "cache"))
    )
    forecast_hours: int = int(os.getenv("APUCAST_FORECAST_HOURS", "48"))
    refresh_interval_hours: float = float(
        os.getenv("APUCAST_REFRESH_HOURS", "6.0")
    )
    enable_live_gfs: bool = (
        os.getenv("APUCAST_ENABLE_LIVE_GFS", "true").lower() in {"1", "true", "yes"}
    )

    # Server & CORS
    cors_origins: list[str] = field(
        default_factory=lambda: _parse_csv(os.getenv("APUCAST_CORS_ORIGINS", "*"))
    )
    refresh_token: str = os.getenv("APUCAST_REFRESH_TOKEN", "")
    port: int = int(os.getenv("PORT", "7860"))


settings = Settings()
