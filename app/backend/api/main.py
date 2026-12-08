"""ApuCast FastAPI application — 3 km Andean weather downscaling API."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .schemas import (
    GridMetaDTO,
    GridSnapshotDTO,
    HealthResponseDTO,
    LayerKey,
    PointForecastDTO,
    RefreshResponseDTO,
)
from .services.forecast_cache import ForecastCache
from ..model.services.model_runner import ModelRunner
from ..shared.bootstrap import ensure_static_npz
from ..shared.static_grid import load_static_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("apucast.api")

_cache: ForecastCache | None = None


async def _periodic_refresh_loop(cache: ForecastCache, interval_hours: float) -> None:
    interval_sec = max(300.0, interval_hours * 3600.0)
    while True:
        await asyncio.sleep(interval_sec)
        logger.info("Internal clock triggered GFS + model refresh.")
        try:
            await asyncio.to_thread(cache.refresh, True)
        except Exception as exc:
            logger.exception("Scheduled refresh failed: %s", exc)


async def _initial_warmup(cache: ForecastCache) -> None:
    logger.info("Starting non-blocking background forecast warm-up...")
    try:
        await asyncio.to_thread(cache.refresh, False)
    except Exception as exc:
        logger.exception("Initial background warm-up failed: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _cache
    static_report = await asyncio.to_thread(ensure_static_npz, settings.static_npz_path)
    static = load_static_grid(settings.static_npz_path)
    runner = ModelRunner(
        settings.model_path,
        model_name=settings.model_name,
        v11_max_seeds=settings.v11_max_seeds,
        model_service_url=settings.model_service_url,
        model_service_token=settings.model_service_token,
        model_service_timeout_s=settings.model_service_timeout_s,
    )
    _cache = ForecastCache(
        settings=settings, static=static, runner=runner, static_report=static_report
    )

    # Non-blocking warm-up so Uvicorn binds the port and /health responds in <1s on Render Free
    warmup_task = asyncio.create_task(_initial_warmup(_cache))
    refresh_task = asyncio.create_task(
        _periodic_refresh_loop(_cache, settings.refresh_interval_hours)
    )
    try:
        yield
    finally:
        for task in (warmup_task, refresh_task):
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


app = FastAPI(
    title="ApuCast 3 km API",
    description=(
        "High-resolution (3 km) weather downscaling API for the Cordillera Blanca, Peru "
        "(Hackathon IA PUCP 2026 — Team ShadowBytes)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _require_cache() -> ForecastCache:
    if _cache is None:
        raise HTTPException(status_code=503, detail="Forecast cache is still warming up.")
    return _cache


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def root() -> dict[str, str]:
    return {
        "service": "ApuCast 3 km API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponseDTO)
def health() -> HealthResponseDTO:
    return _require_cache().get_health()


@app.get("/meta", response_model=GridMetaDTO)
def meta() -> GridMetaDTO:
    return _require_cache().get_meta()


@app.get("/grid", response_model=GridSnapshotDTO)
def grid(
    hour_index: int = Query(default=0, ge=0, le=71),
    layer: LayerKey = Query(default="temp"),
) -> GridSnapshotDTO:
    try:
        return _require_cache().get_grid_snapshot(hour_index=hour_index, layer=layer)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/point", response_model=PointForecastDTO)
def point(
    row: int | None = Query(default=None, ge=0, le=69),
    col: int | None = Query(default=None, ge=0, le=34),
    lat: float | None = Query(default=None),
    lon: float | None = Query(default=None),
    hour_index: int = Query(default=0, ge=0, le=71),
) -> PointForecastDTO:
    try:
        return _require_cache().get_point_forecast(
            row=row, col=col, lat=lat, lon=lon, hour_index=hour_index
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/refresh", response_model=RefreshResponseDTO)
async def refresh(
    x_refresh_token: str | None = Header(default=None),
) -> RefreshResponseDTO:
    if settings.refresh_token and x_refresh_token != settings.refresh_token:
        raise HTTPException(status_code=401, detail="Invalid refresh token.")
    cache = _require_cache()
    ok, msg = await asyncio.to_thread(cache.refresh, True)
    return RefreshResponseDTO(
        refreshed=ok,
        gfs_cycle_utc=cache.gfs_cycle_utc,
        inference_ms=cache.inference_ms,
        total_refresh_ms=cache.total_refresh_ms,
        last_updated_utc=cache.last_updated_utc,
        is_fallback_cache=cache.is_fallback_cache,
        message=msg,
    )
