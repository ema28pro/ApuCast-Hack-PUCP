"""Container 2 (apucast-model): Dedicated Render Free inference microservice (ONNX Runtime, zero PyTorch).

Designed to sleep peacefully between 6-hour GFS cycles and wake up only when Container 1
(`apucast-api`) sends `POST /predict` in the background.
"""
from __future__ import annotations

import gc
import io
import logging
import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request, Response

from .config import settings
from .services.model_runner import ModelRunner
from ..shared.bootstrap import BootstrapReport, ensure_model_weights, ensure_static_npz
from ..shared.static_grid import StaticGrid, load_static_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("apucast.model_service")

_static: StaticGrid | None = None
_runner: ModelRunner | None = None
_static_report: BootstrapReport | None = None
_weights_report: BootstrapReport | None = None
_last_inference_ms: int | None = None
_last_predict_utc: str | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _static, _runner, _static_report, _weights_report
    _static_report = ensure_static_npz(settings.static_npz_path)
    _weights_report = ensure_model_weights(settings.model_path)
    _static = load_static_grid(settings.static_npz_path)
    # Never delegate recursively to a remote URL inside Container 2
    _runner = ModelRunner(
        model_path=settings.model_path,
        model_name=settings.model_name,
        v11_max_seeds=settings.v11_max_seeds,
        model_service_url="",
    )
    logger.info(
        "Model service ready: backend=%s, status_code=%s, detail=%s",
        _runner.backend,
        _runner.status_code,
        _runner.status_detail,
    )
    yield


app = FastAPI(
    title="ApuCast Model Inference Service (Container 2)",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    if _runner is None or _static is None:
        raise HTTPException(status_code=503, detail="Model service warming up.")

    diagnostics: list[str] = []
    if _static_report and not _static_report.ok:
        diagnostics.append(f"[{_static_report.code}] {_static_report.detail}")
    if _weights_report and not _weights_report.ok and _runner.is_placeholder:
        diagnostics.append(f"[{_weights_report.code}] {_weights_report.detail}")
    if _runner.is_placeholder:
        diagnostics.append(f"[{_runner.status_code}] {_runner.status_detail}")

    return {
        "status": "degraded" if (_runner.is_placeholder or _static.is_synthetic) else "ok",
        "backend": _runner.backend,
        "model_name": _runner.model_name,
        "is_placeholder": _runner.is_placeholder,
        "model_status_code": _runner.status_code,
        "model_status_detail": _runner.status_detail,
        "static_status_code": _static_report.code if _static_report else "UNKNOWN",
        "last_inference_ms": _last_inference_ms,
        "last_predict_utc": _last_predict_utc,
        "diagnostics": diagnostics,
    }


@app.post("/predict")
async def predict(
    request: Request,
    x_model_token: str | None = Header(default=None),
) -> Response:
    expected_token = os.getenv("APUCAST_MODEL_TOKEN", "")
    if expected_token and x_model_token != expected_token:
        raise HTTPException(status_code=401, detail="Invalid model service token.")
    if _runner is None or _static is None:
        raise HTTPException(status_code=503, detail="Model service not ready.")

    raw_bytes = await request.body()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty payload.")

    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as payload:
        Xw = payload["Xw"].astype(np.float32)
        X_raw = payload["X_raw"].astype(np.float32) if "X_raw" in payload else None
        times_raw = payload["times_raw"] if "times_raw" in payload else None
        target_times = payload["target_times"] if "target_times" in payload else None

    global _last_inference_ms, _last_predict_utc
    from datetime import datetime, timezone

    Y, inf_ms = _runner.predict(
        Xw=Xw,
        static=_static,
        X_raw=X_raw,
        times_raw=times_raw,
        target_times=target_times,
    )
    _last_inference_ms = inf_ms
    _last_predict_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    buf = io.BytesIO()
    np.savez_compressed(buf, Y=Y.astype(np.float16), inference_ms=np.array([inf_ms], dtype=np.int32))
    del Y, Xw, X_raw
    gc.collect()

    return Response(
        content=buf.getvalue(),
        media_type="application/octet-stream",
        headers={
            "X-Inference-Ms": str(inf_ms),
            "X-Model-Backend": _runner.backend,
        },
    )
