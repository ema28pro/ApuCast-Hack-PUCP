"""Configuration for Container 2 (`apucast-model`: dedicated ONNX inference microservice)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
BACKEND_DIR = MODEL_DIR.parent
APP_DIR = BACKEND_DIR.parent
REPO_ROOT = APP_DIR.parent


@dataclass(frozen=True)
class ModelServiceSettings:
    static_npz_path: Path = Path(
        os.getenv("APUCAST_STATIC_PATH", str(REPO_ROOT / "data" / "static.npz"))
    )
    model_path: Path = Path(
        os.getenv("APUCAST_MODEL_PATH", str(REPO_ROOT / "models" / "v11_onnx"))
    )
    model_name: str = os.getenv("APUCAST_MODEL_NAME", "ApuCast-v11-3km")
    v11_max_seeds: int = int(os.getenv("APUCAST_V11_MAX_SEEDS", "1"))
    model_token: str = os.getenv("APUCAST_MODEL_TOKEN", "")
    port: int = int(os.getenv("PORT", "8001"))


settings = ModelServiceSettings()
