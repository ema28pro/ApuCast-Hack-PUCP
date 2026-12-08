"""Lightweight startup bootstrap: downloads ONLY static.npz (~10 KB) and/or model weights if missing.

Reads credentials strictly from environment variables (never hardcoded):
  - KAGGLE_API_TOKEN (Bearer KGAT_...) or KAGGLE_USERNAME + KAGGLE_KEY
  - APUCAST_STATIC_URL (optional direct URL fallback for static.npz)
  - APUCAST_WEIGHTS_URL (optional URL to a .zip or .onnx/.pt file for Container 2)
"""
from __future__ import annotations

import io
import logging
import os
import zipfile
from pathlib import Path

import requests

logger = logging.getLogger("apucast.bootstrap")

KAGGLE_COMPETITION = os.getenv("APUCAST_KAGGLE_COMPETITION", "hackathon-ia-pucp-2026")
KAGGLE_STATIC_URL = (
    f"https://www.kaggle.com/api/v1/competitions/data/download/{KAGGLE_COMPETITION}/static.npz"
)


def _save_npz_or_extract(content: bytes, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    # Kaggle sometimes returns a zip wrapper even for single-file downloads; handle both
    if content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            names = [n for n in zf.namelist() if n.endswith(".npz")]
            if names:
                target_path.write_bytes(zf.read(names[0]))
                return
    target_path.write_bytes(content)


def ensure_static_npz(static_path: Path) -> bool:
    """Ensure `data/static.npz` exists locally; download only that 10 KB file if missing."""
    if static_path.exists() and static_path.stat().st_size > 0:
        return True

    static_url = os.getenv("APUCAST_STATIC_URL", "").strip()
    if static_url:
        try:
            logger.info("Downloading static.npz from APUCAST_STATIC_URL...")
            resp = requests.get(static_url, timeout=30)
            resp.raise_for_status()
            _save_npz_or_extract(resp.content, static_path)
            logger.info("Downloaded static.npz (%d bytes)", static_path.stat().st_size)
            return True
        except Exception as exc:
            logger.warning("Failed downloading static.npz from APUCAST_STATIC_URL: %s", exc)

    kaggle_token = os.getenv("KAGGLE_API_TOKEN", "").strip()
    kaggle_user = os.getenv("KAGGLE_USERNAME", "").strip()
    kaggle_key = os.getenv("KAGGLE_KEY", "").strip()

    if kaggle_token or (kaggle_user and kaggle_key):
        try:
            headers = {"Authorization": f"Bearer {kaggle_token}"} if kaggle_token else {}
            auth = None if kaggle_token else (kaggle_user, kaggle_key)
            logger.info("Downloading static.npz (~10 KB) from Kaggle API...")
            resp = requests.get(KAGGLE_STATIC_URL, headers=headers, auth=auth, timeout=30)
            resp.raise_for_status()
            _save_npz_or_extract(resp.content, static_path)
            logger.info("Downloaded static.npz from Kaggle (%d bytes)", static_path.stat().st_size)
            return True
        except Exception as exc:
            logger.warning("Failed downloading static.npz from Kaggle API: %s", exc)

    return False


def ensure_model_weights(model_path: Path) -> bool:
    """Ensure model weights exist at `model_path`; download from APUCAST_WEIGHTS_URL if missing."""
    if model_path.exists():
        if model_path.is_file() and model_path.stat().st_size > 0:
            return True
        if model_path.is_dir() and (
            (model_path / "v11_onnx_meta.json").exists()
            or any(model_path.glob("*.onnx"))
            or any(model_path.glob("*.pt"))
        ):
            return True

    weights_url = os.getenv("APUCAST_WEIGHTS_URL", "").strip()
    if not weights_url:
        return False

    try:
        logger.info("Downloading model weights from APUCAST_WEIGHTS_URL...")
        resp = requests.get(weights_url, timeout=180)
        resp.raise_for_status()
        content = resp.content
        if content[:2] == b"PK" and not model_path.suffix:
            model_path.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                zf.extractall(model_path)
            logger.info("Extracted weights bundle into %s", model_path)
        else:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            model_path.write_bytes(content)
            logger.info("Downloaded weights file to %s (%d bytes)", model_path, len(content))
        return True
    except Exception as exc:
        logger.warning("Failed downloading weights from APUCAST_WEIGHTS_URL: %s", exc)
        return False
