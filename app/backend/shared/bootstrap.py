"""Lightweight startup bootstrap with explicit diagnostic reports.

Downloads ONLY `static.npz` (~10 KB) and/or model weights if missing.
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
from dataclasses import dataclass
from pathlib import Path

import requests

logger = logging.getLogger("apucast.bootstrap")

KAGGLE_COMPETITION = os.getenv("APUCAST_KAGGLE_COMPETITION", "hackathon-ia-pucp-2026")
KAGGLE_STATIC_URL = (
    f"https://www.kaggle.com/api/v1/competitions/data/download/{KAGGLE_COMPETITION}/static.npz"
)


@dataclass(frozen=True)
class BootstrapReport:
    ok: bool
    code: str
    detail: str


def _save_npz_or_extract(content: bytes, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            names = [n for n in zf.namelist() if n.endswith(".npz")]
            if names:
                target_path.write_bytes(zf.read(names[0]))
                return
    target_path.write_bytes(content)


def ensure_static_npz(static_path: Path) -> BootstrapReport:
    """Ensure `data/static.npz` exists locally; download only that ~10 KB file if missing."""
    if static_path.exists() and static_path.stat().st_size > 0:
        return BootstrapReport(
            ok=True,
            code="STATIC_LOCAL_OK",
            detail=f"static.npz cargado localmente desde '{static_path}'.",
        )

    errors: list[tuple[str, str]] = []

    static_url = os.getenv("APUCAST_STATIC_URL", "").strip()
    if static_url:
        try:
            logger.info("Downloading static.npz from APUCAST_STATIC_URL...")
            resp = requests.get(static_url, timeout=30)
            if resp.status_code in (401, 403):
                errors.append(
                    ("STATIC_URL_AUTH_ERROR", f"APUCAST_STATIC_URL rechazó acceso (HTTP {resp.status_code}).")
                )
            elif resp.status_code == 404:
                errors.append(
                    ("STATIC_URL_NOT_FOUND", "APUCAST_STATIC_URL devolvió 404 (archivo no encontrado).")
                )
            else:
                resp.raise_for_status()
                _save_npz_or_extract(resp.content, static_path)
                return BootstrapReport(
                    ok=True,
                    code="STATIC_URL_OK",
                    detail=f"static.npz descargado desde APUCAST_STATIC_URL ({static_path.stat().st_size} bytes).",
                )
        except Exception as exc:
            errors.append(
                ("STATIC_URL_ERROR", f"Error descargando static.npz desde APUCAST_STATIC_URL: {exc}")
            )

    kaggle_token = os.getenv("KAGGLE_API_TOKEN", "").strip()
    kaggle_user = os.getenv("KAGGLE_USERNAME", "").strip()
    kaggle_key = os.getenv("KAGGLE_KEY", "").strip()

    if kaggle_token or (kaggle_user and kaggle_key):
        try:
            headers = {"Authorization": f"Bearer {kaggle_token}"} if kaggle_token else {}
            auth = None if kaggle_token else (kaggle_user, kaggle_key)
            logger.info("Downloading static.npz (~10 KB) from Kaggle API...")
            resp = requests.get(KAGGLE_STATIC_URL, headers=headers, auth=auth, timeout=30)
            if resp.status_code == 401:
                errors.append(
                    (
                        "KAGGLE_TOKEN_INVALID_OR_EXPIRED",
                        "La key/token de Kaggle (KAGGLE_API_TOKEN) es inválida o venció (HTTP 401).",
                    )
                )
            elif resp.status_code == 403:
                errors.append(
                    (
                        "KAGGLE_FORBIDDEN_RULES",
                        f"Kaggle devolvió HTTP 403: token sin permisos o falta aceptar las reglas de '{KAGGLE_COMPETITION}'.",
                    )
                )
            elif resp.status_code == 404:
                errors.append(
                    (
                        "KAGGLE_FILE_NOT_FOUND",
                        f"static.npz no encontrado en la competencia '{KAGGLE_COMPETITION}' (HTTP 404).",
                    )
                )
            else:
                resp.raise_for_status()
                _save_npz_or_extract(resp.content, static_path)
                return BootstrapReport(
                    ok=True,
                    code="STATIC_KAGGLE_OK",
                    detail=f"static.npz descargado desde Kaggle ({static_path.stat().st_size} bytes).",
                )
        except Exception as exc:
            errors.append(
                ("KAGGLE_NETWORK_ERROR", f"Error de red al descargar static.npz desde Kaggle: {exc}")
            )

    if errors:
        code, detail = errors[-1]
        logger.error("[%s] %s", code, detail)
        return BootstrapReport(ok=False, code=code, detail=detail)

    msg = (
        f"No se encontró '{static_path}' en disco y no se configuró KAGGLE_API_TOKEN "
        "ni APUCAST_STATIC_URL para descargarlo."
    )
    logger.warning("[STATIC_MISSING_NO_CREDENTIALS] %s", msg)
    return BootstrapReport(ok=False, code="STATIC_MISSING_NO_CREDENTIALS", detail=msg)


def ensure_model_weights(model_path: Path) -> BootstrapReport:
    """Ensure model weights exist at `model_path`; download from APUCAST_WEIGHTS_URL if missing."""
    if model_path.exists():
        if model_path.is_file() and model_path.stat().st_size > 0:
            return BootstrapReport(
                ok=True,
                code="WEIGHTS_LOCAL_OK",
                detail=f"Archivo de pesos encontrado localmente en '{model_path}'.",
            )
        if model_path.is_dir() and (
            (model_path / "model_meta.json").exists()
            or any(model_path.glob("*.onnx"))
            or any(model_path.glob("*.pt"))
        ):
            return BootstrapReport(
                ok=True,
                code="WEIGHTS_LOCAL_OK",
                detail=f"Pesos encontrados localmente en '{model_path}'.",
            )

    weights_url = os.getenv("APUCAST_WEIGHTS_URL", "").strip()
    if not weights_url:
        return BootstrapReport(
            ok=False,
            code="WEIGHTS_MISSING_NO_URL",
            detail=f"No se encontraron pesos en '{model_path}' y no se configuró APUCAST_WEIGHTS_URL.",
        )

    try:
        logger.info("Downloading model weights from APUCAST_WEIGHTS_URL...")
        resp = requests.get(weights_url, timeout=180)
        if resp.status_code in (401, 403, 404):
            detail = f"APUCAST_WEIGHTS_URL falló con HTTP {resp.status_code} (link privado, vencido o inexistente)."
            logger.error("[WEIGHTS_URL_HTTP_ERROR] %s", detail)
            return BootstrapReport(ok=False, code="WEIGHTS_URL_HTTP_ERROR", detail=detail)
        resp.raise_for_status()
        content = resp.content
        if content[:2] == b"PK" and not model_path.suffix:
            model_path.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                zf.extractall(model_path)
            return BootstrapReport(
                ok=True,
                code="WEIGHTS_DOWNLOADED_ZIP",
                detail=f"Bundle de pesos descargado y extraído en '{model_path}'.",
            )
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_bytes(content)
        return BootstrapReport(
            ok=True,
            code="WEIGHTS_DOWNLOADED_FILE",
            detail=f"Archivo de pesos descargado en '{model_path}' ({len(content)} bytes).",
        )
    except Exception as exc:
        detail = f"Error descargando pesos desde APUCAST_WEIGHTS_URL: {exc}"
        logger.error("[WEIGHTS_DOWNLOAD_ERROR] %s", detail)
        return BootstrapReport(ok=False, code="WEIGHTS_DOWNLOAD_ERROR", detail=detail)
