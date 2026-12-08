"""Pluggable model runner supporting ONNX Runtime (.onnx), TorchScript (.pt), and a local dev fallback."""
from __future__ import annotations

import io
import logging
import sys
import time
from pathlib import Path

import numpy as np
import requests

from ..config import APP_DIR
from .static_grid import StaticGrid

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from gfs_forecast import LATS as GFS_LATS, LONS as GFS_LONS  # noqa: E402

logger = logging.getLogger("apucast.model")


def _smooth_2d(arr: np.ndarray, k: int = 9) -> np.ndarray:
    p = k // 2
    padded = np.pad(arr, p, mode="edge")
    out = np.zeros_like(arr, dtype=np.float32)
    for di in range(k):
        for dj in range(k):
            out += padded[di : di + arr.shape[0], dj : dj + arr.shape[1]]
    return out / float(k * k)


def _bilinear_gfs_to_wrf(
    Xt: np.ndarray, wrf_lats_su: np.ndarray, wrf_lons: np.ndarray
) -> np.ndarray:
    """Bilinear interpolation: (N, 17, 13, 4) [row 0=north] -> (N, 70, 35, 4) [row 0=south]."""
    lat_g = GFS_LATS[::-1]  # south -> north
    Xs = Xt[:, ::-1]
    fi = np.interp(wrf_lats_su, lat_g, np.arange(len(lat_g)))
    fj = np.interp(wrf_lons, GFS_LONS, np.arange(len(GFS_LONS)))
    i0 = np.clip(np.floor(fi).astype(int), 0, len(lat_g) - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, len(GFS_LONS) - 2)
    di = (fi - i0)[None, :, None, None]
    dj = (fj - j0)[None, None, :, None]
    A = Xs[:, i0][:, :, j0]
    B = Xs[:, i0][:, :, j0 + 1]
    C = Xs[:, i0 + 1][:, :, j0]
    D = Xs[:, i0 + 1][:, :, j0 + 1]
    return ((A * (1 - dj) + B * dj) * (1 - di) + (C * (1 - dj) + D * dj) * di).astype(
        np.float32
    )


class ModelRunner:
    """Runs the Kaggle downscaling model over GFS inputs -> WRF 3 km maps `Y`."""

    def __init__(
        self,
        model_path: Path,
        model_name: str = "ApuCast-3km",
        v11_max_seeds: int = 1,
        model_service_url: str = "",
        model_service_token: str = "",
        model_service_timeout_s: float = 180.0,
    ) -> None:
        self.model_path = model_path
        self.model_name = model_name
        self.v11_max_seeds = v11_max_seeds
        self.model_service_url = model_service_url.rstrip("/")
        self.model_service_token = model_service_token
        self.model_service_timeout_s = model_service_timeout_s
        self.backend: str = "fallback"
        self.is_placeholder: bool = True
        self._ort_session = None
        self._torch_module = None
        self._v11_predictor = None
        self._v11_onnx_predictor = None
        self._load()

    def _load(self) -> None:
        # 0) Remote Container 2 (Render 2-container mode: zero torch, zero onnxruntime in Container 1)
        if self.model_service_url:
            self.backend = "remote_http"
            self.is_placeholder = False
            logger.info(
                "Configured remote model inference service at %s", self.model_service_url
            )
            return

        if not self.model_path.exists():
            logger.warning(
                "Model weights not found at %s. Running in fallback mode until final weights are added.",
                self.model_path,
            )
            self.backend = "fallback"
            self.is_placeholder = True
            return

        # 1) Directory with v11_onnx_meta.json (zero-PyTorch ONNX Runtime micro-batched)
        if self.model_path.is_dir():
            if (self.model_path / "v11_onnx_meta.json").exists():
                from .v11_onnx_runner import V11OnnxPredictor

                self._v11_onnx_predictor = V11OnnxPredictor(self.model_path)
                self.backend = "v11_onnx"
                self.is_placeholder = False
                return
            v11_files = sorted(self.model_path.glob("v11_seed*.pt"))
            if v11_files:
                from .v11_model import V11EnsemblePredictor

                self._v11_predictor = V11EnsemblePredictor(
                    v11_files, max_seeds=self.v11_max_seeds
                )
                self.backend = "v11_pytorch"
                self.is_placeholder = False
                return
            onnx_files = sorted(self.model_path.glob("*.onnx"))
            if onnx_files:
                self.model_path = onnx_files[0]

        suffix = self.model_path.suffix.lower()
        if suffix == ".onnx":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self._ort_session = ort.InferenceSession(
                str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self.backend = "onnx"
            self.is_placeholder = False
            logger.info("Loaded ONNX model from %s", self.model_path)
            return

        if suffix in {".pt", ".pth"}:
            if "v11" in self.model_path.name.lower():
                from .v11_model import V11EnsemblePredictor

                self._v11_predictor = V11EnsemblePredictor([self.model_path], max_seeds=1)
                self.backend = "v11_pytorch"
                self.is_placeholder = False
                return
            import torch

            try:
                self._torch_module = torch.jit.load(str(self.model_path), map_location="cpu")
                self._torch_module.eval()
                self.backend = "torchscript"
                self.is_placeholder = False
                logger.info("Loaded TorchScript model from %s", self.model_path)
                return
            except Exception as exc:
                logger.warning(
                    "Could not load %s as TorchScript (%s). Falling back until wired to model class.",
                    self.model_path,
                    exc,
                )

        self.backend = "fallback"
        self.is_placeholder = True

    def predict(
        self,
        Xw: np.ndarray,
        static: StaticGrid,
        X_raw: np.ndarray | None = None,
        times_raw: np.ndarray | None = None,
        target_times: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int]:
        """
        Parameters
        ----------
        Xw : np.ndarray (N, 3, 17, 13, 4) float32
            GFS windows [t-2, t-1, t] in physical units (RH %, T K, U m/s, V m/s), row 0 = north.
        static : StaticGrid
        X_raw, times_raw, target_times : optional full hourly GFS trajectory for 24h models (v11).

        Returns
        -------
        Y : np.ndarray (N, 70, 35, 4) float32
            WRF 3 km predictions in physical units, row 0 = south (Kaggle convention).
        inference_ms : int
        """
        t0 = time.perf_counter()

        if self.backend == "remote_http":
            return self._predict_remote(Xw, static, X_raw, times_raw, target_times)

        if (
            self.backend == "v11_onnx"
            and self._v11_onnx_predictor is not None
            and X_raw is not None
            and times_raw is not None
            and target_times is not None
        ):
            Y = self._v11_onnx_predictor.predict(X_raw, times_raw, target_times)
        elif (
            self.backend == "v11_pytorch"
            and self._v11_predictor is not None
            and X_raw is not None
            and times_raw is not None
            and target_times is not None
        ):
            Y = self._v11_predictor.predict(X_raw, times_raw, target_times)
        elif self.backend == "onnx" and self._ort_session is not None:
            input_names = [inp.name for inp in self._ort_session.get_inputs()]
            feeds = {input_names[0]: Xw.astype(np.float32)}
            if len(input_names) > 1:
                feeds[input_names[1]] = static.dem_south_up[None, ...].astype(np.float32)
            out = self._ort_session.run(None, feeds)[0]
            Y = np.asarray(out, dtype=np.float32)
        elif self.backend == "torchscript" and self._torch_module is not None:
            import torch

            with torch.no_grad():
                x_t = torch.from_numpy(Xw.astype(np.float32))
                dem_t = torch.from_numpy(static.dem_south_up.astype(np.float32))
                try:
                    out_t = self._torch_module(x_t, dem_t)
                except TypeError:
                    out_t = self._torch_module(x_t)
                Y = out_t.detach().cpu().numpy().astype(np.float32)
        else:
            Y = self._predict_fallback(Xw, static)

        elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000)))
        return Y, elapsed_ms

    def _predict_remote(
        self,
        Xw: np.ndarray,
        static: StaticGrid,
        X_raw: np.ndarray | None,
        times_raw: np.ndarray | None,
        target_times: np.ndarray | None,
    ) -> tuple[np.ndarray, int]:
        """Delegate inference to Container 2 (`apucast-model`) with cold-start retry support."""
        buf = io.BytesIO()
        arrays: dict[str, np.ndarray] = {"Xw": Xw.astype(np.float32)}
        if X_raw is not None:
            arrays["X_raw"] = X_raw.astype(np.float32)
        if times_raw is not None:
            arrays["times_raw"] = np.asarray(times_raw)
        if target_times is not None:
            arrays["target_times"] = np.asarray(target_times)
        np.savez_compressed(buf, **arrays)
        payload = buf.getvalue()

        headers = {"Content-Type": "application/octet-stream"}
        if self.model_service_token:
            headers["X-Model-Token"] = self.model_service_token

        url = f"{self.model_service_url}/predict"
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                t0 = time.perf_counter()
                resp = requests.post(
                    url,
                    data=payload,
                    headers=headers,
                    timeout=self.model_service_timeout_s,
                )
                resp.raise_for_status()
                with np.load(io.BytesIO(resp.content), allow_pickle=False) as out:
                    Y = out["Y"].astype(np.float32)
                    remote_ms = int(out["inference_ms"][0]) if "inference_ms" in out else int(
                        round((time.perf_counter() - t0) * 1000)
                    )
                return Y, max(1, remote_ms)
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Remote model call attempt %d/2 failed (%s); retrying...",
                    attempt + 1,
                    exc,
                )
                time.sleep(3.0)

        logger.error(
            "Remote model service %s unreachable (%s); falling back to baseline.",
            url,
            last_exc,
        )
        t0 = time.perf_counter()
        Y = self._predict_fallback(Xw, static)
        return Y, max(1, int(round((time.perf_counter() - t0) * 1000)))

    def _predict_fallback(self, Xw: np.ndarray, static: StaticGrid) -> np.ndarray:
        """Lapse-rate relief baseline used only when final model weights are not yet placed."""
        Xt = Xw[:, -1]  # (N, 17, 13, 4)
        Y = _bilinear_gfs_to_wrf(Xt, static.wrf_lats_south_up, static.wrf_lons)
        dem = static.dem_south_up
        dem_smooth = _smooth_2d(dem, k=9)
        delta_z = dem - dem_smooth
        # Temperature lapse rate (~6.5 °C / km)
        Y[..., 1] -= 0.0065 * delta_z
        # Subtle topographic wind & RH modulation
        Y[..., 0] = np.clip(Y[..., 0] + 0.004 * delta_z, 5.0, 100.0)
        ridge_factor = np.clip(1.0 + 0.00018 * delta_z, 0.7, 1.45)
        Y[..., 2] *= ridge_factor
        Y[..., 3] *= ridge_factor
        return Y
