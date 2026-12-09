"""Pluggable model runner supporting ONNX Runtime (.onnx), TorchScript (.pt), and a local dev fallback."""
from __future__ import annotations

import io
import logging
import time
from pathlib import Path

import numpy as np
import requests

from ...shared.interpolation import bilinear_gfs_to_wrf, smooth_2d
from ...shared.static_grid import StaticGrid

logger = logging.getLogger("apucast.model")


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
        self.status_code: str = "MODEL_UNINITIALIZED"
        self.status_detail: str = ""
        self._ort_session = None
        self._torch_module = None
        self._onnx_bundle = None
        self._load()

    def _set_status(self, code: str, detail: str, is_error: bool = False) -> None:
        self.status_code = code
        self.status_detail = detail
        if is_error:
            logger.error("[%s] %s", code, detail)
        else:
            logger.info("[%s] %s", code, detail)

    def _load(self) -> None:
        # 0) Remote Container 2 (Render 2-container mode: zero torch, zero onnxruntime in Container 1)
        if self.model_service_url:
            self.backend = "remote_http"
            self.is_placeholder = False
            self._set_status(
                "MODEL_REMOTE_CONFIGURED",
                f"Inferencia delegada al Contenedor 2 en '{self.model_service_url}'.",
            )
            return

        if not self.model_path.exists():
            self.backend = "fallback"
            self.is_placeholder = True
            self._set_status(
                "MODEL_PATH_NOT_FOUND",
                f"No se encontró la carpeta o archivo de pesos en '{self.model_path}'.",
                is_error=True,
            )
            return

        # 1) Production ONNX bundle directory (`models/production/model_meta.json`, zero PyTorch)
        if self.model_path.is_dir():
            meta_file = self.model_path / "model_meta.json"
            if meta_file.exists():
                try:
                    from .onnx_runner import OnnxBundlePredictor

                    self._onnx_bundle = OnnxBundlePredictor(self.model_path)
                    self.backend = "onnx_production"
                    self.is_placeholder = False
                    self._set_status(
                        "MODEL_ONNX_BUNDLE_OK",
                        f"Bundle ONNX cargado desde '{self.model_path}' (arch={self._onnx_bundle.architecture}, mode={self._onnx_bundle.input_mode}).",
                    )
                    return
                except FileNotFoundError as exc:
                    self.backend = "fallback"
                    self.is_placeholder = True
                    self._set_status("MODEL_META_MISSING_WEIGHTS", str(exc), is_error=True)
                    return
                except Exception as exc:
                    self.backend = "fallback"
                    self.is_placeholder = True
                    self._set_status(
                        "MODEL_META_LOAD_ERROR",
                        f"Error leyendo model_meta.json o cargando ONNX en '{self.model_path}': {exc}",
                        is_error=True,
                    )
                    return

            onnx_files = sorted(self.model_path.glob("*.onnx"))
            pt_files = sorted(self.model_path.glob("*.pt")) + sorted(self.model_path.glob("*.pth"))

            if len(onnx_files) > 1:
                names = [p.name for p in onnx_files]
                self.backend = "fallback"
                self.is_placeholder = True
                self._set_status(
                    "MODEL_AMBIGUOUS_MULTIPLE_ONNX",
                    f"Se encontraron {len(onnx_files)} archivos .onnx ({names}) en '{self.model_path}' sin model_meta.json que indique cómo combinarlos o cuál usar.",
                    is_error=True,
                )
                return
            if len(onnx_files) == 1:
                self.model_path = onnx_files[0]
            elif len(pt_files) > 1:
                names = [p.name for p in pt_files]
                self.backend = "fallback"
                self.is_placeholder = True
                self._set_status(
                    "MODEL_AMBIGUOUS_MULTIPLE_PT",
                    f"Se encontraron {len(pt_files)} archivos .pt ({names}) en '{self.model_path}'. Ejecuta optimize_to_onnx.py para generar models/production/.",
                    is_error=True,
                )
                return
            elif len(pt_files) == 1:
                self.model_path = pt_files[0]
            else:
                self.backend = "fallback"
                self.is_placeholder = True
                self._set_status(
                    "MODEL_DIR_EMPTY",
                    f"La carpeta '{self.model_path}' está vacía: no contiene model_meta.json ni archivos .onnx/.pt.",
                    is_error=True,
                )
                return

        suffix = self.model_path.suffix.lower()
        if suffix == ".onnx":
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.enable_cpu_mem_arena = False
                self._ort_session = ort.InferenceSession(
                    str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self.backend = "onnx"
                self.is_placeholder = False
                self._set_status(
                    "MODEL_ONNX_SINGLE_OK",
                    f"Modelo ONNX único cargado desde '{self.model_path}'.",
                )
                return
            except Exception as exc:
                self.backend = "fallback"
                self.is_placeholder = True
                self._set_status(
                    "MODEL_ONNX_LOAD_ERROR",
                    f"Error cargando archivo ONNX '{self.model_path}': {exc}",
                    is_error=True,
                )
                return

        if suffix in {".pt", ".pth"}:
            try:
                import torch

                self._torch_module = torch.jit.load(str(self.model_path), map_location="cpu")
                self._torch_module.eval()
                self.backend = "torchscript"
                self.is_placeholder = False
                self._set_status(
                    "MODEL_TORCHSCRIPT_OK",
                    f"Modelo TorchScript cargado desde '{self.model_path}'.",
                )
                return
            except ModuleNotFoundError:
                self.backend = "fallback"
                self.is_placeholder = True
                self._set_status(
                    "MODEL_PYTORCH_NOT_INSTALLED",
                    f"Se encontró '{self.model_path}' (.pt) pero PyTorch no está instalado en este contenedor. Exporta a ONNX con optimize_to_onnx.py.",
                    is_error=True,
                )
                return
            except Exception as exc:
                self.backend = "fallback"
                self.is_placeholder = True
                self._set_status(
                    "MODEL_TORCHSCRIPT_LOAD_ERROR",
                    f"No se pudo cargar '{self.model_path}' como TorchScript ({exc}). Exporta a ONNX con optimize_to_onnx.py.",
                    is_error=True,
                )
                return

        self.backend = "fallback"
        self.is_placeholder = True
        self._set_status(
            "MODEL_UNSUPPORTED_FORMAT",
            f"Formato de modelo no soportado en '{self.model_path}' (usa .onnx o carpeta con model_meta.json).",
            is_error=True,
        )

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

        if self.backend == "onnx_production" and self._onnx_bundle is not None:
            Y = self._onnx_bundle.predict(
                Xw=Xw,
                dem_south_up=static.dem_south_up,
                X_raw=X_raw,
                times_raw=times_raw,
                target_times=target_times,
                wrf_lats_south_up=static.wrf_lats_south_up,
                wrf_lons=static.wrf_lons,
            )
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
                if resp.status_code == 401:
                    self._set_status(
                        "MODEL_REMOTE_AUTH_ERROR",
                        "Contenedor 2 rechazó /predict (HTTP 401): verifica que APUCAST_MODEL_TOKEN sea idéntico en apucast-api y apucast-model.",
                        is_error=True,
                    )
                    break
                if resp.status_code == 503:
                    self._set_status(
                        "MODEL_REMOTE_UNAVAILABLE",
                        f"Contenedor 2 devolvió HTTP 503 (aún arrancando o sin pesos): {resp.text[:200]}",
                        is_error=True,
                    )
                    time.sleep(4.0)
                    continue
                resp.raise_for_status()
                with np.load(io.BytesIO(resp.content), allow_pickle=False) as out:
                    Y = out["Y"].astype(np.float32)
                    remote_ms = int(out["inference_ms"][0]) if "inference_ms" in out else int(
                        round((time.perf_counter() - t0) * 1000)
                    )
                self._set_status(
                    "MODEL_REMOTE_OK",
                    f"Inferencia remota exitosa desde '{self.model_service_url}' ({remote_ms} ms).",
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

        if self.status_code != "MODEL_REMOTE_AUTH_ERROR":
            self._set_status(
                "MODEL_REMOTE_UNREACHABLE",
                f"No se pudo conectar al Contenedor 2 ({url}): {last_exc}. Usando baseline local.",
                is_error=True,
            )
        t0 = time.perf_counter()
        Y = self._predict_fallback(Xw, static)
        return Y, max(1, int(round((time.perf_counter() - t0) * 1000)))

    def _predict_fallback(self, Xw: np.ndarray, static: StaticGrid) -> np.ndarray:
        """Lapse-rate relief baseline used only when final model weights are not yet placed."""
        Xt = Xw[:, -1]  # (N, 17, 13, 4)
        Y = bilinear_gfs_to_wrf(Xt, static.wrf_lats_south_up, static.wrf_lons)
        dem = static.dem_south_up
        dem_smooth = smooth_2d(dem, k=9)
        delta_z = dem - dem_smooth
        # Temperature lapse rate (~6.5 °C / km)
        Y[..., 1] -= 0.0065 * delta_z
        # Subtle topographic wind & RH modulation
        Y[..., 0] = np.clip(Y[..., 0] + 0.004 * delta_z, 5.0, 100.0)
        ridge_factor = np.clip(1.0 + 0.00018 * delta_z, 0.7, 1.45)
        Y[..., 2] *= ridge_factor
        Y[..., 3] *= ridge_factor
        return Y
