"""Zero-PyTorch generic ONNX Runtime runner for ApuCast production bundles (`models/production/`).

Supports both input paradigms automatically via `model_meta.json`:
  - `input_mode == "daily_24h"`: 24-hour UTC trajectory models (1-day micro-batching + gc.collect())
  - `input_mode == "window_3h"`: 3-hour sliding window models (4-hour micro-batching + gc.collect())

Designed for 512 MB RAM environments (Render Free):
  - Imports ONLY numpy + onnxruntime (zero PyTorch).
  - Loads 1 ONNX session at a time with `enable_cpu_mem_arena=False` and `gc.collect()`
    between passes to keep peak RAM under ~220 MB.
"""
from __future__ import annotations

import gc
import json
import logging
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ...shared.interpolation import bilinear_gfs_to_wrf, smooth_2d

logger = logging.getLogger("apucast.onnx_runner")

VARS = ("RH", "T", "U", "V")


def pack_into_days_np(
    X: np.ndarray, times: np.ndarray
) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """Pack hourly GFS frames (H, 17, 13, 4) into UTC day trajectories (D, 24, 17, 13, 4)."""
    dates = [str(t)[:8] for t in times]
    hours = [int(str(t)[-2:]) for t in times]
    unique_dates = sorted(set(dates))
    date_to_d = {d: i for i, d in enumerate(unique_dates)}

    D = len(unique_dates)
    X_day = np.zeros((D, 24, 17, 13, 4), dtype=np.float32)
    valid = np.zeros((D, 24), dtype=bool)
    lookup: dict[str, tuple[int, int]] = {}

    for i, (dt, h) in enumerate(zip(dates, hours)):
        d = date_to_d[dt]
        X_day[d, h] = X[i]
        valid[d, h] = True
        lookup[str(times[i])] = (d, h)

    for d in range(D):
        vh = np.flatnonzero(valid[d])
        if len(vh) == 24 or len(vh) == 0:
            continue
        for h in range(24):
            if not valid[d, h]:
                X_day[d, h] = X_day[d, vh[np.argmin(np.abs(vh - h))]]

    return X_day, lookup


class OnnxBundlePredictor:
    """Memory-lean ONNX Runtime predictor reading `model_meta.json` from `models/production/`."""

    def __init__(self, bundle_dir: Path, intra_threads: int = 1) -> None:
        self.bundle_dir = bundle_dir
        self.intra_threads = intra_threads
        meta_path = bundle_dir / "model_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        self.architecture: str = str(meta.get("architecture", "ApuCast-ONNX"))
        self.input_mode: str = str(meta.get("input_mode", "daily_24h"))
        self.quantized_int8: bool = bool(meta.get("quantized_int8", False))
        self.lo_clip = (
            np.asarray(meta["lo_clip"], dtype=np.float32)
            if "lo_clip" in meta and meta["lo_clip"] is not None
            else None
        )
        self.hi_clip = (
            np.asarray(meta["hi_clip"], dtype=np.float32)
            if "hi_clip" in meta and meta["hi_clip"] is not None
            else None
        )
        self.postprocess: dict | None = meta.get("postprocess")
        self.d01_blend: dict | None = meta.get("d01_blend")
        self.d01_onnx_path: Path | None = None
        if isinstance(self.d01_blend, dict) and self.d01_blend.get("onnx_file"):
            cand = bundle_dir / str(self.d01_blend["onnx_file"])
            if cand.exists():
                self.d01_onnx_path = cand
            else:
                logger.warning("d01_blend referenced missing ONNX file '%s'; skipping UNet blend.", cand)

        # Support either per-variable snapshots (`var_to_ep` + `ep_files`) or a single ONNX file (`onnx_file`)
        if "ep_files" in meta and "var_to_ep" in meta:
            var_to_ep = {v: str(e) for v, e in meta["var_to_ep"].items()}
            self.group_files: dict[str, Path] = {
                str(ep): bundle_dir / fname for ep, fname in meta["ep_files"].items()
            }
            self.group_to_vars: dict[str, list[int]] = {}
            for k, v in enumerate(VARS):
                self.group_to_vars.setdefault(var_to_ep[v], []).append(k)
        else:
            single_file = str(meta.get("onnx_file", "model.onnx"))
            self.group_files = {"all": bundle_dir / single_file}
            self.group_to_vars = {"all": [0, 1, 2, 3]}

        # Verify every ONNX file referenced in model_meta.json actually exists
        missing = [
            f"{grp}:{p.name}" for grp, p in self.group_files.items() if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"model_meta.json referencia archivos .onnx que no existen en '{bundle_dir}': {missing}"
            )

        logger.info(
            "Initialized OnnxBundlePredictor from %s (arch=%s, mode=%s, groups=%s, int8=%s, postprocess=%s, d01_blend=%s)",
            bundle_dir,
            self.architecture,
            self.input_mode,
            sorted(self.group_files.keys()),
            self.quantized_int8,
            self.postprocess.get("name") if isinstance(self.postprocess, dict) else None,
            self.d01_blend.get("name") if self.d01_onnx_path is not None and isinstance(self.d01_blend, dict) else None,
        )

    def _make_session(self, onnx_path: Path) -> ort.InferenceSession:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.intra_threads
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = False  # Prevents arena over-retention on 512 MB Render Free
        return ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def _apply_clip(self, arr: np.ndarray) -> np.ndarray:
        if self.lo_clip is not None and self.hi_clip is not None:
            arr = np.clip(arr, self.lo_clip, self.hi_clip).astype(np.float32)
        arr[..., 0] = np.clip(arr[..., 0], 0.0, 100.0)
        return arr

    def _apply_postprocess(
        self, arr: np.ndarray, target_times: np.ndarray | None
    ) -> np.ndarray:
        """Apply calibrated post-processing (e.g., P9_V11_debias_windx105) from model_meta.json.

        Matches `modelos_aprobados/dos_mejores/reproducir.py` exactly:
          - Non-00 UTC hours: add `offsets_non00` (RH, T, U, V) and scale U, V by `wind_scale_non00`.
          - 00 UTC hours: add `offsets_00utc` (RH, T) without scaling U, V.
          - Clip RH to [0, 100].
        """
        pp = self.postprocess
        if not isinstance(pp, dict):
            return arr

        out = arr.astype(np.float64, copy=True)
        off_non00 = pp.get("offsets_non00", {}) or {}
        off_00 = pp.get("offsets_00utc", {}) or {}
        wind_scale = float(pp.get("wind_scale_non00", 1.0))
        scale_delta = round(wind_scale - 1.0, 10)

        if target_times is not None and len(target_times) == out.shape[0]:
            hours_utc = np.array([int(str(t)[-2:]) for t in target_times], dtype=np.int32)
            not00 = hours_utc != 0
        else:
            not00 = np.ones(out.shape[0], dtype=bool)

        is00 = ~not00
        if np.any(not00):
            base_non00 = out[not00].copy()
            for vi, v in enumerate(VARS):
                delta = float(off_non00.get(v, 0.0))
                if delta:
                    out[not00, ..., vi] += delta
                if v in ("U", "V") and scale_delta:
                    out[not00, ..., vi] += scale_delta * base_non00[..., vi]

        if np.any(is00):
            for vi, v in enumerate(VARS):
                delta = float(off_00.get(v, 0.0))
                if delta:
                    out[is00, ..., vi] += delta

        out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
        return out.astype(np.float32)

    @staticmethod
    def _unet_static_features(
        dem_south_up: np.ndarray,
        wrf_lats_south_up: np.ndarray,
        wrf_lons: np.ndarray,
    ) -> np.ndarray:
        """Build the 8 normalized terrain channels (8, 70, 35) matching `lab.static_features`."""
        dem = dem_south_up.astype(np.float64)
        la, lo = np.meshgrid(
            wrf_lats_south_up.astype(np.float64),
            wrf_lons.astype(np.float64),
            indexing="ij",
        )
        gy, gx = np.gradient(dem)
        slope = np.hypot(gx, gy)
        asp = np.arctan2(gy, gx)
        feats = [
            dem,
            slope,
            np.sin(asp) * slope,
            np.cos(asp) * slope,
            la,
            lo,
            dem - smooth_2d(dem, 5),
            dem - smooth_2d(dem, 11),
        ]
        normed = [(f - f.mean()) / (f.std() + 1e-6) for f in feats]
        return np.stack(normed, axis=0).astype(np.float32)  # (8, 70, 35)

    def _apply_d01_unet_blend(
        self,
        p9_out: np.ndarray,
        X_raw: np.ndarray,
        times_raw: np.ndarray,
        target_times: np.ndarray,
        dem_south_up: np.ndarray,
        wrf_lats_south_up: np.ndarray | None,
        wrf_lons: np.ndarray | None,
        micro_batch: int = 8,
    ) -> np.ndarray:
        """Run the quantized UNet F01 ONNX model and blend with P9 using D01_seguro weights."""
        if (
            self.d01_onnx_path is None
            or not isinstance(self.d01_blend, dict)
            or wrf_lats_south_up is None
            or wrf_lons is None
        ):
            return p9_out

        cfg = self.d01_blend
        window = [int(k) for k in cfg.get("window", [-6, -3, -1, 0, 1, 3, 6])]
        gm = np.asarray(cfg["gm"], dtype=np.float32)
        gs = np.asarray(cfg["gs"], dtype=np.float32)
        rs = np.asarray(cfg["rs"], dtype=np.float32)
        w_map = cfg.get("unet_weights_non00", {}) or {}

        # Interpolate GFS raw timeline (T, 17, 13, 4) -> WRF 3 km grid (T, 70, 35, 4)
        G_raw = bilinear_gfs_to_wrf(X_raw.astype(np.float32), wrf_lats_south_up, wrf_lons)
        Gn = ((G_raw - gm) / gs).transpose(0, 3, 1, 2).astype(np.float32)  # (T, 4, 70, 35)
        st = self._unet_static_features(dem_south_up, wrf_lats_south_up, wrf_lons)  # (8, 70, 35)

        t_str = [str(t) for t in times_raw]
        pos = {s: i for i, s in enumerate(t_str)}
        n_tl = len(t_str)
        hours_tl = np.array([int(s[-2:]) for s in t_str], dtype=np.int32)
        day0_tl = np.maximum(np.arange(n_tl, dtype=np.int32) - hours_tl, 0)

        tg_idx = np.array([pos[str(t)] for t in target_times], dtype=np.int32)
        N = len(tg_idx)
        unet_pred = np.zeros((N, 70, 35, 4), dtype=np.float32)

        sess = self._make_session(self.d01_onnx_path)
        inp_name = sess.get_inputs()[0].name
        try:
            for start in range(0, N, micro_batch):
                end = min(N, start + micro_batch)
                b_idx = tg_idx[start:end]
                B = len(b_idx)
                parts = [Gn[np.clip(b_idx + k, 0, n_tl - 1)] for k in window]
                parts.append(Gn[day0_tl[b_idx]])
                parts.append(np.broadcast_to(st[None, ...], (B, 8, 70, 35)))
                h = hours_tl[b_idx].astype(np.float32)
                ang = (2.0 * math.pi * h / 24.0).astype(np.float32)
                tf = np.stack([np.sin(ang), np.cos(ang), h / 24.0], axis=1)[:, :, None, None]
                parts.append(np.broadcast_to(tf, (B, 3, 70, 35)))
                x_cat = np.concatenate(parts, axis=1).astype(np.float32)  # (B, 43, 70, 35)
                # Edge-replicate pad (70, 35) -> (72, 40) matching cnn.py F.pad(x, (0, 5, 0, 2), mode='replicate')
                x_pad = np.pad(x_cat, ((0, 0), (0, 0), (0, 2), (0, 5)), mode="edge")
                res = sess.run(None, {inp_name: x_pad})[0][:, :, :70, :35]  # (B, 4, 70, 35)
                res_hwc = res.transpose(0, 2, 3, 1) * rs
                unet_pred[start:end] = G_raw[b_idx] + res_hwc
                del x_cat, x_pad, res, res_hwc
        finally:
            del sess
            gc.collect()

        # Blend D01_seguro on non-00 UTC hours, preserving P9's exact per-variable mean
        out = p9_out.astype(np.float64, copy=True)
        hours_tg = np.array([int(str(t)[-2:]) for t in target_times], dtype=np.int32)
        not00 = hours_tg != 0
        if np.any(not00):
            for vi, v in enumerate(VARS):
                w = float(w_map.get(v, 0.0))
                if w <= 0.0:
                    continue
                p9_slice = out[not00, ..., vi]
                u_slice = unet_pred[not00, ..., vi].astype(np.float64)
                # Mean-shift UNet to match P9 mean (exact D01_seguro recipe in diez.py)
                u_shifted = u_slice + (p9_slice.mean() - u_slice.mean())
                out[not00, ..., vi] = (1.0 - w) * p9_slice + w * u_shifted

        out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
        del unet_pred, G_raw, Gn
        gc.collect()
        return out.astype(np.float32)

    def predict(
        self,
        Xw: np.ndarray,
        dem_south_up: np.ndarray,
        X_raw: np.ndarray | None = None,
        times_raw: np.ndarray | None = None,
        target_times: np.ndarray | None = None,
        wrf_lats_south_up: np.ndarray | None = None,
        wrf_lons: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run micro-batched ONNX inference and return (N, 70, 35, 4) with row 0 = south."""
        if (
            self.input_mode == "daily_24h"
            and X_raw is not None
            and times_raw is not None
            and target_times is not None
        ):
            out = self._predict_daily_24h(X_raw, times_raw, target_times)
            return self._apply_d01_unet_blend(
                out,
                X_raw=X_raw,
                times_raw=times_raw,
                target_times=target_times,
                dem_south_up=dem_south_up,
                wrf_lats_south_up=wrf_lats_south_up,
                wrf_lons=wrf_lons,
            )
        return self._predict_window_3h(Xw, dem_south_up)

    def _predict_daily_24h(
        self, X_raw: np.ndarray, times_raw: np.ndarray, target_times: np.ndarray
    ) -> np.ndarray:
        X_day, lookup = pack_into_days_np(X_raw, times_raw)
        D = X_day.shape[0]
        P_day = np.zeros((D, 24, 70, 35, 4), dtype=np.float32)

        for grp, var_indices in self.group_to_vars.items():
            sess = self._make_session(self.group_files[grp])
            inp_name = sess.get_inputs()[0].name
            try:
                for d in range(D):
                    xb = X_day[d : d + 1]  # micro-batch = 1 day (1, 24, 17, 13, 4)
                    yb = sess.run(None, {inp_name: xb})[0]
                    for k in var_indices:
                        P_day[d, :, :, :, k] = yb[0, :, :, :, k]
                    del yb
            finally:
                del sess
                gc.collect()

        P_day = self._apply_clip(P_day)
        out = np.zeros((len(target_times), 70, 35, 4), dtype=np.float32)
        for i, t in enumerate(target_times):
            d, h = lookup[str(t)]
            out[i] = P_day[d, h]

        out = self._apply_postprocess(out, target_times)
        del P_day, X_day
        gc.collect()
        return out

    def _predict_window_3h(
        self, Xw: np.ndarray, dem_south_up: np.ndarray, micro_batch: int = 4
    ) -> np.ndarray:
        N = Xw.shape[0]
        out = np.zeros((N, 70, 35, 4), dtype=np.float32)

        for grp, var_indices in self.group_to_vars.items():
            sess = self._make_session(self.group_files[grp])
            input_names = [inp.name for inp in sess.get_inputs()]
            try:
                for start in range(0, N, micro_batch):
                    end = min(N, start + micro_batch)
                    feeds: dict[str, np.ndarray] = {
                        input_names[0]: Xw[start:end].astype(np.float32)
                    }
                    if len(input_names) > 1:
                        feeds[input_names[1]] = np.broadcast_to(
                            dem_south_up[None, ...], (end - start, *dem_south_up.shape)
                        ).astype(np.float32)
                    yb = np.asarray(sess.run(None, feeds)[0], dtype=np.float32)
                    for k in var_indices:
                        out[start:end, :, :, k] = yb[..., k]
                    del yb
            finally:
                del sess
                gc.collect()

        return self._apply_clip(out)
