"""Zero-PyTorch ONNX Runtime runner for DailyTrajectoryUNetV11 with 1-day micro-batching.

Designed for 512 MB RAM environments (Render Free):
  - Imports ONLY numpy + onnxruntime (no PyTorch).
  - Runs 1 unique epoch session at a time, 1 day micro-batch at a time, with gc.collect()
    between passes to keep peak RAM under ~220 MB.
"""
from __future__ import annotations

import gc
import json
import logging
from pathlib import Path

import numpy as np
import onnxruntime as ort

logger = logging.getLogger("apucast.v11_onnx")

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


class V11OnnxPredictor:
    """Memory-lean ONNX Runtime predictor for v11 per-variable early-stopping exports."""

    def __init__(self, onnx_dir: Path, intra_threads: int = 1) -> None:
        self.onnx_dir = onnx_dir
        self.intra_threads = intra_threads
        meta_path = onnx_dir / "v11_onnx_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.var_to_ep: dict[str, int] = {v: int(e) for v, e in meta["var_to_ep"].items()}
        self.ep_files: dict[int, Path] = {
            int(ep): onnx_dir / fname for ep, fname in meta["ep_files"].items()
        }
        self.lo_clip = np.asarray(meta["lo_clip"], dtype=np.float32)
        self.hi_clip = np.asarray(meta["hi_clip"], dtype=np.float32)

        # Group variables sharing the same optimal epoch
        self.ep_to_vars: dict[int, list[int]] = {}
        for k, v in enumerate(VARS):
            self.ep_to_vars.setdefault(self.var_to_ep[v], []).append(k)

        logger.info(
            "Initialized V11OnnxPredictor from %s (epochs=%s, quantized=%s)",
            onnx_dir,
            sorted(self.ep_files.keys()),
            meta.get("quantized_int8", False),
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

    def predict(
        self, X_raw: np.ndarray, times_raw: np.ndarray, target_times: np.ndarray
    ) -> np.ndarray:
        """Run micro-batched (1 day at a time) ONNX inference and return (N, 70, 35, 4) row 0 = south."""
        X_day, lookup = pack_into_days_np(X_raw, times_raw)
        D = X_day.shape[0]
        P_day = np.zeros((D, 24, 70, 35, 4), dtype=np.float32)

        for ep, var_indices in self.ep_to_vars.items():
            sess = self._make_session(self.ep_files[ep])
            inp_name = sess.get_inputs()[0].name
            try:
                for d in range(D):
                    xb = X_day[d : d + 1]  # micro-batch = 1 day (1, 24, 17, 13, 4)
                    yb = sess.run(None, {inp_name: xb})[0]  # (1, 24, 70, 35, 4)
                    for k in var_indices:
                        P_day[d, :, :, :, k] = yb[0, :, :, :, k]
                    del yb
            finally:
                del sess
                gc.collect()

        P_day = np.clip(P_day, self.lo_clip, self.hi_clip).astype(np.float32)
        P_day[..., 0] = np.clip(P_day[..., 0], 0.0, 100.0)

        out = np.zeros((len(target_times), 70, 35, 4), dtype=np.float32)
        for i, t in enumerate(target_times):
            d, h = lookup[str(t)]
            out[i] = P_day[d, h]

        del P_day, X_day
        gc.collect()
        return out
