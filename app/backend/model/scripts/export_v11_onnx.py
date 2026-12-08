"""Reproducible ONNX export & optimization script for ApuCast DailyTrajectoryUNetV11.

Optimizations applied before export:
  1. Loads EMA fp16 snapshots from `v11_seed*.pt` (no optimizer state).
  2. Fuses EDSRBlock LayerScale (`gamma`) directly into the last Conv2d (`weight` & `bias`),
     eliminating intermediate scale tensors in RAM.
  3. Exports each unique per-variable early-stopping epoch to ONNX (opset 17) with
     batch=1 day (`(1, 24, 17, 13, 4)`) micro-batching support.
  4. Optional dynamic INT8 quantization (`--quantize-int8`) for smaller disk/RAM footprint.
  5. Numerically verifies ONNX Runtime output against PyTorch (`max_abs_diff`, `mae`)
     and reports disk size (MB) and CPU micro-batch latency (ms).

Usage (from repo root):
    python app/backend/scripts/export_v11_onnx.py --ckpt models/v11/v11_seed0.pt --out-dir models/v11_onnx
    python app/backend/scripts/export_v11_onnx.py --ckpt models/v11/v11_seed0.pt --out-dir models/v11_onnx --quantize-int8
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.backend.model.services.v11_model import DailyTrajectoryUNetV11, EDSRBlock, VARS  # noqa: E402


def fuse_layerscale_in_place(model: nn.Module) -> int:
    """Fold EDSRBlock.gamma directly into the final Conv2d weight & bias."""
    fused = 0
    for module in model.modules():
        if isinstance(module, EDSRBlock):
            last_conv = module.net[-1]
            if isinstance(last_conv, nn.Conv2d):
                with torch.no_grad():
                    g = module.gamma.detach().view(-1, 1, 1, 1)
                    last_conv.weight.mul_(g)
                    if last_conv.bias is not None:
                        last_conv.bias.mul_(module.gamma.detach().view(-1))
                    module.gamma.fill_(1.0)
                fused += 1
    return fused


def export_checkpoint(
    ckpt_path: Path, out_dir: Path, quantize_int8: bool = False, opset: int = 17
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    base_ch = int(ckpt.get("base_ch", 56))
    var_to_ep: dict[str, int] = {v: int(e) for v, e in ckpt["var_to_ep"].items()}
    snaps_fp16: dict[int, dict[str, torch.Tensor]] = ckpt["snapshots_by_ep_fp16"]
    lo_clip = np.asarray(ckpt["lo_clip"], dtype=np.float32)
    hi_clip = np.asarray(ckpt["hi_clip"], dtype=np.float32)

    unique_eps = sorted(set(var_to_ep.values()))
    dummy_x = torch.randn(1, 24, 17, 13, 4, dtype=torch.float32)
    # Realistic physical magnitudes for numerical verification
    dummy_x[..., 0] = dummy_x[..., 0].clamp(-2, 2) * 15.0 + 70.0
    dummy_x[..., 1] = dummy_x[..., 1].clamp(-2, 2) * 5.0 + 283.0
    dummy_x[..., 2] = dummy_x[..., 2].clamp(-2, 2) * 3.0
    dummy_x[..., 3] = dummy_x[..., 3].clamp(-2, 2) * 3.0

    exported_files: dict[str, str] = {}
    verification: dict[str, dict] = {}
    total_mb = 0.0

    for ep in unique_eps:
        sd_fp32 = {
            k: (v.float() if v.is_floating_point() else v)
            for k, v in snaps_fp16[ep].items()
        }
        model = DailyTrajectoryUNetV11(base_ch=base_ch, dropout=0.0).eval()
        model.load_state_dict(sd_fp32, strict=True)

        # Reference PyTorch output BEFORE fusion
        with torch.no_grad():
            ref_y = model(dummy_x).numpy()

        n_fused = fuse_layerscale_in_place(model)

        # Verify fusion preserved output identically
        with torch.no_grad():
            fused_y = model(dummy_x).numpy()
        fusion_diff = float(np.max(np.abs(ref_y - fused_y)))

        fp32_onnx = out_dir / f"v11_ep{ep}.onnx"
        torch.onnx.export(
            model,
            (dummy_x,),
            str(fp32_onnx),
            input_names=["x_day"],
            output_names=["y_day"],
            dynamic_axes={"x_day": {0: "days"}, "y_day": {0: "days"}},
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

        final_onnx = fp32_onnx
        if quantize_int8:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            q_onnx = out_dir / f"v11_ep{ep}_int8.onnx"
            quantize_dynamic(
                model_input=str(fp32_onnx),
                model_output=str(q_onnx),
                weight_type=QuantType.QUInt8,
            )
            fp32_onnx.unlink(missing_ok=True)
            final_onnx = q_onnx

        # Benchmark + verify in ONNX Runtime (single-threaded CPU to simulate Render Free)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(
            str(final_onnx), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        t0 = time.perf_counter()
        ort_y = sess.run(None, {"x_day": dummy_x.numpy()})[0]
        ms_1day = round((time.perf_counter() - t0) * 1000.0, 1)

        diff = np.abs(ref_y - ort_y)
        size_mb = round(final_onnx.stat().st_size / (1024 * 1024), 2)
        total_mb += size_mb

        exported_files[str(ep)] = final_onnx.name
        verification[str(ep)] = {
            "file": final_onnx.name,
            "size_mb": size_mb,
            "fused_edsr_blocks": n_fused,
            "fusion_max_abs_diff": round(fusion_diff, 7),
            "onnx_max_abs_diff": round(float(diff.max()), 5),
            "onnx_mae_per_var": {
                v: round(float(diff[..., k].mean()), 5) for k, v in enumerate(VARS)
            },
            "cpu_1day_ms": ms_1day,
        }
        print(
            f"[ep {ep}] {final_onnx.name} ({size_mb} MB) | fused={n_fused} "
            f"| max_diff={diff.max():.5f} | 1-day CPU={ms_1day} ms"
        )
        del sess, model, sd_fp32
        gc.collect()

    meta = {
        "architecture": "DailyTrajectoryUNetV11",
        "source_checkpoint": ckpt_path.name,
        "base_ch": base_ch,
        "quantized_int8": quantize_int8,
        "opset": opset,
        "var_to_ep": var_to_ep,
        "ep_files": exported_files,
        "lo_clip": lo_clip.tolist(),
        "hi_clip": hi_clip.tolist(),
        "total_size_mb": round(total_mb, 2),
        "verification": verification,
    }
    meta_path = out_dir / "v11_onnx_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved metadata: {meta_path} (total ONNX size: {total_mb:.2f} MB)")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export v11 checkpoint to optimized ONNX.")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=REPO_ROOT / "models" / "v11" / "v11_seed0.pt",
        help="Path to v11_seed*.pt checkpoint",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "models" / "v11_onnx",
        help="Output directory for ONNX files + v11_onnx_meta.json",
    )
    parser.add_argument(
        "--quantize-int8",
        action="store_true",
        help="Apply dynamic INT8 quantization after ONNX export",
    )
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    export_checkpoint(args.ckpt, args.out_dir, quantize_int8=args.quantize_int8, opset=args.opset)


if __name__ == "__main__":
    main()
