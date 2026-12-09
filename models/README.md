# models/

Esta carpeta contiene **dos versiones complementarias** del modelo final (**`D01_seguro` `0.52502` / `final_D01_00best` `0.52506`**), todas por debajo del límite individual de 100 MB de GitHub:

## 1. `models/submission_weights/` — Pesos PyTorch completos de la submission (`168.71 MB`)

```text
models/submission_weights/
├── v11_base/v11_seed0.pt       ← checkpoint PyTorch base DailyTrajectoryUNetV11 (24.5 MB)
├── unet_f01_f05/               ← las 11 redes Residual UNet (F01–F05, fp32, ~12.7–13.8 MB c/u)
│   ├── F01_unet_reg/           (3 seeds)
│   ├── F02_unet_ctx_reg/       (2 seeds)
│   ├── F03_unet_win12_reg/     (2 seeds)
│   ├── F04_unet_base/          (2 seeds)
│   └── F05_unet_ctx/           (2 seeds)
├── p9_calibration/             ← pesos_P9.pt y params.json (0.52406)
└── d01_calibration/            ← pesos_D01.pt y params.json (0.52502)
```

## 2. `models/production/` — Versión ligera ONNX INT8 para Render Free (`18.67 MB`)

Versión cuantizada y podada a `< 220 MB` de RAM para correr en vivo sobre CPU de `512 MB` RAM (Render Free):

```text
models/production/
├── model_meta.json             ← configuración de inferencia (V11 + P9 + UNet F01 con pesos D01_seguro)
├── v11_ep46_int8.onnx          ← motor base V11 para U, V (5.05 MB, INT8)
├── v11_ep52_int8.onnx          ← motor base V11 para RH (5.05 MB, INT8)
├── v11_ep55_int8.onnx          ← motor base V11 para T (5.05 MB, INT8)
├── d01_unet_f01_int8.onnx      ← semilla representativa Residual UNet F01 (seed 0, 3.52 MB, INT8)
├── p9_calibration/             ← pesos_P9.pt y params.json
└── d01_calibration/            ← pesos_D01.pt y params.json
```

- **Fidelidad INT8 vs. PyTorch:** `MAE = 0.08 °C` en `T`, `0.31 %` en `RH`, `0.06 m/s` en viento y `0.0076` en la UNet `F01`.

## Regenerar pesos ONNX desde checkpoints PyTorch

```bash
python app/backend/model/scripts/optimize_to_onnx.py --ckpt <ruta_al_checkpoint.pt> --quantize-int8
```
