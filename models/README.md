# models/

Esta carpeta contiene los **pesos de producción en ONNX INT8 (`18.67 MB`)** que carga el backend en Render Free, y enlaza los **pesos PyTorch fp32 completos (`156.11 MB` comprimidos)** publicados en GitHub Releases:

## 1. Pesos PyTorch completos de la submission (`final_D01_00best` `0.52506` / `D01_seguro` `0.52502`)

- **Release oficial:** https://github.com/ema28pro/ApuCast-Hack-PUCP/releases/tag/v1.0.0-d01
- **Descarga directa (`.zip`, `156.11 MB`):** https://github.com/ema28pro/ApuCast-Hack-PUCP/releases/download/v1.0.0-d01/apucast_d01_submission_weights.zip

Contiene:
- `v11_base/v11_seed0.pt` — checkpoint PyTorch base `DailyTrajectoryUNetV11` (`24.5 MB`)
- `unet_f01_f05/` — las 11 redes Residual UNet (`F01–F05`, fp32, `~12.7–13.8 MB` c/u)
- `p9_calibration/` — `pesos_P9.pt` y `params.json` (`0.52406`)
- `d01_calibration/` — `pesos_D01.pt` y `params.json` (`0.52502`)

## 2. `models/production/` — Versión ligera ONNX INT8 en el repositorio (`18.67 MB`)

Versión cuantizada y optimizada a `< 220 MB` de RAM para correr en vivo sobre CPU de `512 MB` RAM (Render Free):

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
