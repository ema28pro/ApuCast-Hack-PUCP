# models/

Esta carpeta contiene los **pesos de producción del modelo ganador (`D01_seguro`, score público Kaggle `0.52502`)** que carga el backend (`app/backend/model/`). Todos los archivos pesan en conjunto **`18.67 MB`** (muy por debajo del límite de 100 MB de GitHub, por lo que no requieren descarga externa).

## Contenido de `models/production/`

```text
models/production/
├── model_meta.json             ← configuración de inferencia (V11 + P9 + mezcla D01_seguro)
├── v11_ep46_int8.onnx          ← motor base V11 para U, V (5.05 MB, INT8)
├── v11_ep52_int8.onnx          ← motor base V11 para RH (5.05 MB, INT8)
├── v11_ep55_int8.onnx          ← motor base V11 para T (5.05 MB, INT8)
├── d01_unet_f01_int8.onnx      ← Residual UNet F01 para mezcla D01_seguro (3.52 MB, INT8)
├── p9_calibration/             ← pesos_P9.pt y params.json oficiales (0.52406)
└── d01_calibration/            ← pesos_D01.pt y params.json oficiales (0.52502)
```

## Regenerar pesos ONNX desde checkpoints PyTorch

```bash
python app/backend/model/scripts/optimize_to_onnx.py --ckpt <ruta_al_checkpoint.pt> --quantize-int8
```
