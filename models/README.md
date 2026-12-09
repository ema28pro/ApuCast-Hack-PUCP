# models/

Aquí van los **pesos de tu modelo final**: los mismos que generaron tu submission de Kaggle y que carga tu producto (`app/backend/`).

## Estructura esperada por el backend

```text
models/
└── production/            ← Carpeta oficial que lee el backend (`model_meta.json` + `*.onnx`)
```

Para generar `models/production/` desde cualquier checkpoint PyTorch final:
```bash
python app/backend/model/scripts/optimize_to_onnx.py --ckpt <ruta_al_checkpoint.pt> --quantize-int8
```

- Guarda solo los pesos, sin el estado del optimizador. Por ejemplo, en PyTorch: `torch.save(model.state_dict(), "models/modelo.pt")`.
- Si aun así pasan de **100 MB** (el límite de GitHub), súbelos a Google Drive o Hugging Face, con acceso para cualquiera con el link, y pon el link en el README principal y aquí.

Link a los pesos (solo si no están en esta carpeta): [pegar link]
