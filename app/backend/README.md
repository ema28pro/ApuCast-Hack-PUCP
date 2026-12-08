# ApuCast Backend — FastAPI + Downscaling 3 km + Caché GFS

Backend único de **ApuCast** para la Hackathon IA PUCP 2026 (Equipo ShadowBytes).
Expone exactamente el contrato DTO del frontend (`MapLibre GL JS` 2D/3D) con respuestas en `< 30 ms` desde RAM y refresco automático interno cada 6 horas sincronizado con los ciclos GFS de Open-Meteo.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Estado del modelo, ciclo GFS activo, latencia de inferencia (`ms`) y edad de caché. |
| `GET` | `/meta` | Metadatos de grilla `70×35` (`row 0 = norte`), `bounds`, `dem`, timestamps (hora Perú `UTC-5`) y `landmarks`. |
| `GET` | `/grid?hour_index=0&layer=temp` | Matriz `70×35` para heatmap (`temp`, `risk`, `wind`, `rh`) + grilla gruesa `GFS 27 km` para comparación. |
| `GET` | `/point?row=35&col=17&hour_index=0` | Serie horaria 48 h (3 km vs GFS 27 km), `Δ` térmico, sensación térmica, `risk_score` y alertas accionables. También acepta `?lat=...&lon=...`. |
| `POST` | `/refresh` | Fuerza descarga GFS + nueva inferencia (opcionalmente protegido con `APUCAST_REFRESH_TOKEN`). |

## Estructura del backend (2 carpetas independientes)

```text
app/backend/
├── shared/                    ← Código mínimo compartido (static.npz, landmarks, interpolación)
├── api/                       ← Contenedor 1 (`apucast-api`: ~70 MB RAM, cero torch/onnx)
│   ├── main.py                (uvicorn app.backend.api.main:app)
│   ├── config.py, schemas.py, requirements.txt, Dockerfile
│   └── services/              (forecast_cache.py, risk_engine.py)
└── model/                     ← Contenedor 2 (`apucast-model`: ONNX Runtime, cero torch)
    ├── main.py                (uvicorn app.backend.model.main:app)
    ├── config.py, requirements.txt, Dockerfile
    ├── services/              (model_runner.py, v11_onnx_runner.py, v11_model.py)
    └── scripts/               (export_v11_onnx.py)
```

## Ejecutar en local

Desde la **raíz del repositorio**:

```bash
pip install -r app/backend/api/requirements.txt
pip install -r app/backend/model/requirements.txt
uvicorn app.backend.api.main:app --reload --port 8000
```

Documentación interactiva (Swagger): `http://localhost:8000/docs`

## Dónde colocar los pesos finales y `static.npz`

El backend busca automáticamente los archivos en estas carpetas **desde la raíz del repositorio**:

```text
ApuCast-Hack-PUCP/
├── data/
│   └── static.npz                 ← Relieve (DEM) y coordenadas 70×35 de Kaggle
├── models/
│   ├── v11/                       ← Pesos temporales PyTorch (v11_seed0..2.pt)
│   └── modelo_final.onnx          ← Pesos finales exportados (o carpeta del ensemble final)
└── app/
    └── backend/
```

1. **Relieve oficial:** coloca `static.npz` (descargado de la pestaña *Data* de Kaggle) en `data/static.npz`.
2. **Pesos del modelo:**
   - **Temporal actual (`v11` PyTorch):** coloca `v11_seed0.pt` (y opcionalmente `v11_seed1.pt`, `v11_seed2.pt`) dentro de `models/v11/` (ruta por defecto actual). Requiere `torch` instalado (`pip install -r requirements.txt`).
   - **Opción recomendada para producción (ONNX):** exporta el modelo final a `models/modelo_final.onnx` y configura `APUCAST_MODEL_PATH=models/modelo_final.onnx` (corre solo con `onnxruntime`, sin `torch`).
   - Si los pesos superan los 100 MB (límite de GitHub), súbelos a Hugging Face Hub o Google Drive y agrega el link en `models/README.md` y en el `README.md` principal.
3. **Modo pruebas sin pesos:** mientras no existan los pesos en `models/` o `data/static.npz`, `/health` reportará `status: "degraded"` y usará un baseline local para poder probar todo el flujo con el frontend sin bloquearte.

## Variables de entorno

| Variable | Default | Descripción |
|---|---|---|
| `APUCAST_MODEL_PATH` | `models/v11` | Carpeta con `v11_seed*.pt` o ruta a `.onnx` / `.pt`. |
| `APUCAST_MODEL_NAME` | `ApuCast-v11-3km` | Nombre mostrado en `/health`. |
| `APUCAST_V11_MAX_SEEDS` | `1` | Número de seeds `v11` a promediar (`1`..`3`). |
| `APUCAST_STATIC_PATH` | `data/static.npz` | Ruta a `static.npz`. |
| `APUCAST_FORECAST_HOURS` | `48` | Horas de pronóstico en caché. |
| `APUCAST_REFRESH_HOURS` | `6.0` | Intervalo del reloj interno de refresco GFS. |
| `APUCAST_ENABLE_LIVE_GFS` | `true` | `false` para pruebas 100% offline. |
| `APUCAST_CORS_ORIGINS` | `*` | Orígenes CORS separados por coma (ej. tu dominio de Cloudflare Pages). |
| `APUCAST_REFRESH_TOKEN` | *(vacío)* | Header `X-Refresh-Token` opcional para proteger `POST /refresh`. |

## Exportación reproducible a ONNX (para Render Free · 512 MB RAM)

Para correr el Contenedor 2 sin `torch` y bajo ~220 MB de RAM, ejecuta el script reproducible que fusiona LayerScale (`EDSRBlock.gamma`) y exporta los snapshots EMA a ONNX cuantizado INT8:

```bash
python app/backend/model/scripts/export_v11_onnx.py \
  --ckpt models/v11/v11_seed0.pt \
  --out-dir models/v11_onnx \
  --quantize-int8
```

Esto genera `models/v11_onnx/*.onnx` y `models/v11_onnx/v11_onnx_meta.json` con el reporte de verificación numérica contra PyTorch y latencia CPU por día.

## Despliegue en Render Free (2 Contenedores)

Usa el Blueprint [render.yaml](../../render.yaml) en la raíz del repositorio:

1. **Contenedor 2 (`apucast-model` — `app/backend/model/`):**
   - `pip install -r app/backend/model/requirements.txt` (`onnxruntime` + `numpy`, cero `torch`).
   - Inferencia por micro-lotes de 1 día + `gc.collect()`. Puede dormir libremente entre ciclos GFS de 6 h.
2. **Contenedor 1 (`apucast-api` — `app/backend/api/`):**
   - `pip install -r app/backend/api/requirements.txt` (~70 MB RAM, cero `torch`, cero `onnxruntime`).
   - Llama en segundo plano a `APUCAST_MODEL_SERVICE_URL/predict` cada 6 h y atiende al frontend en `< 20 ms` desde RAM.
   - Configura un ping gratis (UptimeRobot / cron-job.org) a `GET /health` cada **10 min** solo para `apucast-api`.

### Probar ambos contenedores en local

Terminal 1 (Contenedor 2 — Modelo):
```bash
uvicorn app.backend.model.main:app --port 8001
```
Terminal 2 (Contenedor 1 — API + Caché):
```bash
APUCAST_MODEL_SERVICE_URL=http://127.0.0.1:8001 uvicorn app.backend.api.main:app --port 8000
```
