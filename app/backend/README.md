# ApuCast Backend — FastAPI + Downscaling 3 km + Caché GFS

Backend único de **ApuCast** para la Hackathon IA PUCP 2026 (Equipo ShadowBytes).
Expone exactamente el contrato DTO del frontend (`MapLibre GL JS` 2D/3D) con respuestas en `< 30 ms` desde RAM y refresco automático interno cada 6 horas sincronizado con los ciclos GFS de Open-Meteo.

## URLs en producción

| Servicio | Plataforma | URL |
|---|---|---|
| **Frontend (Aplicación web)** | Vercel | https://apucast.vercel.app |
| **Backend API (`apucast-api`)** | Render | https://apucast-api.onrender.com |
| **Backend Modelo (`apucast-model`)** | Render | https://apucast-model.onrender.com |

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Estado del modelo, ciclo GFS activo, latencia de inferencia (`ms`) y edad de caché. |
| `GET` | `/meta` | Metadatos de grilla `70×35` (`row 0 = norte`), `bounds`, `dem`, timestamps (hora Perú `UTC-5`) y `landmarks`. |
| `GET` | `/grid?hour_index=0&layer=temp` | Matriz `70×35` para heatmap (`temp`, `risk`, `wind`, `rh`) + grilla gruesa `GFS 27 km` para comparación. |
| `GET` | `/point?row=35&col=17&hour_index=0` | Serie horaria 48 h (3 km vs GFS 27 km), `Δ` térmico, sensación térmica, `risk_score` y alertas accionables. También acepta `?lat=...&lon=...`. |
| `POST` | `/refresh` | Fuerza descarga GFS + nueva inferencia (opcionalmente protegido con `APUCAST_REFRESH_TOKEN`). |

## Criterios meteorológicos y fuentes de alertas (`risk_engine.py`)

El detalle matemático completo y las referencias bibliográficas están documentados en [METODOLOGIA_ALERTAS.md](METODOLOGIA_ALERTAS.md).

| Indicador / Alerta | Umbral aplicado | Fuente / Criterio |
|---|---|---|
| **Sensación térmica** | `T ≤ 10 °C` y viento `> 4.8 km/h` | Fórmula estándar **NWS-NOAA / Environment Canada** (Wind Chill). |
| **Helada / enfriamiento** | `≤ 2 °C` (moderado), `≤ 0 °C` (alto), `≤ -3 °C` (extremo) | **SENAMHI Perú** (helada meteorológica `≤ 0 °C`; riesgo agrometeorológico depende del cultivo; `-3 °C` criterio operativo severo). |
| **Viento en ladera/quebrada** | `≥ 29 km/h` (moderado), `≥ 39 km/h` (alto), `≥ 50 km/h` (extremo) | **Escala Beaufort (OMM/WMO)**: Fuerza 5 (*brisa fresca*), Fuerza 6 (*viento fuerte*), Fuerza 7 (*viento muy fuerte*). |
| **Riesgo de rancha (*P. infestans*)** | `T_min ≥ 10 °C` **y** `≥ 6 h` con `RH ≥ 90%` en bloque de 24 h | **Criterio Hutton** (James Hutton Institute) adaptado a serie horaria; evita falsos positivos en noches heladas de alta montaña. |
| **Neblina / baja visibilidad** | `RH ≥ 90%` (moderado), `≥ 95%` (alto) | Criterio operativo de saturación cercana al punto de rocío (solo visibilidad, sin mezclar con rancha). |
| **Índice de riesgo compuesto (`0–100`)** | Dominante + `0.25 ×` secundarios | **Índice heurístico propio del equipo (ApuCast)** diseñado para visualizar riesgo multi-amenaza en el mapa de calor. |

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
    ├── services/              (model_runner.py, onnx_runner.py)
    └── scripts/               (optimize_to_onnx.py + architectures/ solo para exportar)
```

## Modelo activo en producción (`D01_seguro` — `0.52502`)

El Contenedor 2 (`apucast-model`) carga automáticamente `models/production/model_meta.json` y ejecuta en **ONNX Runtime INT8** (cero PyTorch, `< 220 MB` RAM):
- **Base `V11`** (`v11_ep46/52/55_int8.onnx`) + **calibración `P9`** (`RH +1.784 %`, `T −0.122 K`, `V −0.033 m/s`, `U, V × 1.05` fuera de `00 UTC`).
- **Residual UNet `F01`** (`d01_unet_f01_int8.onnx`, `3.52 MB`) mezclado con los pesos exactos de **`D01_seguro`** (`U: 82/18`, `V: 84/16`, `T: 83/17`, `RH y 00 UTC: 100% P9`).

## Ejecutar en local

Desde la **raíz del repositorio** (requiere `data/static.npz` y `models/production/`):

### Opción A — `uvicorn` (2 terminales)

```bash
# Terminal 1 (Contenedor 2 — Modelo ONNX INT8)
pip install -r app/backend/model/requirements.txt
uvicorn app.backend.model.main:app --host 127.0.0.1 --port 8001

# Terminal 2 (Contenedor 1 — API + Caché GFS)
pip install -r app/backend/api/requirements.txt
APUCAST_MODEL_SERVICE_URL=http://127.0.0.1:8001 uvicorn app.backend.api.main:app --host 127.0.0.1 --port 8000
```

### Opción B — Docker (2 contenedores)

```bash
docker network create apucast-net
docker build -f app/backend/model/Dockerfile -t apucast-model .
docker run -d --name apucast-model --network apucast-net -p 8001:8001 -v "$(pwd)/data:/app/data:ro" apucast-model

docker build -f app/backend/api/Dockerfile -t apucast-api .
docker run -d --name apucast-api --network apucast-net -p 8000:8000 \
  -e APUCAST_MODEL_SERVICE_URL=http://apucast-model:8001 -v "$(pwd)/data:/app/data:ro" apucast-api
```

Documentación interactiva (Swagger): `http://localhost:8000/docs`

## Dónde colocar los pesos finales y `static.npz`

El backend busca automáticamente los archivos en estas carpetas **desde la raíz del repositorio**:

```text
ApuCast-Hack-PUCP/
├── data/
│   └── static.npz                 ← Relieve (DEM) y coordenadas 70×35 de Kaggle
├── models/
│   └── production/                ← Carpeta fija de producción (`model_meta.json` + `*.onnx`)
└── app/
    └── backend/
```

1. **Relieve oficial:** coloca `static.npz` en `data/static.npz` (en Render se descarga automáticamente vía `KAGGLE_API_TOKEN` o `APUCAST_STATIC_URL`).
2. **Pesos de producción (`models/production/`):**
   - Ejecuta el optimizador general sobre tu checkpoint final `.pt` y él deja todo listo en `models/production/` (`model_meta.json` + `*.onnx`) sin cambiar rutas ni `render.yaml`.
   - En Render, sube el `.zip` de `models/production/` a GitHub Releases o Hugging Face Models y pon su enlace en `APUCAST_WEIGHTS_URL`.
3. **Modo pruebas sin pesos:** mientras no existan pesos en `models/production/` o `data/static.npz`, `/health` reportará `status: "degraded"` y usará un baseline local.

## Variables de entorno

| Variable | Default | Descripción |
|---|---|---|
| `APUCAST_MODEL_PATH` | `models/production` | Carpeta estándar de producción (`model_meta.json` + `*.onnx`). |
| `APUCAST_MODEL_NAME` | `ApuCast-3km` | Nombre mostrado en `/health`. |
| `APUCAST_STATIC_PATH` | `data/static.npz` | Ruta a `static.npz`. |
| `APUCAST_FORECAST_HOURS` | `48` | Horas de pronóstico en caché. |
| `APUCAST_REFRESH_HOURS` | `6.0` | Intervalo del reloj interno de refresco GFS. |
| `APUCAST_ENABLE_LIVE_GFS` | `true` | `false` para pruebas 100% offline. |
| `APUCAST_CORS_ORIGINS` | `*` | Orígenes CORS separados por coma (ej. `https://apucast.vercel.app`). |
| `APUCAST_REFRESH_TOKEN` | *(vacío)* | Header `X-Refresh-Token` opcional para proteger `POST /refresh`. |

## Exportación reproducible a ONNX (para Render Free · 512 MB RAM)

Para correr el Contenedor 2 sin `torch` y bajo ~220 MB de RAM, ejecuta el script reproducible que fusiona LayerScale (`EDSRBlock.gamma`) y exporta los snapshots EMA a ONNX cuantizado INT8:

```bash
python app/backend/model/scripts/optimize_to_onnx.py \
  --ckpt models/tu_checkpoint_final.pt \
  --quantize-int8
```

Esto genera directamente `models/production/*.onnx` y `models/production/model_meta.json` con el reporte de verificación numérica contra PyTorch y latencia CPU por día.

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
