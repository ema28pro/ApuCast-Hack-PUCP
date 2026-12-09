# Changelog — ApuCast (Hackathon IA PUCP 2026)

Todos los cambios relevantes del producto, modelo, backend, frontend y despliegue se documentan en este archivo.

## [1.0.0] - 2026-12-08 — Entrega Final (`final_D01_00best` `0.52506` + UX Campo + Boletín Quechua)

### Modelo y reproducibilidad
- Actualizado el motor de producción a **`D01_seguro` (`0.52502`)** (`V11` ONNX INT8 + calibración `P9_V11_debias_windx105` + Residual UNet `F01` cuantizado INT8 `3.52 MB`, total `18.67 MB` en `models/production/`) e integrado el módulo dedicado de reinicio `00 UTC` AMRE (`final_D01_00best` = **`0.52506`** en Kaggle) en `train/submission_notebook.ipynb`.
- Agregados los 3 notebooks reproducibles en `train/`: `submission_notebook.ipynb` (`D01_seguro` y `D02`), `p9_calibracion.ipynb` (`P9`) y `v11_base_notebook.ipynb` (`V11`).
- Completados `REPORTE_PRODUCTO.md`, `README.md`, `models/README.md`, `app/backend/README.md` y `app/frontend/README.md` con URLs en producción y guía local (Python + Docker).

### Frontend (`https://apucast.vercel.app`)
- Rediseño minimalista enfocado en agricultores (*Clima exacto para el campo*) con detección de ubicación, respaldo Open-Meteo fuera de Áncash, animación de calibración térmica y panel minimizable (~25% de alto en móvil).
- Boletín bilingüe **Español + Quechua Ancashino** con audio instantáneo (Web Speech API) y envío conjunto de **imagen PNG + texto** a WhatsApp.
- Selector desplegable de 5 capas con botón **`ⓘ`** explicando la metodología de cada capa y botón **`ⓘ`** con gráfica comparativa de 24 h **ApuCast 3 km vs. GFS 27 km**.

### Backend (`https://apucast-api.onrender.com` · `https://apucast-model.onrender.com`)
- Auditoría científica de `risk_engine.py` (**SENAMHI**, **Escala Beaufort OMM**, **NWS-NOAA**, **Criterio Hutton** para rancha) documentada en `app/backend/METODOLOGIA_ALERTAS.md`.
- Merge limpio de `backend` en `main`.

## [0.2.0] - 2026-12-08 — Arquitectura 2-Contenedores para Render Free + Exportación ONNX Reproducible

### Arquitectura separada (Render Free · 512 MB RAM por contenedor)
- **Contenedor 1 (`apucast-api` — `app/backend/api/`):**
  - Dependencias mínimas en `app/backend/api/requirements.txt` (`fastapi`, `uvicorn`, `pydantic`, `numpy`, `requests`; **cero `torch`, cero `onnxruntime`**).
  - Consumo estimado: **~70 MB RAM**. Se mantiene despierto con ping externo cada 10 min para responder al frontend en **`< 20 ms`** sin *cold start*.
  - Delega la inferencia al Contenedor 2 vía `APUCAST_MODEL_SERVICE_URL` usando payloads binarios `.npz` comprimidos y reintento automático de *cold start* (timeout 180 s) en segundo plano cada 6 h.
- **Contenedor 2 (`apucast-model` — `app/backend/model/`):**
  - Microservicio dedicado de inferencia (`app/backend/model/main.py`) con `GET /health` y `POST /predict` (protegido opcionalmente por `APUCAST_MODEL_TOKEN`).
  - Dependencias mínimas en `app/backend/model/requirements.txt` (`fastapi`, `uvicorn`, `numpy`, `onnxruntime`; **cero `torch`**).
  - Puede dormir libremente entre ciclos GFS (solo despierta 4 veces al día en segundo plano cuando `apucast-api` refresca el pronóstico).
- **Código compartido (`app/backend/shared/`):** carga de `static.npz`, landmarks y utilidades de interpolación bilineal sin acoplar `model/` a los DTOs de `api/`.
- **Render Blueprint (`render.yaml`):** definición declarativa de ambos servicios en `plan: free`, enlazados automáticamente.

### Optimización de pesos y reproducibilidad (agnóstico a versión)
- **Carpeta estándar de producción (`models/production/`):** contrato fijo `model_meta.json` + `*.onnx` para intercambiar modelos finales sin modificar rutas ni `render.yaml`.
- **Script optimizador general (`app/backend/model/scripts/optimize_to_onnx.py`):**
  - Las definiciones PyTorch viven aisladas en `app/backend/model/scripts/architectures/` (solo usadas offline para exportar, nunca en Render).
  - Carga snapshots EMA en `fp16` sin estado del optimizador, fusiona LayerScale (`gamma`) en `Conv2d`, exporta a **ONNX (`opset 17`)** con cuantización dinámica **INT8** (`--quantize-int8`) y verificación numérica automática contra PyTorch.
- **Runner ONNX genérico (`app/backend/model/services/onnx_runner.py`):**
  - Cero PyTorch (`onnxruntime` + `numpy`). Soporta tanto `input_mode: "daily_24h"` (micro-lotes de 1 día) como `input_mode: "window_3h"` (micro-lotes de 4 h), cargando 1 sesión ONNX a la vez con `enable_cpu_mem_arena=False` y `gc.collect()`.

## [0.1.0] - 2026-12-08 — Backend inicial FastAPI + Integración `v11`

- Estructura modular en `app/backend/` (`main.py`, `config.py`, `schemas.py`, `services/`).
- Contrato DTO estandarizado con el frontend (`GET /health`, `GET /meta`, `GET /grid`, `GET /point`, `POST /refresh`; grilla `70×35` con `row 0 = norte`, `°C`, `km/h`, hora Perú `UTC-5`).
- Integración con `app/gfs_forecast.py` (Open-Meteo GFS), caché en RAM + respaldo en disco y reloj interno `asyncio` cada 6 h.
- Motor de riesgo compuesto (`risk_engine.py`: sensación térmica, riesgo 0–100 y alertas de helada, viento y neblina/rancha).
- Integración temporal del modelo real `DailyTrajectoryUNetV11` (`v11_seed0..2.pt`) validado en vivo con `data/static.npz` y GFS actual.
