# Changelog — ApuCast Backend (Hackathon IA PUCP 2026)

Todos los cambios relevantes de la arquitectura backend, optimización del modelo e integración de despliegue se documentan en este archivo.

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

### Optimización de pesos y reproducibilidad
- **Script reproducible (`app/backend/model/scripts/export_v11_onnx.py`):**
  - Carga snapshots EMA en `fp16` sin estado del optimizador (`v11_seed*.pt`).
  - **Fusión de LayerScale (`EDSRBlock.gamma`)** absorbida directamente en los pesos `weight`/`bias` de la última `Conv2d` antes de exportar (menos tensores intermedios en RAM).
  - Exportación a **ONNX (`opset 17`)** con opción de **cuantización dinámica INT8** (`--quantize-int8`) y verificación numérica automática contra PyTorch (`max_abs_diff`, `MAE` por variable y latencia CPU).
  - Reemplazo de `torch.gradient` por diferencias finitas exactas (`_finite_diff_1d`) para compatibilidad 100% limpia con ONNX.
- **Runner ligero (`app/backend/model/services/v11_onnx_runner.py`):**
  - Inferencia por **micro-lotes de 1 día** (`(1, 24, 17, 13, 4)`), cargando **1 sesión ONNX a la vez** con `enable_cpu_mem_arena=False` y `gc.collect()` entre pasadas para mantener el pico de RAM por debajo de los 512 MB de Render Free.

## [0.1.0] - 2026-12-08 — Backend inicial FastAPI + Integración `v11`

- Estructura modular en `app/backend/` (`main.py`, `config.py`, `schemas.py`, `services/`).
- Contrato DTO estandarizado con el frontend (`GET /health`, `GET /meta`, `GET /grid`, `GET /point`, `POST /refresh`; grilla `70×35` con `row 0 = norte`, `°C`, `km/h`, hora Perú `UTC-5`).
- Integración con `app/gfs_forecast.py` (Open-Meteo GFS), caché en RAM + respaldo en disco y reloj interno `asyncio` cada 6 h.
- Motor de riesgo compuesto (`risk_engine.py`: sensación térmica, riesgo 0–100 y alertas de helada, viento y neblina/rancha).
- Integración temporal del modelo real `DailyTrajectoryUNetV11` (`v11_seed0..2.pt`) validado en vivo con `data/static.npz` y GFS actual.
