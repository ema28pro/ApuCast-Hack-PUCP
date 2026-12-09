# ApuCast · Clima exacto para el campo (3 km)

**Hackathon IA PUCP 2026 · Equipo ShadowBytes**

**ApuCast** convierte el pronóstico meteorológico global (**GFS, ~27 km**) en pronósticos de alta resolución (**3 km**) de temperatura, humedad relativa y viento para la **Cordillera Blanca y el Callejón de Huaylas (Áncash, Perú)**, traducidos a alertas claras y accionables para agricultores y comunidades rurales en **Español y Quechua Ancashino**.

- **Aplicación web en vivo:** https://apucast.vercel.app
- **Video pitch:** `[pegar link al video pitch]`
- **Integrantes (Equipo ShadowBytes):** `[Completar nombres de los integrantes]`
- **Reporte para el jurado:** [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md)

---

## URLs en producción

| Servicio | Plataforma | URL |
|---|---|---|
| **Frontend (Aplicación web)** | Vercel | https://apucast.vercel.app |
| **Backend API (`apucast-api`)** | Render | https://apucast-api.onrender.com ([`/health`](https://apucast-api.onrender.com/health) · [`/docs`](https://apucast-api.onrender.com/docs)) |
| **Backend Modelo (`apucast-model`)** | Render | https://apucast-model.onrender.com ([`/health`](https://apucast-model.onrender.com/health)) |

> El frontend consume el backend mediante proxy same-origin (`/api/*` → `https://apucast-api.onrender.com/*` en `app/frontend/vercel.json`), sin requerir variables de entorno adicionales en Vercel.

---

## Modelo ganador en producción (`D01_seguro` — Score público Kaggle: `0.52502`)

El producto corre en vivo el mismo modelo de nuestra submission final (**`D01_seguro`**, empatado en **`0.52502`** junto con **`D02`**):

- **Base `V11` + calibración `P9` (`0.52406`):** `DailyTrajectoryUNetV11` (`v11_ep46/52/55_int8.onnx`) + calibración estacional `P9_V11_debias_windx105` (`RH +1.784 %`, `T −0.122 K`, `V −0.033 m/s`, `U, V × 1.05` fuera de `00 UTC`).
- **Ensamble Residual UNet (`F01–F05`):** exportado a ONNX INT8 (`d01_unet_f01_int8.onnx`, `3.52 MB`) y mezclado con los pesos exactos de **`D01_seguro`** (`U: 82/18`, `V: 84/16`, `T: 83/17`, `RH y 00 UTC: 100% P9`).
- **Peso total en producción:** `18.67 MB` en `models/production/` (cero PyTorch en producción, `< 220 MB` RAM en Render Free).

---

## Estructura del repositorio

```text
├── README.md                              ← guía principal, URLs y ejecución en local
├── REPORTE_PRODUCTO.md                    ← reporte completo del equipo para el jurado
├── CHANGELOG.md                           ← registro de hitos y versiones
├── render.yaml                            ← blueprint de despliegue (2 contenedores Render)
├── data/                                  ← data oficial de Kaggle (no se sube a GitHub)
├── train/                                 ← notebooks reproducibles de los ganadores
│   ├── submission_notebook.ipynb          ← entrenamiento/reproducción oficial D01_seguro y D02 (0.52502)
│   ├── p9_calibracion.ipynb               ← calibración P9 sobre V11 (0.52406)
│   └── v11_base_notebook.ipynb            ← arquitectura base V11 (trayectoria 24 h)
├── models/
│   └── production/                        ← pesos ONNX INT8 + model_meta.json + calibración P9/D01
└── app/
    ├── frontend/                          ← React + Vite + MapLibre GL JS (Vercel)
    └── backend/                           ← FastAPI API + microservicio ONNX (Render)
        ├── api/                           ← Contenedor 1: caché GFS 6 h + motor de riesgo
        ├── model/                         ← Contenedor 2: inferencia ONNX Runtime INT8
        ├── shared/                        ← carga de DEM/static.npz e interpolación
        └── METODOLOGIA_ALERTAS.md         ← fórmulas y fuentes científicas de alertas
```

---

## Guía completa para correr todo en local

### 1. Descargar la data oficial de Kaggle (`data/`)

```bash
pip install kaggle
kaggle competitions download -c hackathon-ia-pucp-2026
unzip hackathon-ia-pucp-2026.zip -d data/
```

Verifica que queden `data/train.npz`, `data/test.npz`, `data/static.npz` y `data/sample_submission.csv`.

### 2. Reproducir el entrenamiento (`train/`)

```bash
python -m venv .venv
# Linux/Mac: source .venv/bin/activate
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook train/submission_notebook.ipynb
```

- [train/submission_notebook.ipynb](train/submission_notebook.ipynb) entrena el ensamble Residual UNet (`F01–F05`) y genera **`D01_seguro.csv`** y **`D02.csv`** (`0.52502`) verificando SHA-256.
- [train/p9_calibracion.ipynb](train/p9_calibracion.ipynb) y [train/v11_base_notebook.ipynb](train/v11_base_notebook.ipynb) documentan la calibración **P9** (`0.52406`) y la arquitectura base **V11**.

### 3. Correr los 2 contenedores del backend en local

#### Opción A — Directo con Python (`uvicorn`)

Desde la **raíz del repositorio** (requiere `data/static.npz` y `models/production/`, que ya viene en el repo):

```bash
# Terminal 1 — Contenedor 2: Servicio de inferencia ONNX INT8 (D01_seguro)
pip install -r app/backend/model/requirements.txt
uvicorn app.backend.model.main:app --host 127.0.0.1 --port 8001

# Terminal 2 — Contenedor 1: API REST + caché GFS 6 h + alertas
pip install -r app/backend/api/requirements.txt
# Linux/Mac:
APUCAST_MODEL_SERVICE_URL=http://127.0.0.1:8001 uvicorn app.backend.api.main:app --host 127.0.0.1 --port 8000
# Windows (PowerShell):
$env:APUCAST_MODEL_SERVICE_URL="http://127.0.0.1:8001"; uvicorn app.backend.api.main:app --host 127.0.0.1 --port 8000
```

Verifica en el navegador: `http://127.0.0.1:8000/health` y `http://127.0.0.1:8000/docs`.

#### Opción B — Con Docker (idéntico a producción en Render)

```bash
docker network create apucast-net

# Contenedor 2 (Modelo ONNX INT8)
docker build -f app/backend/model/Dockerfile -t apucast-model .
docker run -d --name apucast-model --network apucast-net -p 8001:8001 \
  -v "$(pwd)/data:/app/data:ro" apucast-model

# Contenedor 1 (API + caché GFS)
docker build -f app/backend/api/Dockerfile -t apucast-api .
docker run -d --name apucast-api --network apucast-net -p 8000:8000 \
  -e APUCAST_MODEL_SERVICE_URL=http://apucast-model:8001 \
  -v "$(pwd)/data:/app/data:ro" apucast-api
```

### 4. Correr el frontend en local (`app/frontend`)

```bash
cd app/frontend
npm install
npm run dev
```

Abre `http://localhost:5173`. Por defecto, `vite.config.ts` redirige `/api/*` a `http://127.0.0.1:8000` (o puedes apuntarlo al backend desplegado con `VITE_API_PROXY_TARGET=https://apucast-api.onrender.com`).

### 5. Pruebas y verificación del frontend

```bash
cd app/frontend
npx tsc --noEmit
npx vitest run
npm run build
```

---

## Referencia científica

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
