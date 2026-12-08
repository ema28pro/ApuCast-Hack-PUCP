# ApuCast · Clima exacto para el campo (3 km)

**Hackathon IA PUCP 2026 · Equipo ShadowBytes**

**ApuCast** convierte el pronóstico meteorológico global (**GFS, ~27 km**) en pronósticos de alta resolución (**3 km**) de temperatura, humedad relativa y viento para la **Cordillera Blanca y el Callejón de Huaylas (Áncash, Perú)**, traducidos a alertas claras y accionables para agricultores y comunidades rurales.

---

## URLs en producción

| Servicio | Plataforma | URL |
|---|---|---|
| **Frontend (Aplicación web)** | Vercel | https://apucast.vercel.app |
| **Backend API (`apucast-api`)** | Render | https://apucast-api.onrender.com ([`/health`](https://apucast-api.onrender.com/health) · [`/docs`](https://apucast-api.onrender.com/docs)) |
| **Backend Modelo (`apucast-model`)** | Render | https://apucast-model.onrender.com ([`/health`](https://apucast-model.onrender.com/health)) |

> El frontend consume el backend mediante proxy same-origin (`/api/*` → `https://apucast-api.onrender.com/*` en `app/frontend/vercel.json`), sin requerir variables de entorno adicionales en Vercel.

---

## Arquitectura del producto

1. **Frontend (`app/frontend/`) — React + TypeScript + Vite + MapLibre GL JS**
   - Mapa interactivo 2D/3D con relieve real y capa combinada **Temperatura + Viento** a 3 km sobre la Cordillera Blanca.
   - Detección de ubicación con confirmación previa, selector de pueblos/puntos clave y respaldo automático con **Open-Meteo** para zonas del Perú fuera de Áncash.
   - Tarjeta de pronóstico horaria tipo app de clima (minimalista, móvil y escritorio) con alertas en lenguaje sencillo.
2. **Backend API (`app/backend/api/`) — FastAPI (~70 MB RAM)**
   - Atiende `/health`, `/meta`, `/grid` y `/point` desde caché en RAM (`< 30 ms`).
   - Refresca automáticamente cada 6 horas con el ciclo GFS de Open-Meteo y calcula alertas basadas en **SENAMHI**, **Escala Beaufort (OMM/WMO)**, **NWS-NOAA** y **Criterio Hutton** (rancha).
3. **Backend Modelo (`app/backend/model/`) — FastAPI + ONNX Runtime INT8**
   - Ejecuta la inferencia de downscaling `17×13 → 70×35` usando los pesos cuantizados en `models/production/` (`model_meta.json` + `*.onnx`) sin depender de PyTorch en producción.

---

## Estructura del repositorio

```text
├── README.md                 ← guía principal del producto y URLs de despliegue
├── REPORTE_PRODUCTO.md       ← reporte del equipo para el jurado
├── render.yaml               ← blueprint de despliegue (2 contenedores en Render)
├── data/                     ← data oficial de Kaggle (no se sube a GitHub)
├── train/                    ← notebook reproducible de entrenamiento y submission
├── models/
│   └── production/           ← pesos finales exportados a ONNX + model_meta.json
└── app/
    ├── frontend/             ← aplicación web (Vercel)
    └── backend/              ← API + servicio de inferencia (Render)
```

---

## Ejecución en local

### 1. Frontend (`app/frontend`)

```bash
cd app/frontend
npm install
npm run dev
```

Por defecto, `vite.config.ts` redirige `/api/*` al backend configurado en `VITE_API_PROXY_TARGET` (o `http://127.0.0.1:8000` si corres el backend local).

### 2. Backend (`app/backend`, en la rama `backend`)

Desde la raíz del repositorio (requiere `data/static.npz` y `models/production/`):

```bash
# Terminal 1: Servicio de inferencia (Contenedor 2)
pip install -r app/backend/model/requirements.txt
uvicorn app.backend.model.main:app --port 8001

# Terminal 2: API + caché GFS (Contenedor 1)
pip install -r app/backend/api/requirements.txt
APUCAST_MODEL_SERVICE_URL=http://127.0.0.1:8001 uvicorn app.backend.api.main:app --port 8000
```

### 3. Pruebas del frontend

```bash
cd app/frontend
npx tsc --noEmit
npx vitest run
```

---

## Datos y entrenamiento (`train/` y `data/`)

La data oficial de Kaggle (`train.npz`, `test.npz`, `static.npz`) no se sube a GitHub por tamaño. Para descargarla en `data/`:

```bash
pip install kaggle
kaggle competitions download -c hackathon-ia-pucp-2026
unzip hackathon-ia-pucp-2026.zip -d data/
```

---

## Referencia científica

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
