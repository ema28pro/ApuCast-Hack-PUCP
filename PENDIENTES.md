# Pendientes del Equipo — ShadowBytes (Hackathon IA PUCP 2026)

**Estado actual:**
- **Kaggle Public LB:** `0.51612` (#10) con blend 3-way (`SRAF36 + v4.3 + v5`, `--freeze-00utc`).
- **Blend listo pendiente de prueba opcional:** `submissions/blends/blend_sraf36_v43_v6_3way_frz00.csv` (reemplaza `v5` por `v6`, backtest `0.4695` + LOBO 5/5).
- **Deadline:** **Martes 8 de diciembre de 2026, 23:59** (hora Lima).
- **Rúbrica de preselección (100 pts):** Kaggle `35 pts` · Valor de usuario `20 pts` · Integración del modelo (`app/`) `15 pts` · Originalidad `10 pts` · Reproducibilidad `10 pts` · Video pitch (≤5 min) `10 pts`.

> **Regla crítica (descalificación):** el producto en `app/` debe ejecutar el **mismo modelo** que la submission final de Kaggle. Alrededor de ese núcleo (variables extra de Open-Meteo, alertas, mapas, LLM) todo es libre.

---

## Track A — Estrategias para romper el techo de `0.51` en Kaggle *(opcional / en paralelo)*

Para saltar de `0.516` hacia `0.520+` no conviene entrenar otra CNN/UNet parecida a `v4`. Estas son las **3 estrategias ortogonales** con mayor potencial real:

### 1. Stacking OOF real con `SRAF36` *(mayor ROI, 0 GPU)*
- **Problema actual:** estamos asignando pesos globales a mano (`72/13/15`, etc.) y congelando `00 UTC`.
- **Propuesta:** que Manuel exporte sus predicciones out-of-fold (OOF) sobre los **mismos 3 cortes del backtest** que `v4.3` y `v6`. Con las OOF alineadas entrenamos un meta-modelo (simplex / Ridge no-negativo) **por hora del día (`00, 03, ..., 21 UTC`) y por banda de altitud (costa / valle / alta montaña)** sin fuga.
- **Ganancia estimada:** `+0.002` a `+0.004` sin entrenar ninguna red nueva.
- **Dependencia:** OOF de `SRAF36` en los 3 cortes oficiales (`2024050900`, `2024052500`, `2024060900`).

### 2. `v7` — GBDT tabular puro (`CatBoost` / `LightGBM` GPU) para `U`, `V` y `RH`
- **Problema actual:** todo el ensemble fuerte (`SRAF36`, `v4.3`, `v5`) son redes PyTorch + `Ridge` lineal. Las convoluciones suavizan demasiado los cambios bruscos en quebradas y valles.
- **Propuesta:** modelo 100% basado en árboles entrenado sobre `(lat, lon, dem, pendiente, orientación/aspect, GFS_local, GFS_lags ±6h, gradientes sinópticos, hora UTC)`.
- **Ventaja:** paradigma completamente ortogonal a las redes (`corr` esperada `~0.94–0.96`), ideal para exprimir diversidad en viento (`U/V`) y humedad (`RH`) dentro del blend.

### 3. `v8` — Transformer / Cross-Attention `GFS (17×13) → WRF (70×35)`
- **Problema actual:** interpolar GFS y aplicar convoluciones locales limita cómo un píxel de montaña recibe señal de sistemas sinópticos lejanos.
- **Propuesta:** cada uno de los `2,450` píxeles WRF (`70×35`, con embeddings de `DEM`, pendiente y orientación) actúa como *query* haciendo **cross-attention directa** sobre los `221` tokens del mapa GFS completo (`17×13` × lags temporales).
- **Ventaja:** un valle en Huaraz puede atender directamente un frente entrando desde el Pacífico o la Amazonía sin cuello de botella espacial.

---

## Track B — Optimización del modelo a producción y demo en Render *(PRIORIDAD ALTA — 65 pts)*

Objetivo: correr la inferencia del modelo en **Render** (plan gratuito: **512 MB RAM**, CPU compartida, sin GPU) de forma estable, rápida (< 1 s por consulta) y 100% fiel al modelo de Kaggle.

### 1. Selección y empaquetado del modelo para CPU
- [ ] **Definir el modelo oficial de la submission final** (ej. `v5_daily_trajectory` / `v6` o el ensemble final acordado con el equipo) y verificar que sus pesos pesen poco y sean descargables/versionables.
  - *Referencia:* `v5_daily_trajectory` pesa solo **~7.45 MB por seed** (24h en un solo forward pass).
- [ ] **Exportar el modelo PyTorch a ONNX (`opset 17`)** y validar equivalencia numérica contra PyTorch (`max_abs_diff < 1e-4`).
- [ ] **Evaluar cuantización dinámica (`FP16` / `INT8`)** si el peso o la RAM exceden el presupuesto de Render; comprobar que la métrica no degrade (`Δ < 0.0005`).
- [ ] **Evitar `torch` con CUDA en producción:** usar `onnxruntime` (~15 MB de dependencia) en lugar de `torch` (~2.5 GB con CUDA), para que el build de Render no falle por disco ni RAM.

### 2. Pipeline de inferencia y caché en vivo (`app/gfs_forecast.py`)
- [ ] **Caché por ciclo GFS (cada 6 horas):** descargar GFS desde Open-Meteo una sola vez por ciclo (`00/06/12/18 UTC`), correr el modelo sobre la grilla `70×35` y guardar el tensor resultado en memoria/disco (`gfs_cache.npz`).
- [ ] **Tiempo de respuesta objetivo:** `< 200 ms` en lecturas cacheadas (el usuario consulta cualquier coordenada, valle, nevado o ventana horaria instantáneamente sin re-correr el modelo).
- [ ] **Fallback offline:** guardar un pronóstico reciente empaquetado como respaldo por si Open-Meteo limita tráfico durante la evaluación del jurado.
- [ ] **Capa de producto alrededor del núcleo:** sumar índices de valor real para la Cordillera Blanca (riesgo de helada agrícola nocturna, sensación térmica / viento en alta montaña, alertas por localidad usando `DEM` + opcionalmente nubosidad de Open-Meteo fuera del núcleo del modelo).

### 3. Deploy en Render (checklist técnico)
- [ ] Crear `requirements-prod.txt` mínimo (`fastapi`, `uvicorn`, `onnxruntime`, `numpy`, `requests` / `streamlit` si es monolito).
- [ ] Agregar `render.yaml` (o `Dockerfile` multi-stage ligero sobre `python:3.11-slim`).
- [ ] Exponer endpoints mínimos:
  - `GET /health` (healthcheck y wake-up de Render).
  - `GET /forecast?lat=...&lon=...` (serie horaria 24–72h para un punto de la grilla `70×35`).
  - `GET /grid?hour=...&var=...` (mapa completo `70×35` para visualización en frontend).
- [ ] Medir **pico de RAM en local** (objetivo `< 300 MB` para tener margen bajo el límite de `512 MB` de Render Free).
- [ ] Probar cold start de Render y documentar URL pública de la demo.

---

## Track C — Entregables finales antes del Mar 8 Dic, 23:59

- [ ] **Integración `app/`:** conectar la interfaz con el modelo exacto de la submission final.
- [ ] **Reproducibilidad:** `README.md` raíz claro, `requirements.txt`, instrucciones paso a paso de entrenamiento e inferencia, link a pesos si superan límite de GitHub.
- [ ] **`REPORTE_PRODUCTO.md`:** responder de forma directa y con evidencia las 6 preguntas de la rúbrica.
- [ ] **Video pitch (≤ 5 min):** demo en vivo en Render + explicación de valor en la Cordillera Blanca + resumen técnico del modelo.
- [ ] **Verificación administrativa:** nombre del equipo en Kaggle (`ShadowBytes`) exactamente igual al registro en Luma / Forms.
