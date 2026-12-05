# Estrategias de Entrenamiento y Evolución (`train/`)

Guía rápida para el equipo con las arquitecturas, correcciones clave y resultados validados en el protocolo de **3 cortes cronológicos** (`May 16`, `Jun 1`, `Jun 16`, horas `% 3 == 0`) y en el **Leaderboard público de Kaggle**.

---

## 1. Evolución de resultados

| Versión | Estrategia principal | Backtest (3 cortes) | Kaggle Public LB |
| :--- | :--- | :---: | :---: |
| `v2` / `v3` | CNN starter + ResNet 2 capas (referencia inicial) | `0.4213` | `0.46485` |
| `v4.1` | 4 familias (`ResUNet` + `FNO32` + `ConvGRU` + `Ridge`), sin `GroupNorm` (EDSR), `SpatialFiLM` por píxel, base híbrida `GFS + clim` | `0.4526` | `0.49678` |
| `v4.2` | Ventana 24h (12 pasos + rango diurno), `BottleneckSelfAttention2D`, fix de centrado en pesos simplex (`T`), detección `00 UTC`, ponderación temporal | `0.4615` | `0.49901` |
| **`v4.3`** | Dinámica de fluidos `17×13` (divergencia, vorticidad, gradiente/advección), multi-paso `[t-1, t, t+1]` + Temporal TTA, especialista `wind_spec (U, V)` y **especialista dedicado `00 UTC`** + tabla LOFO | `0.4649` | **`0.50201`** |
| `v4.4` | + `SectorEOFMLP` (3 sectores de altitud × 28 modos EOF) + `KernelRidge` regional + 4× especialistas `00 UTC` | — | `0.50170` |
| **`v5`** | **Trayectoria diaria completa 24h (`DailyTrajectoryUNet`)**: 1 sola arquitectura Seq2Seq (BiGRU 24h + Atención Espacial/Temporal + residuo puro sobre `GFS_interp` + cabeza `00 UTC`) | `~0.4595` *(1 arq.)* | **`0.49880`** *(1 arq.)* |
| **`v6`** | `v5` 24h + `AnalogMemoryBank` (kNN sinóptico PCA) + `SynopticPixelRidge` + `StaticBias` + LOBO purgado (5 bloques) | **`0.4695`** | *~0.507 est.* |
| **Blend 2-way** | `SRAF36` (`0.51237`) + `v4.3` (`0.50201`), `00 UTC` congelado | — | **`0.51420`** |
| **Blend 3-way** | **`SRAF36` + `v4.3` + `v5`** (`RH 74/14/12`, `T 78/11/11`, `UV 68/17/15`, `00 UTC` congelado) | — | **`0.51612` (#10)** |

---

## 2. Hallazgos y correcciones clave que marcaron diferencia

1. **Eliminar `GroupNorm` (principio EDSR):** `GroupNorm` restaba la media espacial de cada mapa y borraba la anomalía térmica regional (`T` caía `-0.06`). Al quitarlo + usar `SpatialFiLM` por píxel, `T` saltó `+0.064`.
2. **Hora `00 UTC` (reinicio diario WRF):** en `train.npz` es solo 4.2 % (1/24), pero en Kaggle pesa 12.5 % (1/8) y tiene física de condición inicial (`skill ~0.85`). Un especialista dedicado a `00 UTC` fue el **#1 mayor aporte LOFO (`+0.00318`)**.
3. **Fix numérico en calibración simplex (`T` en Kelvin):** sin centrar y escalar por variable antes del QP, `T` (~285 K) quedaba estancado en pesos uniformes. Centrar por variable desbloqueó `+0.008` a `+0.012`.
4. **Limpieza de memoria en Kaggle (fix OOM):** liberar `model`, `ema`, `optimizer` y `scaler` con `gc.collect()` + `torch.cuda.empty_cache()` entre familias evitó caídas del kernel en T4.
5. **Descartar días parciales (`< 8 h` válidas) en `v5`/`v6`:** evita entrenar el modelo diario 24h sobre días casi vacíos rellenados artificialmente.
6. **Diversidad real entre paradigmas:** mezclar arquitecturas ortogonales (`SRAF36` + `v4.3` 5-familias + `v5` 24h Seq2Seq con residuo puro GFS) dio **`+0.00375`** sobre el mejor modelo del equipo.
7. **Semillas eficientes:** usar `BACKTEST_SEEDS = (0,)` para iterar 3× más rápido en validación y `FINAL_SEEDS = (0, 1, 2)` solo en `train_full`.

---

## 3. Mapa de archivos en `train/`

| Archivo | Uso |
| :--- | :--- |
| `submission_notebook_v4.ipynb` | Notebook autocontenido de `v4.4` (6 familias + LOFO + 4× `00 UTC`) listo para Kaggle GPU T4. |
| `submission_notebook_v5.ipynb` | Notebook autocontenido de `v5` (`DailyTrajectoryUNet` 24h Seq2Seq, ~7.45 MB/semilla). |
| `submission_notebook_v6.ipynb` | Notebook autocontenido de `v6` (`v5` + `AnalogMemoryBank` + `Ridge` + `StaticBias` + LOBO purgado). |
| `apucast_v4_features.py` | Features topográficos (12 canales, TPI multiescala), ciclo 24h y dinámica de fluidos `17×13`. |
| `apucast_v4_models.py` | `ResUNetMultiStep`, `FNO2DResNet`, `TemporalConvGRUNet`, `WindSpecialistNet`, `SectorEOFMLP`, `SynopticPixelRidge`. |
| `apucast_v4_train.py` | Pipeline CLI reproducible de `v4` (backtest 3 cortes, LOFO y `train_full`). |
| `v5_daily_trajectory.py` | Pipeline CLI de `v5` (agrupación diaria 24h, filtro `< 8 h`, diagnóstico por hora UTC). |
| `v6_components.py` | Componentes rápidas en CPU (`AnalogMemoryBank`, `StaticBias`, blending simplex). |
| `blend_team.py` | Script auditado para mezclar CSVs del equipo con verificación de IDs, nulos, correlación y `--freeze-00utc`. |
| `diagnostico_ceiling.py` | Auditoría de huecos temporales y techo del dataset. |

*(Utilidades de notificación Discord y descarga `.zip` en [`../utils/`](../utils/README.md)).*

---

## 4. Comandos rápidos

```powershell
# Mezclar dos CSVs del equipo (ejemplo: SRAF36 + candidato)
python train/blend_team.py `
  --base ruta\SRAF36_ComplementaryWind.csv `
  --cand ruta\v4_3_fluid_wind_00utc_tta.csv `
  --w-rh 0.15 --w-t 0.12 --w-u 0.20 --w-v 0.20 `
  --freeze-00utc `
  --out experiments\team_blend.csv
```

En Kaggle, importar cualquiera de los `submission_notebook_v*.ipynb` con **GPU T4 x2** y ejecutar **Run All**.
