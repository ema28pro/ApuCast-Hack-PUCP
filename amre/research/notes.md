# Investigación y hallazgos (no repetir)

## Fuentes (30-11-2026)
- Carhuancho et al. 2025, doi 10.1016/j.aiig.2025.100143: **texto no accesible** (403 / anti-bot). Solo un resumen de buscador: ConvLSTM que emula WRF en Andes (T, humedad, viento). No verificado.
- Höhlein et al. 2020, DeepRU (U-Net residual para viento): https://arxiv.org/abs/2008.12257 — visto solo en resultados de búsqueda.
- Dujardin & Lehning, Wind-Topo (descriptores topográficos). Visto solo en resultados.
- CorrDiff (media U-Net + difusión): descartado; la difusión no ayuda a minimizar RMSE y es cara.
- Repo GFS→WRF 3 km equivalente: no encontrado en una búsqueda.

## Datos (`scripts/analyze.py` → `results/eda.json`)
- Train 2935 h (18 feb–30 jun, huecos), test 792 h (2 jul–4 ago), 264 horas evaluadas. Sin NaN.
- Orientación confirmada: GFS fila 0 = norte; WRF/DEM fila 0 = sur.
- corr(DEM, T media) = -0.93.
- Deriva estacional: RH media 81% (mar–abr) → 61% (jun); test ≈ junio. La climatología antigua es mala base en RH.
- Constantes de la métrica: dadas por el usuario; verificar en la página de Kaggle. El baseline usa RMSE de climatología local.

## Resultados CPU (score oficial, folds may_a/may_b/jun_a)
- Climatología 0.32/0.22/0.06; GFS + sesgo por hora 0.39/0.34/0.32.
- Ridge por píxel (t, t±3): media ≈0.42.
- CNN baseline reproducida: jun_a 0.4307, holdout 0.4409 (mejor época, algo optimista).
- Kernel ridge con todo el campo GFS: lineal 0.452, RBF 0.456, mixto 0.4564 (media dev). **Mejor hasta ahora.**
- Lección: el contexto espacial global del GFS aporta más que la no linealidad local.
