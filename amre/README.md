# AMRE · downscaling GFS (27 km) → WRF (3 km)

Código de entrenamiento e inferencia de la línea AMRE (equipo ShadowBytes), Hackathon IA PUCP 2026.
Usa **solo la data oficial** de la competencia (no incluida): copiar `train.npz`, `test.npz`, `static.npz` y
`sample_submission.csv` en `amre/data/raw/`.

## Piezas
| Archivo | Qué hace |
|---|---|
| `scripts/common.py` | Carga, métrica oficial y particiones cronológicas |
| `scripts/amre_train.py` | Motor: kernel ridge por zonas, MLP sobre EOF por zonas y redes; checkpoints |
| `scripts/kaggle_ctl.py` | Lanza el motor como kernel privado en Kaggle (GPU) |
| `scripts/final.py` | Ensamble con pesos por variable y hora |
| `scripts/init_hour.py`, `init_hour2.py`, `apply_init.py` | Modelo dedicado a las 00 UTC (reinicio diario de WRF) |
| `scripts/init_plus.py`, `init_final.py` | Versión mejorada de las 00 UTC aplicada al mejor envío del equipo |

## Resultados (leaderboard público)
- `sub07` (ensamble AMRE propio): 0.50933
- Hallazgo principal: WRF se reinicia a las 00 UTC; el modelo dedicado sumó +0.006.
- `final_D01_00best`: 0.52506. Parte del envío `D01` del equipo (se genera con el código de las otras ramas) y
  cambia solo las filas de las 00 UTC con `scripts/init_final.py`.

## Nota de reproducibilidad
Los scripts que combinan modelos esperan las predicciones que genera `amre_train.py` (carpetas `kaggle_output/` y
`results/`, no incluidas). `init_final.py` y `blend_team_final.py` esperan el CSV del equipo en `external/`.
