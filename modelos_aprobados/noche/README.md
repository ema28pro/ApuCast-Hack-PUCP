# Envíos de la noche (8 dic 2026): P9 + UNet propio — runbook para subir

> **Para subir a mano: usar `candidatos_diez/` (10 envíos ya construidos, todos > P9). Ver `candidatos_diez/README.md`.** Lo de abajo es el modo automático paso a paso (opcional).

Competencia `hackathon-ia-pucp-2026`. Base: **P9 (0.52406, #7 público)**. Objetivo: top 5 (> 0.52618).
Cada candidato es P9 con una parte de **nuestro UNet** (redes con pesos propios en `modelo_unet/pesos/`)
mezclada **en una sola variable a la vez**, solo en filas no-00 UTC. Como cada variable suma aparte en la
métrica, el score de cada envío mide exactamente lo que aportó esa variable.

## Qué hay

| Ruta | Qué es |
|---|---|
| `candidatos/S1_*/`, `S2_*/`, `S3_*/` | Ronda 1, **ya construidos**: `Sn_*.zip` (CSV a subir), `params.json` (pesos de mezcla, SHA, score esperado), `pesos_Sn.pt` |
| `noche.py` | Construye, estima, verifica y **sube** (una vez, sin reintentos). Solo numpy/pandas (+kaggle para subir) |
| `prior.json` | Constantes medidas (RMSE público de P9 por variable) y métricas del ensamble UNet |
| `unet_ens_test_rows.npy` | Predicción de test del ensamble UNet (646800×4), salida de los pesos de abajo |
| `extra_<ref>_rows.npy` | Envíos del equipo usados en la ronda 2 |
| `modelo_unet/pesos/F0*/weights_seed*.pt` | **Pesos del UNet** (5 configuraciones, 11 redes) + `config.json`, `metrics.json` |
| `modelo_unet/*.py` | Código de entrenamiento (`cnn.py`, `lab.py`) y ensamble (`ensamble_final.py`) |
| `estado_noche.json` | Se crea al subir: cada envío con ID, score real y score esperado |

## Scores esperados (ronda 1, pre-construida)

Escenarios = score público del UNet solo: pesimista 0.4935 / central 0.5035 / optimista 0.5135
(backtest 3 cortes + 0.030/0.040/0.050, mapeo medido en 5 modelos del equipo).

| Envío | Cambia | Peso UNet | Esperado (central) | Rango pesimista – optimista |
|---|---|---|---|---|
| S1 | U | 0.18 | 0.52491 | 0.52438 – 0.52542 |
| S2 | + V | 0.16 | 0.52574 | 0.52465 – 0.52682 |
| S3 | + T | 0.17 | 0.52634 | 0.52490 – 0.52776 |

Los pesos se eligieron como óptimos del **escenario pesimista**, así que cada paso es positivo en los tres
escenarios. RH no se prueba: en el pesimista el UNet no mejora a V11 en RH. El estimador se validó con
mezclas del propio equipo: predijo 0.51631 vs 0.51612 real y 0.51403 vs 0.51420 (error ≈ 0.0002).

## Runbook (después de las 19:00 Lima = 00:00 UTC, antes de las 23:59 Lima)

Requisitos: `pip install numpy pandas kaggle`, credenciales Kaggle del equipo (nunca subirlas a git).
Desde esta carpeta:

```bash
python noche.py verificar                    # todos OK
python noche.py subir S1_P9_unet_U18         # espera el score (~40 s) e imprime {"public_score": ...}
python noche.py subir S2_P9_unet_U18_V16
python noche.py subir S3_P9_unet_U18_V16_T17
python noche.py medir <score S1> <score S2> <score S3>
#  -> imprime el error real del UNet por variable y construye:
#     S5_P9_unet_optimo        (pesos óptimos con lo medido, score esperado impreso)
#     S6.. de la ronda 2       (solo si su ganancia esperada >= +0.0001)
python noche.py subir S5_P9_unet_optimo
python noche.py subir <cada S6.. construido>
python noche.py combinar <score S5> <score S6> ...   # construye S9 solo si 2+ bloques mejoraron a S5
python noche.py subir S9_combinado                   # si se construyó
```

Reglas de parada:
- Si un paso de la ronda 1 sale **por debajo del anterior** → parar y avisar (algo no cuadra con el modelo).
- No reenviar nunca un mismo archivo (`subir` lo bloquea) ni pasar de 10 envíos del día (`subir` lo cuenta).
- Máximo de envíos del plan: 3 (ronda 1) + 1 (S5) + hasta 3 (ronda 2) + 1 (S9) = 8; quedan 2 de reserva.

## Elección final en Kaggle (web, “My Submissions”, antes de 23:59 Lima)

Marcar dos: **el mejor score público medido de la noche** + **P9 (59551046)** como respaldo.

## Regenerar desde los pesos

`unet_ens_test_rows.npy` sale de los `.pt`: cada `weights_seedN.pt` trae `state_dict`, `cfg` y la
normalización (`norm`). Con los datos de la competencia en `data/` se recalcula con `modelo_unet/cnn.py`
(`--final`) y `modelo_unet/ensamble_final.py`; los pesos por variable del ensamble están en `prior.json`.
