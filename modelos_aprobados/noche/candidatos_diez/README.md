# Los 10 envíos de la noche (para subir a mano)

Competencia `hackathon-ia-pucp-2026` · referencia **P9 = 0.52406** (#7), **P8 = 0.52286** · top 5 hoy = 0.52618.
Todos ya están construidos y verificados. **Los 10 superan a P9 (y por tanto a P8) en el score esperado de
los tres escenarios**, incluido el pesimista.

## Qué subir

Cada carpeta `Dnn_*/` tiene la misma estructura que P9/P8:

| Archivo | Qué es |
|---|---|
| `Dnn_*.zip` | **El archivo a subir a Kaggle** (contiene `Dnn_*.csv`, 646 800 filas, columnas id,RH,T,U,V) |
| `params.json` | Pesos de mezcla por variable, SHA-256 del CSV, scores esperados |
| `pesos_Dnn.pt` | Los mismos pesos de mezcla como archivo PyTorch (`pesos_mezcla` por variable) |

Orden sugerido de subida (de más seguro a más ambicioso): **D01 → D10**. Mensaje sugerido: el nombre de la carpeta.

| # | U | V | T | RH (envío 59423568) | Esperado pesimista | **Central** | Optimista | sha256 (inicio) |
|---|---|---|---|---|---|---|---|---|
| D01_seguro | 0.18 | 0.16 | 0.17 | — | 0.52490 | **0.52634** | 0.52776 | `31dc116aab81` |
| D02 | 0.22 | 0.20 | 0.20 | — | 0.52486 | **0.52662** | 0.52836 | `90369b20cb86` |
| D03 | 0.25 | 0.22 | 0.22 | — | 0.52479 | **0.52675** | 0.52869 | `1fc4a78afd12` |
| D04 | 0.28 | 0.26 | 0.24 | — | 0.52465 | **0.52688** | 0.52909 | `c03e788257e0` |
| D05 | 0.30 | 0.28 | 0.25 | — | 0.52454 | **0.52693** | 0.52928 | `069ed1176e71` |
| D06_RH | 0.18 | 0.16 | 0.17 | 0.20 | 0.52528 | **0.52672** | 0.52814 | `c50dd87d574b` |
| D07_RH | 0.22 | 0.20 | 0.20 | 0.20 | 0.52524 | **0.52700** | 0.52874 | `865d3c45b7a6` |
| D08_RH | 0.25 | 0.22 | 0.22 | 0.20 | 0.52517 | **0.52713** | 0.52907 | `1ee469c73778` |
| D09_RH | 0.28 | 0.26 | 0.24 | 0.20 | 0.52503 | **0.52726** | 0.52947 | `c87520e03d15` |
| D10_RH | 0.30 | 0.28 | 0.25 | 0.20 | 0.52492 | **0.52731** | 0.52966 | `c126768a8d39` |

Columnas U/V/T = fracción del **UNet propio** mezclada con P9 en esa variable (filas no-00 UTC; las filas
00 UTC son idénticas a P9). RH = fracción del envío del equipo 59423568 mezclada en RH.

## Cómo se construyen (y cómo leer los resultados)

`prediccion = (1 − w)·P9 + w·Modelo'`, por variable, donde `Modelo'` es el UNet (o 59423568) desplazado a la
misma media que P9, así que la corrección de sesgo de P9 se conserva.

- **UNet**: ensamble de 11 redes (5 configuraciones), pesos en `../modelo_unet/pesos/`, backtest O3 0.4811.
- **Score esperado**: `RMSE(w)² = A² + w(B² − A² − D²) + w²D²` por variable (A = RMSE público de P9 medido
  con sondas, D = diferencia P9–modelo en test, B = error público del modelo). Validado con mezclas del equipo:
  0.51631 previsto vs 0.51612 real, 0.51403 vs 0.51420.
- **Escenarios**: score público del UNet solo = backtest 3 cortes + 0.030 / 0.040 / 0.050 (pesimista / central /
  optimista; el equipo midió +0.037 a +0.044 en 5 modelos). En RH, el modelo del equipo lleva +2 % de margen.
- **Más peso al UNet (D01→D05)** = más ganancia si el UNet rinde como en el central, menos colchón si rinde como
  el pesimista. **D06–D10** suman RH del envío 59423568 (ganancia estimada +0.0004; es la parte menos medida).

Lectura rápida de los resultados: si D05 > D01, el UNet rinde mejor que el pesimista y conviene la elección
de más peso; si D06 > D01, la parte RH funciona.

## Elección final en Kaggle (antes de 23:59 Lima)

Marcar **el mejor score público de los 10** y, como respaldo, **D01_seguro** (o P9, 59551046, si alguno de
los 10 saliera por debajo de 0.52406).

## Verificar / reconstruir

```bash
cd modelos_aprobados/noche
python noche.py verificar     # (verifica candidatos/ S1-S3)
python diez.py                # reconstruye los 10 desde P9 + unet_ens_test_rows.npy y verifica SHA
```
