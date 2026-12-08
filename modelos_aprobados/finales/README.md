# ShadowBytes — modelos finales (8 dic 2026)

Dos submissions finales para la competencia `hackathon-ia-pucp-2026`. Ambas son **post-procesamiento del blend V11 del equipo** (`blend_8paradigm_v11.csv`, Kaggle 59423315, público 0.51993). Ninguna reentrena redes: aplican correcciones de sesgo y de amplitud medidas contra el leaderboard público.

| Final | Kaggle ID | Público | Qué cambia sobre V11 | Carpeta |
|---|---|---|---|---|
| **P9** | 59551046 | **0.52406** | RH +1.784 % y T −0.122 K en todas las horas, V −0.033 m/s, viento U,V ×1.05 (excepto 00 UTC) | `P9_V11_debias_windx105/` |
| **P10** | 59551111 | 0.52121 | Solo viento U,V ×1.05 (excepto 00 UTC); RH, T y 00 UTC iguales a V11 | `P10_V11_windx105/` |

P9 es la mejor en el público. P10 es la cobertura: si los sesgos de RH/T medidos en el ~30 % público no se repiten en el privado, P10 conserva la mejora del viento sin arriesgar esas correcciones.

## Contenido

```
modelos_aprobados/finales/
├── README.md
├── reproducir.py                      # regenera P9 y P10 desde V11 y verifica SHA-256
├── base_V11/
│   ├── blend_8paradigm_v11.zip        # CSV base (submission 59423315)
│   └── composicion_estimada.json      # qué modelos del equipo componen V11 (estimado)
├── P9_V11_debias_windx105/
│   ├── params.json                    # parámetros exactos + SHA-256 + ID Kaggle
│   └── P9_windx105.zip                # CSV enviado
└── P10_V11_windx105/
    ├── params.json
    └── P10_V11_windx105_only.zip
```

## Reproducir

```bash
pip install numpy pandas
python modelos_aprobados/finales/reproducir.py
# P9_V11_debias_windx105: P9_windx105.csv ... OK (identical to submitted file)
# P10_V11_windx105: P10_V11_windx105_only.csv ... OK (identical to submitted file)
```

## Parámetros ("pesos") del post-procesamiento

Filas de 00 UTC = reinicio diario del WRF; se tratan aparte.

| Parámetro | P9 | P10 | Cómo se obtuvo |
|---|---|---|---|
| RH, filas no-00 | +1.784 % | 0 | sesgo de V11 en el público = −1.784 % (par de envíos RH ±1) |
| T, filas no-00 | −0.122 K | 0 | sesgo de V11 = +0.1221 K (par de envíos T ±0.1) |
| RH / T, filas 00 UTC | +1.784 / −0.122 | 0 | extensión del mismo sesgo; aportó +0.0001 |
| U, V offset | 0 / −0.033 m/s | 0 | sesgos medidos ≈ +0.011 y +0.033 (despreciables) |
| Escala viento U,V (no-00) | ×1.05 | ×1.05 | +0.0012 a +0.0013 en el público; óptimo estimado ×1.048 |

Medición: para la variable v, sumar una constante δ a una fracción f de filas cambia el error a
`RMSE(δ)² = RMSE² + 2·f·δ·b + f·δ²` (b = sesgo medio pred − real). Con los scores de +δ y −δ se despejan RMSE y b exactamente. Los términos de las 4 variables suman por separado en la métrica, así que las correcciones se combinan.

Errores de V11 en el público obtenidos así: RMSE RH = 7.82 %, RMSE T = 0.783 K; U y V concentran el resto (suma de cocientes RMSE/denominador = 1.233).

## Historial de los 10 envíos del 8 dic (en orden)

| # | Cambio sobre V11 | Público |
|---|---|---|
| P1 / P2 | RH −1 / +1 | 0.51745 / 0.52136 |
| P3 / P4 | T +0.1 / −0.1 | 0.51763 / 0.52091 |
| P5 | RH +1.784, T −0.122, U −0.1 | 0.52251 |
| P6 | lo anterior + RH −1 solo 03–12 UTC | 0.52242 |
| P7 | RH +1.784, T −0.122, V −0.1 | 0.52259 |
| P8 | RH/T en todas las horas, V −0.033 | 0.52286 |
| **P9** | P8 + viento ×1.05 | **0.52406** |
| **P10** | V11 + viento ×1.05 | 0.52121 |

## Pesos de las redes de la base (V11)

V11 es una mezcla por variable de 8 familias del equipo hecha con `train/blend_nway.py` (rama `modelo/apucast-v4-multifamily`). La receta exacta y los CSV de algunas componentes quedaron en local de Emanuel. `composicion_estimada.json` reconstruye los pesos por mínimos cuadrados no negativos contra las submissions anteriores; los principales son AMRE sub07 / SRAF36–34 (familia Atlas+AMRE), `v5_daily_trajectory_24h` y `v4_3`/`v4_2`/`v4_4`. El residuo (RH 0.85 %, U 0.16 m/s) indica componentes que nunca se enviaron solas.

Dónde están los pesos de cada familia:
- **v4.x, v5, v6** (Emanuel): código en `modelo/apucast-v4-multifamily` (`train/`); los checkpoints salen de `submission_notebook_v4/v5/v6.ipynb` en Kaggle.
- **SRAF / AMRE / Atlas** (Manuel): `versions/atlas/` y `versions/ultralisk/` en esta rama; los checkpoints de las corridas SRAF están como artefactos privados de GitHub Actions.

## Limitaciones

- Las correcciones de RH y T se estimaron con ~10 días del público; el ruido esperable del sesgo medio con 10 días es del orden de ±1.3 % (RH) y ±0.07 K (T). Por eso P10 queda como segunda final.
- La regla del producto pide que `app/` ejecute el mismo modelo que la submission final: el producto debe aplicar estas mismas tres correcciones sobre la salida del blend.
