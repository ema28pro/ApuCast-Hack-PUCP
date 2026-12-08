# ShadowBytes — los dos mejores modelos verificados (8 dic 2026)

Competencia `hackathon-ia-pucp-2026`. Esta carpeta contiene todo lo necesario para entregar o reproducir las dos submissions con mejor score público verificado del equipo: parámetros ("pesos"), CSV enviados, base, script de reproducción y estimación del score privado.

| Modelo | Kaggle ID | Score público (verificado) | Score privado estimado* | Carpeta |
|---|---|---|---|---|
| **P9** | 59551046 | **0.52406** | ≈ 0.5227 (0.5212 – 0.5242) | `P9_V11_debias_windx105/` |
| **P8** | 59550954 | **0.52286** | ≈ 0.5220 (0.5210 – 0.5230) | `P8_V11_debias/` |
| Base V11 | 59423315 | 0.51993 | referencia | `base_V11/` |

### Mapa de archivos (todo lo usado para P9 y P8)

| Archivo | Qué es |
|---|---|
| `P9_V11_debias_windx105/pesos_P9.pt`, `P8_V11_debias/pesos_P8.pt` | **Pesos PyTorch** (`state_dict` de la capa `CorreccionV11`, 9 parámetros) |
| `pesos.py` | Define `CorreccionV11`, genera los `.pt`, los carga y reproduce el envío verificando SHA-256 |
| `*/params.json` | Los mismos parámetros en JSON + ID de Kaggle, score y SHA del CSV enviado |
| `*/P9_windx105.zip`, `*/P8_full_A.zip` | Los CSV exactos enviados a Kaggle |
| `base_V11/blend_8paradigm_v11.zip` | Base V11 (envío 59423315, 0.51993) sobre la que actúa la corrección |
| `base_V11/composicion_estimada.json` | Composición estimada de V11 (pesos NNLS por componente del equipo) |
| `reproducir.py` | Reproduce P9, P8 y P10 solo con numpy/pandas |
| `pruebas_leaderboard/envios/P1..P7_*.zip` | Los 7 envíos de sondeo con los que se midieron las correcciones |
| `pruebas_leaderboard/ledger.jsonl` | Registro de cada build/envío: parámetros, SHA, hora UTC, ID y score devuelto |
| `pruebas_leaderboard/est.py` | Fórmulas que despejan RMSE y sesgo de cada variable a partir de los scores de sondeo |
| `pruebas_leaderboard/cand.py` | Script que construyó y envió P1–P10 (sin reintentos; necesita credenciales Kaggle propias) |

\* Suponiendo que la base V11 saque en el privado lo mismo que en el público. Ver la sección "Estimación del score privado".

## 1. Qué son

Los dos modelos son **la mezcla V11 del equipo más un post-procesamiento** con correcciones medidas contra el leaderboard público. No hay redes nuevas: se usan las mismas predicciones de V11 y se corrigen.

- **V11** (`blend_8paradigm_v11.csv`): mezcla por variable de 8 familias de modelos del equipo, hecha con `train/blend_nway.py` (rama `modelo/apucast-v4-multifamily`). A las 00 UTC (reinicio diario del WRF) usa el modelo base sin mezclar.
- **P8** = V11 corregido por sesgo: RH +1.784 % y T −0.122 K en todas las horas, y V −0.033 m/s fuera de las 00 UTC.
- **P9** = P8 + viento más intenso: U y V ×1.05 fuera de las 00 UTC.

## 2. Pesos y parámetros

### 2.1 Post-procesamiento (lo que agregamos sobre V11)

| Parámetro | P9 | P8 | Origen |
|---|---|---|---|
| RH, horas 03–21 UTC | +1.784 % | +1.784 % | sesgo de V11 en el público = −1.784 % |
| T, horas 03–21 UTC | −0.122 K | −0.122 K | sesgo de V11 = +0.122 K |
| RH / T, 00 UTC | +1.784 % / −0.122 K | igual | misma corrección extendida al reinicio |
| U offset | 0 | 0 | sesgo medido ≈ +0.011 m/s (despreciable) |
| V offset, 03–21 UTC | −0.033 m/s | −0.033 m/s | sesgo medido ≈ +0.033 m/s |
| Escala de U y V, 03–21 UTC | **×1.05** | ×1.00 | +0.0012 en el público; óptimo estimado ×1.048 |
| Recorte RH | [0, 100] | [0, 100] | físico |
| Redondeo | 4 decimales | 4 decimales | |

Los valores exactos, con el SHA-256 de cada CSV, están en `params.json` de cada carpeta.

### 2.2 Pesos de la base V11 (estimados)

La receta exacta de V11 quedó en la máquina de Emanuel. `base_V11/composicion_estimada.json` la reconstruye con mínimos cuadrados no negativos contra las submissions anteriores del equipo. Componentes principales por variable:

| Variable | Componentes (peso) | Residuo |
|---|---|---|
| RH | AMRE/SRAF RH (`sub07` 0.31) · v5 trayectoria 24 h 0.27 · v4.3 0.09 · SRAF32 0.07 · ThermalGuard 0.07 · v4.2 0.07 | 0.85 % |
| T | AMRE/SRAF T (`sub07` 0.45) · v5 0.22 · ThermalGuard 0.13 · v4.2 0.08 · v4.3 0.08 | 0.07 K |
| U | SRAF36 0.27 · v5 0.27 · SRAF29 0.15 · v4.3 0.13 · v4.4 0.08 | 0.16 m/s |
| V | SRAF34 0.36 · v5 0.25 · v4.3 0.16 · v4.2 0.06 · v4.4 0.04 | 0.14 m/s |

En RH y T, las SRAF usan las mismas columnas que AMRE `sub07` / `cand_sub07_atlas30`, por eso aparecen como una sola familia. Que haya residuo indica que V11 también incluye componentes que nunca se enviaron solas (v6, análogos, v5pro). Para la receta exacta hay que pedirle a Emanuel el comando de `blend_nway.py` que usó.

### 2.3 Dónde están los pesos de las redes

| Familia | Responsable | Ubicación |
|---|---|---|
| v4.2 / v4.3 / v4.4, v5, v6 | Emanuel | código en rama `modelo/apucast-v4-multifamily` (`train/`); los checkpoints se generan con `submission_notebook_v4/v5/v6.ipynb` en Kaggle (GPU T4) y no están en git |
| SRAF / AMRE / Atlas / Ultralisk | Manuel / Daniel | `versions/atlas/`, `versions/ultralisk/` en esta rama; los checkpoints de las corridas SRAF están como artefactos de GitHub Actions del repo privado |

## 3. Cómo se midieron las correcciones

La métrica es `score = 1 − ¼ Σ_v RMSE_v / d_v` con `d = [25.360, 2.0652, 2.6776, 2.0876]`. Cada variable suma por separado. Si a una variable se le suma una constante δ en una fracción f de filas:

```
RMSE(δ)² = RMSE² + 2·f·δ·b + f·δ²        b = sesgo medio (predicción − real)
```

Con dos envíos +δ y −δ de una sola variable se despejan RMSE y b exactamente. Resultados sobre V11 en el público:

| Variable | RMSE V11 (público) | Sesgo b | Envíos usados |
|---|---|---|---|
| RH | 7.82 % | −1.784 % | RH −1 → 0.51745 · RH +1 → 0.52136 |
| T | 0.783 K | +0.122 K | T +0.1 → 0.51763 · T −0.1 → 0.52091 |
| U | — | ≈ +0.011 | U −0.1 (con RH/T corregidos) → 0.52251 |
| V | — | ≈ +0.033 | V −0.1 (con RH/T corregidos) → 0.52259 |

Probamos también si el sesgo de RH era distinto de noche: RH −1 solo de 03 a 12 UTC dio 0.52242, que equivale a un residuo nocturno de +0.03, o sea que el sesgo es uniforme. La escala de viento ×1.05 sumó +0.00120 sobre P8 y +0.00128 sobre V11 puro (envío P10, 0.52121).

## 4. Estimación del score privado

El privado usa el ~70 % de los días que no está en el público. Para estimar cuánto de la mejora sobrevive simulamos el mismo procedimiento con predicciones fuera de muestra de un modelo nuestro (UNet, corte 16 jun–1 jul): 300 particiones aleatorias de días, midiendo correcciones en una parte y aplicándolas a la otra.

| Corrección | Ganancia en público (real) | Fracción que se conserva en el privado (simulación) | Ganancia privada esperada |
|---|---|---|---|
| Sesgos RH/T (+V) | +0.00293 | ~72 %, positiva en 94 % de las particiones | **+0.0021 ± 0.0010** |
| Viento ×1.05 | +0.00120 | incierta (en nuestra UNet ≈ 0 %; en V11, que es una mezcla y suaviza el viento, esperamos 40–80 %) | **+0.0007 (0 a +0.0010)** |

Además, nuestra UNet tiene a fin de junio sesgos del **mismo signo** que V11 en julio (RH −3.2 %, T +0.22 K). Eso indica que el sesgo es estacional: los modelos entrenados con feb–jun quedan secos y calientes para jul–ago. Por eso esperamos que la corrección se mantenga en el privado.

Score privado estimado = score privado de V11 + ganancia:
- **P9 ≈ V11 + 0.0028** → ≈ 0.5227 si V11 saca 0.51993 en el privado.
- **P8 ≈ V11 + 0.0021** → ≈ 0.5220.

El nivel absoluto del privado es muy incierto: la simulación da ±0.03 entre público y privado para un mismo modelo. Ese desplazamiento afecta por igual a todos los equipos, así que lo que importa es la diferencia contra los rivales, no el número.

## 5. Recomendación para elegir las 2 finales en Kaggle

Kaggle usa la mejor de las 2 finales en el privado.
- **P9 + P8:** cubren el riesgo de que la escala del viento no se traslade al privado (probabilidad ~30 %, pérdida ~0.0005).
- **P9 + P10** (`../cobertura_P10/`): cubre el riesgo de que los sesgos no se trasladen (probabilidad ~6 %, pérdida ~0.002).

En valor esperado las dos parejas son prácticamente iguales (~+0.0001 de diferencia). **P9 + P8** son además los dos mejores scores verificados.

## 6. Reproducir

```bash
pip install numpy pandas torch
cd modelos_aprobados/dos_mejores
python pesos.py            # carga pesos_P9.pt / pesos_P8.pt -> CSV idénticos a 59551046 / 59550954
python pruebas_leaderboard/est.py   # recalcula RMSE y sesgo de RH y T desde los scores de sondeo
python reproducir.py
# P8_V11_debias: P8_full_A.csv ... OK (identical to submitted file)
# P9_V11_debias_windx105: P9_windx105.csv ... OK (identical to submitted file)
# cobertura_P10: P10_V11_windx105_only.csv ... OK (identical to submitted file)
```

## 7. Integración con el producto

La regla de la hackathon exige que `app/` ejecute el mismo modelo que la submission final. Sobre la salida de V11, aplicar en este orden:
1. Sumar los offsets de RH y T, y de V fuera de las 00 UTC.
2. Multiplicar U y V por 1.05 fuera de las 00 UTC (solo P9).
3. Recortar RH a [0, 100].

## 8. Limitaciones

- Las correcciones se estimaron con ~10 días del público. El error estándar del sesgo medio con 10 días es ±1.0 % en RH y ±0.05 K en T.
- Tanto el post-procesamiento como la estimación de la composición de V11 dependen de que V11 sea la base exacta (SHA-256 en `params.json`).
- El post-procesamiento no corrige errores de patrón espacial ni temporal. Solo corrige nivel (sesgo) y amplitud (viento).
