# Reporte del producto · ShadowBytes (ApuCast)

**Integrantes:** Emanuel López Franco, Manuel Vilcazan Mendoza, Arthur, Daniel Lazaro
**Producto:** https://apucast.vercel.app (API: https://apucast-api.onrender.com · Modelo: https://apucast-model.onrender.com)
**Video pitch:** `[pegar link al video pitch]`

---

## 1. ¿Qué modelo o arquitectura usaron?

Construimos un sistema de downscaling climático de dos etapas (`D01_seguro`), entrenado exclusivamente con la data oficial de la competencia (`train.npz`, `static.npz`) y validado con cortes cronológicos estrictos (`O1`, `O2`, `O3`, nunca splits aleatorios):

1. **Base calibrada `P9` (`0.52406`):** sobre el ensamble multi-familia **`V11`** (`DailyTrajectoryUNetV11` de trayectoria diaria 24 h UTC + relieve DEM y gradientes topográficos, `0.51993`), aplicamos la capa de calibración estacional `P9_V11_debias_windx105` (`RH +1.784 %`, `T −0.122 K`, `V −0.033 m/s` y amplitud de viento `U, V × 1.05` fuera de `00 UTC`).
2. **Mezcla ganadora `D01_seguro` (`0.52502`) + reinicio `00 UTC` (`final_D01_00best`, `0.52506`):** en Kaggle combinamos `P9` con un ensamble propio de **11 redes Residual UNet** (`F01–F05`, ventanas temporales `±6 h` / `±12 h`, 8 canales topográficos derivados del DEM y pesos EMA; publicados en el Release [`v1.0.0-d01`](https://github.com/ema28pro/ApuCast-Hack-PUCP/releases/tag/v1.0.0-d01)) desplazado a la media calibrada de `P9` en horas no-`00 UTC` (`U: 82/18`, `V: 84/16`, `T: 83/17`, `RH: 100% P9`), más un modelo dedicado AMRE para el reinicio diario de WRF a las `00 UTC` (`init_final.py`, que eleva el score a **`0.52506`**).
3. **Despliegue ligero en producción (`models/production/`, `18.67 MB`):** dado el límite de `512 MB` RAM de Render Free (CPU), el servidor en vivo corre una versión optimizada en **ONNX Runtime INT8** del mismo núcleo: `V11` (3 snapshots INT8) + calibración exacta `P9` + 1 semilla representativa de la Residual UNet (`F01_unet_reg` seed 0) mezclada con los pesos de `D01_seguro` (error de cuantización `MAE = 0.08 °C` en `T`, `0.31 %` en `RH`, `0.06 m/s` en viento y `0.0076` en UNet `F01`).

| | |
|---|---|
| Arquitectura | **Kaggle (`final_D01_00best`):** ensamble `V11 + P9 + 11 Residual UNets (F01–F05) + 00 UTC AMRE`<br>**Producto en vivo:** versión ligera ONNX INT8 del mismo núcleo (`V11 + P9 + UNet F01 seed 0`, pesos `D01_seguro`) |
| Parámetros / tamaño de los pesos | `156.11 MB` PyTorch fp32 en Release [`v1.0.0-d01`](https://github.com/ema28pro/ApuCast-Hack-PUCP/releases/tag/v1.0.0-d01) · `18.67 MB` ONNX INT8 en `models/production/` |
| Score en el leaderboard público | **`0.52506`** (`final_D01_00best`; `0.52502` en `D01_seguro` y `D02`; `0.52406` en `P9`; `0.51993` en `V11`) |
| Score en validación local | `0.4811` backtest cronológico `O3` (ensamble UNet); ganancia validada en 300 particiones temporales (+0.0021 a +0.0028) |
| Tiempo de inferencia (48 h de pronóstico) y hardware | `~40 s` en CPU local (`~110 s` en 0.1 vCPU de Render Free) para las 48 h completas; servido al usuario en **`< 30 ms`** desde caché RAM refrescado cada 6 h |

---

## 2. ¿Para quién es y qué problema le resuelve?

**Usuario protagonista:** agricultores y pequeños productores del Callejón de Huaylas y la Cordillera Blanca (papa, maíz, quinua en Huaraz, Carhuaz, Yungay, Caraz, Chavín y anexos altos).

Hoy un agricultor depende de apps de clima globales (~27 km por celda) que promedian el fondo templado del valle con la ladera fría de la quebrada: la app puede marcar `6 °C` (sin aviso) mientras en su parcela ocurre una helada de `−1 °C` que quema el sembrío de papa, o no avisar de ráfagas encajonadas (`≥ 29 km/h`) que desperdician la fumigación por deriva. Con **ApuCast**, el agricultor ubica su parcela o pueblo en 2 toques y decide **antes del anochecer** si activar riego preventivo/cobertura/humo, si posponer la fumigación o si revisar su cultivo contra la *rancha* (*Phytophthora infestans*).

---

## 3. ¿Cuál es la propuesta de valor del producto?

**ApuCast** lleva pronósticos con precisión de **3 km** (donde antes solo había mapas globales de 27 km) a una interfaz tan simple como una app de clima móvil, traduciendo los números meteorológicos en **decisiones agrícolas concretas y boletines hablados y compartibles por WhatsApp en Español y Quechua Ancashino**.

Esto permite anticipar heladas nocturnas, evitar pérdidas de agroquímicos por viento y compartir alertas comunitarias en menos de 10 segundos desde cualquier teléfono, gratis y sin instalar aplicaciones.

---

## 4. ¿Por qué tu producto es diferente a algo usual?

- **Diseñado para el campo, no para meteorólogos:** interfaz minimalista sin menús recargados ni jerga técnica; panel móvil compacto (~25% de pantalla) con tira horaria intuitiva y alerta principal en lenguaje cotidiano.
- **Boletín bilingüe Español + Quechua Ancashino (Audio + Imagen y texto para WhatsApp):** con 1 toque la alerta se lee en voz alta (Web Speech API, gratis y offline) o se genera al vuelo una **tarjeta PNG (`1080×1180`) + texto bilingüe** con vocabulario agrícola real del Callejón de Huaylas (*qasa*, *sinchi wayra*, *rancha qishay*, *tsapay*) lista para reenviar al grupo de WhatsApp de la comunidad.
- **Transparencia científica en 1 clic (`ⓘ`):** sin estorbar al agricultor, dos íconos discretos `ⓘ` permiten al técnico o jurado inspeccionar en vivo la **gráfica comparativa de 24 h (`ApuCast 3 km vs. GFS 27 km` con `Δ °C`)** y la **fórmula + umbrales oficiales** de cada capa del mapa (SENAMHI, Escala Beaufort OMM, Criterio Hutton y NWS-NOAA).

---

## 5. ¿Cómo usa el producto la salida de tu modelo?

Flujo completamente automatizado punta a punta:

1. **Ingesta GFS en vivo:** cada 6 horas, el Contenedor 1 (`apucast-api`) descarga la grilla GFS de 48 h desde Open-Meteo (`17×13×4`: `RH`, `T`, `U`, `V`).
2. **Inferencia IA de 3 km (`D01_seguro`):** envía la trayectoria al Contenedor 2 (`apucast-model`), que ejecuta en **ONNX Runtime INT8** `V11 + P9 + UNet F01` con el relieve `DEM 70×35` y devuelve las 48 matrices de `70×35×4` a 3 km.
3. **Motor de riesgo y alertas (`risk_engine.py`):** sobre la serie de 3 km calcula sensación térmica (**NWS-NOAA**), alertas de helada (**SENAMHI**), viento de fumigación (**Beaufort OMM**), riesgo de rancha (**Criterio Hutton**: `T_mín ≥ 10 °C` y `≥ 6 h` con `RH ≥ 90%`) e índice compuesto `0–100`, almacenando todo en caché RAM (`< 30 ms` por consulta).
4. **Visualización y respaldo:** el frontend (`MapLibre GL JS` 2D/3D en Vercel) renderiza 5 capas interactivas (**Temp. + Viento**, **Temperatura**, **Viento**, **Humedad**, **Riesgo agrícola**), compara contra el GFS 27 km en el gráfico `ⓘ` y, si el usuario está en otra región del Perú fuera de Áncash, activa automáticamente el respaldo con Open-Meteo informando que aún no hay cobertura de alta precisión allí.

---

## 6. Limitaciones y próximos pasos

- **Dominio geográfico actual (Cordillera Blanca, `70×35` celdas de 3 km):** el modelo fue entrenado exclusivamente con simulaciones WRF del proyecto AIRE-ANDINO sobre Áncash. Aunque las entradas de inferencia —pronóstico global GFS (Open-Meteo) y relieve DEM (SRTM/Copernicus)— existen gratis para todo el Perú, la arquitectura actual incorpora parámetros fijos por píxel (p. ej. `hour_bias`, `static_emb` y ejes PCA locales de viento del Callejón de Huaylas) que maximizan precisión en Áncash pero impiden trasladarla directamente a otra región sin recalibración.
- **Próximo paso para escalar a todo el Perú (Cusco, Puno, Arequipa, etc.):** entrenar una variante 100% agnóstica a la ubicación (alimentada únicamente por `GFS + DEM + pendiente/orientación`, sin sesgos fijos por píxel) y validarla/calibrarla con nuevas simulaciones WRF o estaciones de SENAMHI de cada cuenca andina.
- **Limitaciones metodológicas de alertas:** el índice compuesto `0–100` es un indicador heurístico propio para visualización multi-amenaza; las alertas detalladas siguen criterios documentados (SENAMHI para heladas, Escala Beaufort OMM para viento, NWS/Environment Canada para Wind Chill y Criterio Hutton para rancha — ver [app/backend/METODOLOGIA_ALERTAS.md](app/backend/METODOLOGIA_ALERTAS.md)).
