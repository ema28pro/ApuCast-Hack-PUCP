# Reporte del producto · ShadowBytes

**Integrantes:** [COMPLETAR: nombres]
**Producto:** https://apucast.vercel.app
**Video pitch:** [COMPLETAR: link]

---

## 1. ¿Qué modelo o arquitectura usaron?

El producto usa **DailyTrajectoryUNetV11**, una red tipo U-Net con bloques residuales que predice las 24 horas del día en una sola pasada a partir del pronóstico GFS (17×13, humedad, temperatura y viento U/V), el relieve y campos derivados del propio GFS (divergencia, vorticidad, advección y gradientes). Entrega mapas de 70×35 a 3 km.

La entrega de Kaggle es un **ensamble de varios modelos, entre ellos V11**, entrenados solo con la data oficial. La validación fue cronológica (nunca con mezcla aleatoria de horas). Un hallazgo propio mejoró el resultado: la simulación WRF se reinicia cada día a las 00 UTC, por lo que esa hora se predice con un modelo dedicado.

| | |
|---|---|
| Arquitectura | DailyTrajectoryUNetV11 (producto); ensamble (Kaggle) |
| Parámetros / tamaño de los pesos | [COMPLETAR] |
| Score en el leaderboard público | Ensamble: 0.52502 · V11 solo: 0.50022 |
| Score en validación local | [COMPLETAR: valor de V11] |
| Tiempo de inferencia y hardware | Unos 114 s por actualización del pronóstico (medido el 8-dic), CPU en Render, ONNX Runtime; la app responde desde caché |

## 2. ¿Para quién es y qué problema le resuelve?

Para **agricultores y comunidades rurales del Callejón de Huaylas y la Cordillera Blanca (Áncash)**. El pronóstico global da un solo valor para celdas de unos 27 km, que juntan valle, puna y nevado. Con ApuCast pueden decidir por zona si proteger el cultivo ante una helada, si vigilar la rancha o si el viento permite trabajar en ladera.

## 3. ¿Cuál es la propuesta de valor?

Alertas de helada, viento y riesgo de rancha para tu zona, con detalle de 3 km y en lenguaje sencillo, en español y quechua ancashino.

## 4. ¿Por qué es diferente a una app de clima común?

- Detalle de 3 km sensible al relieve andino, en lugar de un valor por ciudad.
- Traduce el pronóstico en alertas accionables con criterios documentados (SENAMHI, escala Beaufort, sensación térmica NWS y criterio Hutton para rancha).
- Audio en español y quechua ancashino y boletín para compartir por WhatsApp.

## 5. ¿Cómo usa el producto la salida del modelo?

Open-Meteo entrega el pronóstico GFS actual → el servicio `apucast-model` ejecuta V11 en ONNX → `apucast-api` guarda en memoria los mapas de 3 km y calcula las alertas → la aplicación web muestra el mapa, la serie por horas y las alertas. La caché se renueva cada 6 horas con cada ciclo GFS. Para lugares fuera de Áncash la aplicación muestra Open-Meteo como respaldo, sin presentarlo como nuestro modelo.

## 6. Limitaciones y próximos pasos

- El modelo se entrenó solo con simulaciones WRF de Áncash (febrero a junio de 2024): no se traslada a otras regiones sin recalibrar, y su rendimiento en otras estaciones no está medido.
- Emula al modelo WRF; no está validado contra estaciones en tierra.
- El viento es la variable con más error, sobre todo por la tarde.
- El índice de riesgo 0–100 es un indicador propio para visualización, no un estándar oficial.
- Próximos pasos: validar con estaciones SENAMHI, ampliar a más cuencas andinas y añadir avisos automáticos.
