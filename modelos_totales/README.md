# modelos_totales — historial completo de modelos locales

Cada carpeta es un modelo entrenado y evaluado **localmente** (sin gastar envíos de Kaggle):
`config.json` (hiperparámetros) y `metrics.json` (skill y RMSE por corte). `registry.csv` es el índice.
Los pesos de red y las predicciones (`.npy`) quedan en el lab local (`D:/NOTAS/PUCP-lab/runs/<id>/`)
porque pesan cientos de MB; aquí solo va lo que permite reproducirlos.

## Métrica y cortes (idénticos a la competencia)

`skill = 1 - 1/4 * sum_v RMSE_v / d_v`, d = [25.360, 2.0652, 2.6776, 2.0876] para RH, T, U, V.
Cortes cronológicos (entrena < cal_start, calibra/early-stop en [cal_start, eval_start), evalúa horas %3 == 0):

| corte | cal_start | eval | 
|---|---|---|
| O1 | 2024-05-09 | 2024-05-16 → 06-01 |
| O2 | 2024-05-25 | 2024-06-01 → 06-16 |
| O3 | 2024-06-09 | 2024-06-16 → 07-01 (el más cercano al test, 2 jul → 4 ago) |

## Familias

| prefijo | familia | script |
|---|---|---|
| B | baselines GFS (interpolado, + sesgo medio por píxel-hora) | `codigo/baselines.py` |
| C | UNet residual sobre GFS (ventana temporal, relieve, hora) | `codigo/cnn.py` |
| G | LightGBM por píxel sobre el residuo | `codigo/gbdt.py` |
| E | ensamble NNLS por variable sobre OOF (score honesto: pesos en la 1.ª mitad, se evalúa en la 2.ª) | `codigo/ensamble.py` |
| F | ajustes finales con todo el train → predicción de test | `codigo/cnn.py --final --cuts none` |

## Del modelo local al envío

1. `estimar_blend.py --model <id>`: estima la ganancia en el público de mezclar V11 con el modelo, sin
   etiquetas de test: `RMSE(a)^2 = A^2 + a(B^2 - A^2 - D^2) + a^2 D^2`, con A = RMSE público de V11 (medido
   con sondas), D = diferencia RMS modelo-V11 en test y B escaneado en escenarios.
2. `aprobar.py`: construye el candidato (V11 mezclado + des-sesgo medido en LB + viento ×1.05), lo audita
   y escribe `modelos_aprobados/<nombre>.json` con su hash.
3. `enviar.py NOMBRE "mensaje"`: verifica hash CSV/zip, que nunca se haya enviado, envía una sola vez y
   registra el score (sin reintentos).

## Hallazgos hasta ahora (O3)

- UNet base C01: 0.4705; variantes 0.447–0.471. Ponderar por recencia (tau 15/30 d) no ayuda.
- Más ancho (w64) o ventana ±12 h: sin mejora clara y 3× más lento.
- LightGBM por píxel: 0.375–0.385, no aporta al ensamble.
- Ensamble de variantes UNet (E02): 0.4798 (+0.009 sobre el mejor individual).
- Promedio O1–O3 del UNet ≈ 0.453; con el mapeo backtest→público del equipo (~+0.04) ≈ 0.49 público solo,
  por eso se usa como **componente de mezcla con V11**, no como envío independiente.
