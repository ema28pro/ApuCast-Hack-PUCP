# Plan Leaderboard — ShadowBytes (v6)

> Objetivo: **#1 en el leaderboard PRIVADO** (es el que decide finalistas y puntos).
> Regla de oro: **información nueva**, no más variantes SRAF casi idénticas.

---

## 1. Diagnóstico de la situación (con tu historial de LB)

| Submission | LB | Dato clave |
|---|---|---|
| SRAF36 / SRAF34 | **0.51237** | mejor blend actual |
| SRAF33/27/22/24/29/19/52/82 | 0.5085–0.5124 | **+30 variantes para ganar ±0.002** |
| AMRE sub07 (solo) | 0.50933 | mejor componente individual |
| v4.3 / v4.4 (solo) | 0.50201 / 0.50170 | v4 retrocedió con los especialistas 00 UTC |
| Atlas v3.4.5 (solo) | 0.49741 | |
| E92 ConvLSTM, ThermoAdaptive, AMRE90… | 0.496–0.510 | componentes de la familia SRAF |

Lectura honesta:

1. **Estás en una meseta de blending lineal.** El mejor blend (0.5124) solo supera en
   +0.003 a la mejor componente individual (0.5093). Las componentes están **muy
   correlacionadas** (todas hacen lo mismo: GFS→WRF con CNNs + orografía). Los deltas
   entre SRAF22–36 (±0.0002) son **ruido del LB público**, no progreso real.
2. **El gap con SciTeX (0.5340) no se cierra afinando pesos.** Se cierra con una
   componente que aporte información estructuralmente nueva (trayectoria diaria,
   memoria análoga, stacking no-lineal por píxel).
3. **Ojo con el hill-climb público.** Kaggle evalúa solo 8 h/día (00, 03…21 UTC) =
   **264 horas** en test. Si el público es ~30–40 % de eso, cada submission te da una
   señal de ~80–100 horas. Los equipos con 45–75 entries están sobre-ajustando el
   público; el privado se revela al cierre y **puede reordenar el top**. Nuestra
   ventaja: validación robusta de 3 cortes temporales, que el 95 % de equipos no usa.

### La matemática de la métrica

`score = 1 − media( RMSE_v / denom_v )` con `denom ≈ [25.36 RH, 2.07 T, 2.68 U, 2.09 V]`.

- Subir **+0.01** de score requiere bajar RMSE en: **RH −0.25**, **T −0.02 K**,
  **U −0.03**, **V −0.02** (sumando las 4) — T es la palanca más barata por unidad física.
- **0.60 exige ratios 0.40** vs tu 0.4876 actual. Eso es posible **solo si el techo
  del mapeo X→Y lo permite** (lo medimos en §3.1). Si el techo análogo da ~0.53–0.55,
  el objetivo realista es **0.53–0.55** y ganar = quedar arriba en el privado, no 0.60.
- Rúbrica: *Modelo = 35 × tu_score / mejor_score*. Si el mejor del privado es 0.54,
  **cada +0.001 en el privado ≈ +0.065 puntos**. Vale la pena cada milésima robusta.

---

## 2. Los 4 frentes de innovación (orden de prioridad)

### Frente 1 — Medir el techo ANTES de gastar GPU (hoy, CPU, 5–10 min)

`train/diagnostico_ceiling.py` responde lo que decide todo lo demás:

1. **Techo análogo kNN + delta** → proxy del error irreducible del mapeo X→Y.
2. **Suelo GFS-interp** y **GFS + sesgo por hora/píxel** → cuánto logras sin red neuronal.
3. **Free-lunch estacional** → compara el denominador con climatología de train vs de
   eval. Si difieren mucho, la métrica premia acertar la estación Jul–Ago (residuo
   PURO sobre GFS, no anclas a climatología Feb–Jun).
4. **Desglose hora × altitud** del mejor componente → dónde está el hueco real.

```bash
python train/diagnostico_ceiling.py --data-dir /kaggle/input/hackathon-ia-pucp-2026 --output models/v6_diag
```

Decisiones que salen del diagnóstico:

| Resultado del análogo | Acción |
|---|---|
| < 0.53 | El mapeo es poco determinista; prioriza blending/stacking robusto y no gastes GPU en arquitecturas |
| 0.53–0.56 | Hay hueco moderado: v5 + análogo + stacker son la vía (plan actual) |
| > 0.56 | El hueco es grande: invierte todo en v5-style + memoria análoga como componente |

### Frente 2 — Información nueva #1: componente de **memoria análoga + delta**

Tu SRAF32 ("conditional analog RH50", 0.50853) ya probó que lo análogo aporta señal.
Súbelo de nivel:

- Banco de memoria: por cada hora de test, kNN (k≈16) en espacio PCA sinóptico
  (campo GFS en t + tendencias ±3h + hora) **restringido a la misma hora UTC**
  → recupera los campos WRF reales de train más parecidos.
- Corrección delta: `pred = media(Y análogos) + (GFS_interp(t) − media(GFS_interp análogos))`
  → hereda la estructura fina de los análogos **sin el sesgo estacional** (el nivel lo
  fija el GFS del día de test).
- El código del `diagnostico_ceiling.py` **ya implementa este predictor completo**
  (`analog_bank_predict`). Convertirlo en componente (OOF npz + test CSV) es 30 líneas.

### Frente 3 — Información nueva #2: **v5 daily-trajectory** (en curso en tu main)

Lo que tiene v5 es la apuesta correcta: día completo 00–23 UTC como secuencia, BiGRU
que propaga el estado del restart 00 UTC a todo el día, y **residuo PURO sobre
GFS_interp** (inmune al shift Feb–Jun → Jul–Ago, que es el mayor riesgo estacional).

Para que entre en la mezcla necesita validarse en el **corte 3** (eval 16 jun–1 jul,
el más parecido a test, que es 2 jul–4 ago):

```bash
python train/v5_daily_trajectory.py --mode validate --epochs 55 --batch-days 4
# mirar "eval proxy" del corte 3 y el breakdown por hora: 00,03,...,21
```

Criterio de inversión: si en corte 3 **v5 > 0.505 solo**, entrénalo full (3 seeds) y
súbelo como componente. Si no, no gastes más GPU en él: la señal la da el diagnóstico.

Mejoras baratas que le faltan a v5 (si da señal):
- **Paso de refinamiento**: segunda pasada del modelo alimentada con su propia
  predicción del día (tipo "deep equilibrium" de 2 iteraciones). Ataca la deriva de
  error que WRF también sufre dentro del día.
- **Inyección de análogos**: concatenar el mapa recuperado del banco de memoria como
  canal extra de entrada (une Frente 2 + 3).

### Frente 4 — Información nueva #3: **stacking no-lineal por píxel** (`v6_stacker.py`)

Ya escrito. Convierte tus blends lineales estancados en un modelo por variable y por
píxel (HistGradientBoosting) que aprende interacciones (hora × altitud × componente):

```bash
# 1. Guarda OOF de tus componentes en models/oof_preds/ (ver contrato abajo)
# 2. Evalúa en los 3 cortes:
python train/v6_stacker.py --data-dir /kaggle/input/hackathon-ia-pucp-2026 \
    --preds-dir models/oof_preds --output models/v6_stack
# 3. Si la media "stacker" le gana a "simplex" en los 3 cortes, genera submission:
python train/v6_stacker.py --data-dir /kaggle/input/hackathon-ia-pucp-2026 \
    --preds-dir models/oof_preds --output models/v6_stack \
    --submission v6_stacked.csv
```

Contrato de componentes (por cada `{nombre}`):
- `{nombre}_oof.npz`: `pred` (N,70,35,4) y `times` (N,) — predicciones **out-of-fold**
  sobre horas de train (cada corte: `train < cal_start` para predecir `[cal_start, eval_end)`).
- `{nombre}_test.csv`: CSV en formato submission de Kaggle.

Para generar los OOF de v4 en 3 líneas, dentro de `run_backtest` de
`apucast_v4_train.py`, al final de cada corte agrega:

```python
np.savez_compressed(output_dir / f"v4_families_oof_cut{cut_idx}.npz",
                    pred=fam_eval["resunet"], times=times[eval_idx])  # por familia
```

No valen predicciones entrenadas con todo el train (sería leakage del stacker).
Componentes mínimas recomendadas para el stacker: **Atlas, AMRE, v4.3 (resunet/fno),
ridge, análogo, v5** — diversidad > cantidad.

---

## 3. Calendario con presupuesto de submissions (5/día)

Quedan **4 días útiles** (vie 4 → mar 8 23:59). Presupuesto ≈ **20 submissions**.
Regla: **nunca gastes un envío en algo que no pasó validación local**.

| Día | GPU/CPU | Entregables | Submissions |
|---|---|---|---|
| **Vie 4** (hoy) | CPU | Correr `diagnostico_ceiling.py`. Leer techo/desglose. Guardar OOF de componentes existentes. | 0 (ahorra) |
| **Sáb 5** | GPU | Validar v5 en 3 cortes. Preparar componente análogo (del diagnóstico). | 2: (a) blend SRAF36+análogo si el análogo suma en val; (b) v5 solo si corte 3 > 0.505 |
| **Dom 6** | CPU+GPU | Correr stacker con OOF (Atlas, AMRE, v4, análogo, v5 si salió). Entrenar v5 full si dio señal. | 2: (a) stacker; (b) v5 full 3 seeds |
| **Lun 7** | CPU | Refinar: stacker + análogo + v5 en blend; variantes de pesos por hora (00 UTC aparte). | 2–3: las 2 mejores configs robustas |
| **Mar 8** | CPU | **Elegir y marcar las 2 submissions finales.** Actualizar README/notebook con la final. | 2 finales (los últimos) |

### Criterio para elegir las 2 finales

1. **Corte 3 manda** (16 jun–1 jul: el proxy más parecido a test). Luego media de 3 cortes.
2. El LB público solo desempata entre candidatas que validen igual (±0.001) — **no** al revés.
3. Las 2 finales deben ser **diversas entre sí** (p. ej. stacker vs blend+v5): si una
   sufre shift estacional, la otra respira. Diversidad también es tu seguro de privado.
4. Reproducibilidad total: cada final sale de un script corrible de principio a fin
   (la rúbrica lo pide y los jueces pueden probarlo).

---

## 4. Guardarraíles

- **Solo data oficial** para entrenar y predecir (train/test/static de Kaggle).
  Nada de ERA5, Open-Meteo histórico, ni WRF propio. Violarlo = descalificación.
- **No compartir código ni predicciones entre equipos.** El blend interno del equipo
  (SRAF/AMRE/Atlas/v4/v5) es tuyo, de ShadowBytes, no de otros equipos.
- Validación **siempre** con corte temporal, nunca split aleatorio.
- El notebook reproducible (`submission_notebook.ipynb`) debe generar la submission
  final corriendo de cero con la data oficial; fija semillas y deja rutas relativas.
- Sube solo pesos; si pasan de 100 MB, Google Drive/HF con link público.

---

## 5. Resumen en una frase

**Deja de pulir la mezcla de 0.5124; mide el techo hoy, suma 2 fuentes de información
nueva (análogo+delta y stacking por píxel), termina v5 si el corte 3 lo respalda, y
gasta tus últimos 2 envíos en las 2 finales más robustas y diversas.**
