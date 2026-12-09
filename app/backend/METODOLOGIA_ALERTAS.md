# Metodología de Índices, Alertas y Fuentes Científicas — ApuCast

Este documento detalla las fórmulas exactas, umbrales y referencias empleadas en [`app/backend/api/services/risk_engine.py`](api/services/risk_engine.py) para transformar las 4 variables físicas del modelo de *downscaling* a 3 km (`RH`, `T`, `U`, `V`) en alertas accionables para la Cordillera Blanca.

---

## 1. Variables derivadas del viento (`U`, `V`)

A partir de las componentes vectoriales a 10 m (`U`: oeste → este; `V`: sur → norte, en `m/s`):

- **Velocidad del viento (`km/h`):**
  $$v = 3.6 \cdot \sqrt{U^2 + V^2}$$
- **Dirección meteorológica (`0°–360°`, convención OMM: dirección *desde donde* sopla el viento):**
  $$\theta = \left(\operatorname{atan2}(-U, -V) \cdot \frac{180}{\pi} + 360\right) \bmod 360$$
  (`0°` = Norte, `90°` = Este, `180°` = Sur, `270°` = Oeste).

---

## 2. Sensación térmica por viento (*Wind Chill*)

Se aplica la fórmula oficial conjunta de **Environment Canada y NWS-NOAA** (Osczevski & Bluestein, 2005), válida únicamente cuando $T \le 10\,^\circ\text{C}$ y $v > 4.8\,\text{km/h}$:

$$T_{\text{wc}} = 13.12 + 0.6215\,T - 11.37\,v^{0.16} + 0.3965\,T\,v^{0.16}$$

Fuera de ese dominio, se reporta la temperatura ambiente $T$.

---

## 3. Alerta de heladas y enfriamiento nocturno

| Nivel en ApuCast | Umbral (`T_min` en 48 h) | Clasificación y fuente |
|---|---|---|
| `moderate` | $0.0 < T_{\min} \le 2.0\,^\circ\text{C}$ | Enfriamiento nocturno / riesgo agrometeorológico (**SENAMHI Perú**: la helada agrometeorológica depende del cultivo y puede producir daño por encima de $0\,^\circ\text{C}$ a nivel de superficie). |
| `high` | $-3.0 < T_{\min} \le 0.0\,^\circ\text{C}$ | **Helada meteorológica** (**SENAMHI Perú**: temperatura del aire a 2 m $\le 0\,^\circ\text{C}$). |
| `extreme` | $T_{\min} \le -3.0\,^\circ\text{C}$ | Helada severa (criterio operativo del equipo para daño agudo en cultivos andinos y riesgo térmico en alta montaña). |

Además, cuando $T_{\min} \le 0\,^\circ\text{C}$, se distingue operativamente entre **helada negra** ($RH < 65\%$, aire seco sin formación visible de escarcha) y **helada blanca / escarcha** ($RH \ge 65\%$).

---

## 4. Alerta de viento en ladera y quebrada

Los umbrales siguen la **Escala Beaufort de la Organización Meteorológica Mundial (OMM / WMO)** para viento a 10 m:

| Nivel en ApuCast | Umbral (`v_max` en 48 h) | Equivalencia OMM (Escala Beaufort) |
|---|---|---|
| `moderate` | $v \ge 29\,\text{km/h}$ | **Fuerza 5** (*brisa fresca*, 29–38 km/h): deriva en fumigación agrícola. |
| `high` | $v \ge 39\,\text{km/h}$ | **Fuerza 6** (*viento fuerte*, 39–49 km/h): precaución en pasos altos y aristas. |
| `extreme` | $v \ge 50\,\text{km/h}$ | **Fuerza 7+** (*viento muy fuerte / Near Gale*, $\ge 50\,\text{km/h}$): riesgo elevado en alta montaña y operación de drones. |

---

## 5. Riesgo fitosanitario de rancha (*Phytophthora infestans*)

Se implementa el **Criterio Hutton** (James Hutton Institute, estándar moderno que reemplazó al *Smith Period* en pronóstico de tizón tardío / rancha de la papa), adaptado a bloques horarios de 24 h dentro de la ventana de 48 h:

- **Condición obligatoria:**
  1. Temperatura mínima del bloque de 24 h: $T_{\min} \ge 10.0\,^\circ\text{C}$.
  2. Al menos **6 horas** dentro del bloque con $RH \ge 90\%$ y $T \ge 10.0\,^\circ\text{C}$.
- **Nivel:** `moderate` (6–9 h) y `high` ($\ge 10$ h).
- **Por qué importa en la Cordillera Blanca:** evita falsos positivos en zonas altoandinas (p. ej. Laguna 69 o Pastoruri, con mínimas de $0$–$4\,^\circ\text{C}$ y $RH > 90\%$), donde la rancha no progresa y corresponde únicamente una alerta de neblina.

---

## 6. Neblina densa / baja visibilidad

Cuando **no** se activa la alerta de rancha pero la humedad relativa alcanza niveles cercanos a saturación:

- `moderate`: $RH_{\max} \ge 90\%$
- `high`: $RH_{\max} \ge 95\%$

Criterio operativo del equipo orientado exclusivamente a **visibilidad reducida** en carreteras de montaña y rutas de trekking.

---

## 7. Índice Compuesto de Riesgo ApuCast (`0–100`)

> **Transparencia metodológica:** este índice **no** corresponde a un estándar externo; es un **índice heurístico propio del equipo ShadowBytes (ApuCast)** diseñado para resumir en una sola capa de mapa de calor (`layer=risk`) la severidad multi-amenaza a 3 km.

Para cada celda $(r, c)$ y hora $t$, se normalizan tres sub-índices en $[0, 100]$:

$$S_{\text{frío}} = 100 \cdot \operatorname{clip}\!\left(\frac{4 - T}{8},\, 0,\, 1\right), \quad S_{\text{viento}} = 100 \cdot \operatorname{clip}\!\left(\frac{v - 20}{40},\, 0,\, 1\right), \quad S_{\text{niebla}} = 65 \cdot \operatorname{clip}\!\left(\frac{RH - 85}{15},\, 0,\, 1\right)$$

Y se combinan priorizando la amenaza dominante más un aporte compuesto de amenazas secundarias:

$$R = \operatorname{clip}\!\left(\max(S_{\text{frío}}, S_{\text{viento}}, S_{\text{niebla}}) + 0.25 \cdot \left(S_{\text{frío}} + S_{\text{viento}} + S_{\text{niebla}} - \max(\dots)\right),\, 0,\, 100\right)$$

Clasificación visual: `low` ($< 25$), `moderate` ($25$–$49.9$), `high` ($50$–$74.9$), `extreme` ($\ge 75$).

---

## Referencias

1. **Osczevski, R., & Bluestein, M. (2005).** *The New Wind Chill Equivalent Temperature Chart*. Bulletin of the American Meteorological Society (BAMS), 86(10), 1453–1458. (Estándar NWS-NOAA / Environment Canada).
2. **SENAMHI Perú.** *Glosario meteorológico y avisos de heladas meteorológicas y agrometeorológicas en la sierra peruana* (umbral meteorológico $\le 0\,^\circ\text{C}$ a 2 m).
3. **World Meteorological Organization (WMO / OMM).** *Manual on Codes (WMO-No. 306) — Beaufort Scale of Wind Force*.
4. **Dancey, S. R., Skelsey, P., & Cooke, D. E. L. (2017).** *The Hutton Criteria: A new warning system for potato late blight*. James Hutton Institute / Fight Against Blight (UK).
