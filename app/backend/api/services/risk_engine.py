"""Meteorological derived indices, composite ApuCast risk score (0-100), and actionable alerts.

Scientific references and documented criteria:
  - Wind Chill (feels_like_c): Environment Canada / NWS-NOAA standard formula
    (valid for T <= 10 °C and wind > 4.8 km/h).
  - Frost thresholds: SENAMHI Perú (meteorological frost <= 0 °C; agrometeorological
    cooling alert <= 2 °C; severe frost <= -3 °C as operational threshold).
  - Wind thresholds: WMO Beaufort scale — Force 5 (>= 29 km/h moderate),
    Force 6 (>= 39 km/h high), Force 7 (>= 50 km/h extreme).
  - Potato late blight ("rancha", Phytophthora infestans): Hutton criteria
    (James Hutton Institute) adapted to hourly 48h window — requires minimum
    temperature >= 10 °C AND >= 6 hours with RH >= 90% (prevents false alarms
    in freezing high-Andean zones where the pathogen does not progress).
  - Composite risk_score (0-100): Custom heuristic visualization index designed
    by Team ShadowBytes (ApuCast) to summarize multi-hazard severity on the 3 km heatmap.
"""
from __future__ import annotations

import numpy as np

from ..schemas import AlertItemDTO, HourlyPointStatDTO, RiskLevel

# WMO Beaufort scale thresholds (km/h)
BEAUFORT_5_KMH = 29.0  # Fresh breeze (moderate)
BEAUFORT_6_KMH = 39.0  # Strong breeze (high)
BEAUFORT_7_KMH = 50.0  # Near gale (extreme)


def wind_speed_kmh(u_ms: np.ndarray, v_ms: np.ndarray) -> np.ndarray:
    return np.hypot(u_ms, v_ms) * 3.6


def wind_dir_deg(u_ms: np.ndarray, v_ms: np.ndarray) -> np.ndarray:
    """Meteorological wind direction in degrees (where the wind comes FROM; 0 = North, 90 = East)."""
    return (np.degrees(np.arctan2(-u_ms, -v_ms)) + 360.0) % 360.0


def feels_like_c(temp_c: np.ndarray, w_kmh: np.ndarray) -> np.ndarray:
    """NWS/Environment Canada wind chill formula (T <= 10 °C and wind > 4.8 km/h)."""
    wc = (
        13.12
        + 0.6215 * temp_c
        - 11.37 * np.power(np.maximum(w_kmh, 4.8), 0.16)
        + 0.3965 * temp_c * np.power(np.maximum(w_kmh, 4.8), 0.16)
    )
    mask = (temp_c <= 10.0) & (w_kmh > 4.8)
    return np.where(mask, np.minimum(wc, temp_c), temp_c)


def compute_risk_grid(
    temp_c: np.ndarray, rh_pct: np.ndarray, w_kmh: np.ndarray
) -> np.ndarray:
    """
    Custom heuristic multi-hazard visualization index (0..100, ApuCast / ShadowBytes):
      - Cold / frost component: scales from 4 °C down to -4 °C (0..100).
      - Wind component: scales from 20 km/h up to Beaufort 7+ (~60 km/h) (0..100).
      - Dense fog / high humidity component: scales from RH 85% to 100% (0..65).
    Combined as dominant hazard + 0.25 * secondary hazards, clipped to [0, 100].
    """
    frost_score = np.clip((4.0 - temp_c) / 8.0, 0.0, 1.0) * 100.0
    wind_score = np.clip((w_kmh - 20.0) / 40.0, 0.0, 1.0) * 100.0
    fog_score = np.clip((rh_pct - 85.0) / 15.0, 0.0, 1.0) * 65.0

    dominant = np.maximum(np.maximum(frost_score, wind_score), fog_score)
    secondary = 0.25 * (frost_score + wind_score + fog_score - dominant)
    return np.clip(dominant + secondary, 0.0, 100.0).astype(np.float32)


def score_to_level(score: float) -> RiskLevel:
    if score >= 75.0:
        return "extreme"
    if score >= 50.0:
        return "high"
    if score >= 25.0:
        return "moderate"
    return "low"


def _evaluate_hutton_blight(hourly: list[HourlyPointStatDTO]) -> tuple[bool, int, float]:
    """
    Check Hutton-style late blight ("rancha") conditions over the 48h window:
      - Minimum temperature >= 10.0 °C across the evaluated 24h block(s)
      - At least 6 hours with RH >= 90% and T >= 10.0 °C
    Returns (triggered, humid_hours_count, min_temp_c).
    """
    if not hourly:
        return False, 0, 0.0

    # Evaluate in 24h blocks (day 1, day 2) so a freezing night disqualifies that block
    best_hours = 0
    best_min_t = min(h.temp_c for h in hourly)
    triggered = False

    for start in range(0, len(hourly), 24):
        block = hourly[start : start + 24]
        if len(block) < 6:
            continue
        block_min_t = min(h.temp_c for h in block)
        humid_h = sum(1 for h in block if h.rh_pct >= 90.0 and h.temp_c >= 10.0)
        if block_min_t >= 10.0 and humid_h >= 6:
            triggered = True
            if humid_h > best_hours:
                best_hours = humid_h
                best_min_t = block_min_t

    return triggered, best_hours, best_min_t


def build_point_alerts(
    hourly: list[HourlyPointStatDTO], elevation_m: float
) -> tuple[RiskLevel, list[AlertItemDTO]]:
    if not hourly:
        return "low", []

    alerts: list[AlertItemDTO] = []

    min_temp_item = min(hourly, key=lambda h: h.temp_c)
    max_wind_item = max(hourly, key=lambda h: h.wind_kmh)
    max_rh_item = max(hourly, key=lambda h: h.rh_pct)
    max_risk = max(h.risk_score for h in hourly)

    # 1. Frost / nocturnal cooling alert (SENAMHI criteria)
    if min_temp_item.temp_c <= 2.0:
        level: RiskLevel = (
            "extreme"
            if min_temp_item.temp_c <= -3.0
            else "high"
            if min_temp_item.temp_c <= 0.0
            else "moderate"
        )
        frost_kind = (
            "helada negra (aire seco)"
            if min_temp_item.rh_pct < 65.0
            else "helada blanca / escarcha"
        )
        alerts.append(
            AlertItemDTO(
                type="frost",
                level=level,
                title=f"Alerta de {frost_kind} (≤ 0 °C, SENAMHI)"
                if min_temp_item.temp_c <= 0.0
                else "Enfriamiento nocturno agrometeorológico (≤ 2 °C)",
                detail=(
                    f"Mínima estimada de {min_temp_item.temp_c:.1f} °C "
                    f"(sensación {min_temp_item.feels_like_c:.1f} °C) a las {min_temp_item.timestamp_lima} "
                    f"a {elevation_m:.0f} msnm."
                ),
                action=(
                    "Activar riego preventivo o cobertura de cultivos sensibles antes de medianoche; "
                    "en alta montaña prever abrigo térmico adecuado."
                ),
            )
        )

    # 2. Wind alert (WMO Beaufort Force 5 / 6 / 7)
    if max_wind_item.wind_kmh >= BEAUFORT_5_KMH:
        if max_wind_item.wind_kmh >= BEAUFORT_7_KMH:
            w_level: RiskLevel = "extreme"
            b_label = "Beaufort 7+ (viento muy fuerte)"
        elif max_wind_item.wind_kmh >= BEAUFORT_6_KMH:
            w_level = "high"
            b_label = "Beaufort 6 (viento fuerte)"
        else:
            w_level = "moderate"
            b_label = "Beaufort 5 (brisa fresca)"
        alerts.append(
            AlertItemDTO(
                type="wind",
                level=w_level,
                title=f"Viento en ladera/quebrada — {b_label}",
                detail=(
                    f"Pico de {max_wind_item.wind_kmh:.1f} km/h a las {max_wind_item.timestamp_lima} "
                    f"(dirección {max_wind_item.wind_dir_deg:.0f}°)."
                ),
                action=(
                    "Evitar fumigación agrícola por deriva y extremar precaución en pasos altos, "
                    "aristas o vuelos de drones durante esa ventana."
                ),
            )
        )

    # 3. Late blight ("rancha") alert — Hutton criteria (T_min >= 10 °C & >= 6h with RH >= 90%)
    blight_ok, blight_hours, blight_min_t = _evaluate_hutton_blight(hourly)
    if blight_ok:
        alerts.append(
            AlertItemDTO(
                type="fog",
                level="high" if blight_hours >= 10 else "moderate",
                title="Riesgo fitosanitario de rancha (criterio Hutton)",
                detail=(
                    f"{blight_hours} h con humedad ≥ 90% y temperatura mínima de {blight_min_t:.1f} °C "
                    "(≥ 10 °C requerido para Phytophthora infestans)."
                ),
                action=(
                    "Monitorear parcelas de papa/tomate en valles templados y evaluar aplicación "
                    "preventiva en horas de viento calmo."
                ),
            )
        )

    # 4. Dense fog / low visibility alert (RH >= 90%, strictly visibility — no blight claim in cold zones)
    elif max_rh_item.rh_pct >= 90.0:
        f_level: RiskLevel = "high" if max_rh_item.rh_pct >= 95.0 else "moderate"
        alerts.append(
            AlertItemDTO(
                type="fog",
                level=f_level,
                title="Alta humedad y posible neblina densa (RH ≥ 90%)",
                detail=(
                    f"Humedad relativa hasta {max_rh_item.rh_pct:.0f}% a las {max_rh_item.timestamp_lima}."
                ),
                action=(
                    "Prever visibilidad reducida en carreteras de montaña y senderos de trekking."
                ),
            )
        )

    # 5. Safe fallback if no hazard triggered
    if not alerts:
        alerts.append(
            AlertItemDTO(
                type="safe",
                level="low",
                title="Condiciones estables en las próximas 48 h",
                detail=(
                    f"Mínima de {min_temp_item.temp_c:.1f} °C y viento máximo de "
                    f"{max_wind_item.wind_kmh:.1f} km/h en esta celda de 3 km."
                ),
                action="Ventana favorable para labores agrícolas, tránsito y actividades al aire libre.",
            )
        )

    return score_to_level(max_risk), alerts
