"""Meteorological derived indices, composite risk score (0-100), and actionable alerts."""
from __future__ import annotations

import numpy as np

from ..schemas import AlertItemDTO, HourlyPointStatDTO, RiskLevel


def wind_speed_kmh(u_ms: np.ndarray, v_ms: np.ndarray) -> np.ndarray:
    return np.hypot(u_ms, v_ms) * 3.6


def wind_dir_deg(u_ms: np.ndarray, v_ms: np.ndarray) -> np.ndarray:
    """Meteorological wind direction in degrees (where the wind comes FROM; 0 = North, 90 = East)."""
    return (np.degrees(np.arctan2(-u_ms, -v_ms)) + 360.0) % 360.0


def feels_like_c(temp_c: np.ndarray, w_kmh: np.ndarray) -> np.ndarray:
    """Wind chill formula when T <= 10 °C and wind > 4.8 km/h; otherwise ambient temperature."""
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
    Composite Andean operational risk index (0..100) combining:
      - Frost / freezing cold risk (T <= 4 °C, peaking below -2 °C)
      - High wind risk (wind >= 25 km/h, peaking above 55 km/h)
      - Dense fog / low visibility / crop blight humidity risk (RH >= 85%)
    """
    frost_score = np.clip((4.0 - temp_c) / 8.0, 0.0, 1.0) * 100.0
    wind_score = np.clip((w_kmh - 20.0) / 40.0, 0.0, 1.0) * 100.0
    fog_score = np.clip((rh_pct - 82.0) / 18.0, 0.0, 1.0) * 65.0

    # Combine dominant hazard with secondary compounding hazards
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

    # 1. Frost / freezing alert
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
                title=f"Alerta de {frost_kind}"
                if min_temp_item.temp_c <= 0.0
                else "Descenso térmico nocturno cercano a 0 °C",
                detail=(
                    f"Mínima estimada de {min_temp_item.temp_c:.1f} °C "
                    f"(sensación {min_temp_item.feels_like_c:.1f} °C) a las {min_temp_item.timestamp_lima} "
                    f"a {elevation_m:.0f} msnm."
                ),
                action=(
                    "Activar riego preventivo o cobertura de cultivos antes de medianoche; "
                    "en ruta de montaña llevar abrigo térmico de alta montaña."
                ),
            )
        )

    # 2. Wind alert
    if max_wind_item.wind_kmh >= 30.0:
        w_level: RiskLevel = (
            "extreme"
            if max_wind_item.wind_kmh >= 55.0
            else "high"
            if max_wind_item.wind_kmh >= 40.0
            else "moderate"
        )
        alerts.append(
            AlertItemDTO(
                type="wind",
                level=w_level,
                title="Ráfagas de viento encajonado en ladera/quebrada",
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

    # 3. Fog / high humidity alert
    if max_rh_item.rh_pct >= 88.0:
        f_level: RiskLevel = "high" if max_rh_item.rh_pct >= 94.0 else "moderate"
        alerts.append(
            AlertItemDTO(
                type="fog",
                level=f_level,
                title="Alta humedad y posible neblina densa",
                detail=(
                    f"Humedad relativa hasta {max_rh_item.rh_pct:.0f}% a las {max_rh_item.timestamp_lima}."
                ),
                action=(
                    "Prever visibilidad reducida en carreteras y senderos; vigilar riesgo de "
                    "hongos (rancha) en cultivos de papa en valles interandinos."
                ),
            )
        )

    # 4. Safe fallback if no hazard triggered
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
