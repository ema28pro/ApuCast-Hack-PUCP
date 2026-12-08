/**
 * Contrato de API de ApuCast (Frontend <-> FastAPI).
 * NO renombrar campos ni cambiar tipos: el backend implementa exactamente este contrato.
 *
 * Convenciones garantizadas:
 *  - Todas las matrices `grid` son number[70][35] con row 0 = NORTE y col 0 = OESTE.
 *  - Temperaturas en °C, humedad en %, viento en km/h, elevación en metros (msnm).
 *  - Fechas/horas ya formateadas en zona horaria de Perú (UTC-5).
 */

export type LayerKey = "temp" | "risk" | "wind" | "rh";

export type RiskLevel = "low" | "moderate" | "high" | "extreme";

export interface GridBoundsDTO {
  north: number; // aprox -8.40
  south: number; // aprox -10.50
  west: number; // aprox -78.20
  east: number; // aprox -77.00
}

export interface LandmarkDTO {
  id: string;
  name: string;
  category: "city" | "valley" | "mountain" | "lagoon";
  lat: number;
  lon: number;
  elevation_m: number;
  row: number; // 0..69
  col: number; // 0..34
}

/** GET /health */
export interface HealthResponseDTO {
  status: "ok" | "degraded";
  model_name: string; // ej: "ApuCast-Ensemble-3km"
  gfs_cycle_utc: string; // ej: "2026-12-08T06:00Z"
  inference_ms: number; // ej: 340
  cache_age_minutes: number; // ej: 18
  is_fallback_cache: boolean;
}

/** GET /meta */
export interface GridMetaDTO {
  rows: 70;
  cols: 35;
  cell_size_km: 3;
  bounds: GridBoundsDTO;
  hours_available: number; // ej: 48
  timestamps_lima: string[]; // ej: ["Mar 08/12 06:00", ...]
  dem: number[][]; // [70][35] elevación en metros (row 0 = norte)
  landmarks: LandmarkDTO[];
}

/** GET /grid?hour_index=0&layer=temp */
export interface GridSnapshotDTO {
  hour_index: number;
  timestamp_lima: string; // ej: "Mar 08/12 06:00"
  layer: LayerKey;
  unit: string; // "°C" | "0-100" | "km/h" | "%"
  min_val: number;
  max_val: number;
  /** Matriz 70x35 (row 0 = norte, col 0 = oeste) */
  values: number[][];
  /** Opcional para comparación visual: matriz gruesa GFS (~8x5 en la misma zona) */
  gfs_coarse_bounds: GridBoundsDTO;
  gfs_coarse_values: number[][]; // filas x cols (row 0 = norte)
}

export interface HourlyPointStatDTO {
  hour_index: number;
  timestamp_lima: string; // ej: "06:00"
  temp_c: number; // Predicción ApuCast 3km
  gfs_temp_c: number; // Pronóstico GFS 27km (para comparar Δ)
  rh_pct: number; // 0..100
  wind_kmh: number;
  wind_dir_deg: number; // 0..360 (0 = Norte)
  feels_like_c: number; // Sensación térmica (wind chill)
  risk_score: number; // 0..100 (índice compuesto: helada + viento + neblina)
}

export interface AlertItemDTO {
  type: "frost" | "wind" | "fog" | "heat" | "safe";
  level: RiskLevel;
  title: string; // ej: "Riesgo alto de helada nocturna"
  detail: string; // ej: "Mínima de -2.4 °C a las 05:00 con viento calmo."
  action: string; // ej: "Activar riego preventivo o cobertura antes de las 22:00."
}

/** GET /point?row=35&col=17 */
export interface PointForecastDTO {
  row: number;
  col: number;
  lat: number;
  lon: number;
  elevation_m: number;
  nearest_landmark: string;
  current_hour_index: number;
  /** Comparación directa 27 km vs 3 km en la hora seleccionada */
  delta_vs_gfs_c: number; // temp_3km - temp_gfs_27km
  overall_risk: RiskLevel;
  alerts: AlertItemDTO[];
  hourly: HourlyPointStatDTO[]; // 48 horas
}
