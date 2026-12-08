import type {
  AlertItemDTO,
  GridBoundsDTO,
  GridMetaDTO,
  GridSnapshotDTO,
  HealthResponseDTO,
  HourlyPointStatDTO,
  LandmarkDTO,
  LayerKey,
  PointForecastDTO,
  RiskLevel,
} from "../types/api";

export const ROWS = 70;
export const COLS = 35;

const HOURS = 48;
const START_HOUR = 6;
const GFS_ROWS = 8;
const GFS_COLS = 5;
/** Factor de amplitud diurna del modelo global (suavizado a 27 km). */
const GFS_AMPLITUDE = 0.65;
const MIN_TEMP = -18;
/** Altitud por debajo de la cual se considera "valle" (niebla, humedad). */
const VALLEY_MAX = 3000;

export const MOCK_BOUNDS: GridBoundsDTO = {
  north: -8.4,
  south: -10.5,
  west: -78.2,
  east: -77.0,
};

const CELL_LAT = (MOCK_BOUNDS.north - MOCK_BOUNDS.south) / ROWS;
const CELL_LON = (MOCK_BOUNDS.east - MOCK_BOUNDS.west) / COLS;

/** Conversión aproximada a km con origen en (-9.5, -77.5). Suficiente para geometría local. */
const KM_PER_DEG_LAT = 111;
const KM_PER_DEG_LON = 109.6;

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
const round1 = (v: number): number => Math.round(v * 10) / 10;
const pad2 = (n: number): string => String(n).padStart(2, "0");
const gauss = (x: number, sigma: number): number => Math.exp(-((x / sigma) ** 2));

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/** Ruido determinista en [-1, 1] a partir de tres enteros (sin Math.random). */
function noise(a: number, b: number, c: number): number {
  let h =
    Math.imul(a + 0x9e3779b1, 0x85ebca6b) ^
    Math.imul(b + 0x7f4a7c15, 0xc2b2ae35) ^
    Math.imul(c + 0x165667b1, 0x27d4eb2f);
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d);
  h = Math.imul(h ^ (h >>> 12), 0x297a2d39);
  h ^= h >>> 15;
  return ((h >>> 0) / 4294967295) * 2 - 1;
}

/** Ruido de baja frecuencia para el relieve, en aprox. [-1, 1]. */
function terrainNoise(row: number, col: number): number {
  return (
    0.5 * Math.sin(row * 0.21 + 1.3) * Math.cos(col * 0.37 + 0.4) +
    0.3 * Math.sin(row * 0.09 + col * 0.13 + 2.1) +
    0.2 * Math.cos(col * 0.5 - row * 0.07)
  );
}

function localHour(hourIndex: number): number {
  return (START_HOUR + hourIndex) % 24;
}

function clampHour(hourIndex: number): number {
  return clamp(Math.round(hourIndex), 0, HOURS - 1);
}

function cellCenter(row: number, col: number): { lat: number; lon: number } {
  return {
    lat: MOCK_BOUNDS.north - (row + 0.5) * CELL_LAT,
    lon: MOCK_BOUNDS.west + (col + 0.5) * CELL_LON,
  };
}

function cellOfCoord(lat: number, lon: number): { row: number; col: number } {
  return {
    row: clamp(Math.floor(((MOCK_BOUNDS.north - lat) / (MOCK_BOUNDS.north - MOCK_BOUNDS.south)) * ROWS), 0, ROWS - 1),
    col: clamp(Math.floor(((lon - MOCK_BOUNDS.west) / (MOCK_BOUNDS.east - MOCK_BOUNDS.west)) * COLS), 0, COLS - 1),
  };
}

function toKm(lat: number, lon: number): { x: number; y: number } {
  return { x: (lon + 77.5) * KM_PER_DEG_LON, y: (lat + 9.5) * KM_PER_DEG_LAT };
}

/** Eje de la cresta de la Cordillera Blanca (NNE-SSW). */
const RIDGE_A = toKm(-9.9, -77.75);
const RIDGE_B = toKm(-8.7, -77.35);
const RIDGE_DX = RIDGE_B.x - RIDGE_A.x;
const RIDGE_DY = RIDGE_B.y - RIDGE_A.y;
const RIDGE_LEN2 = RIDGE_DX * RIDGE_DX + RIDGE_DY * RIDGE_DY;
const RIDGE_LEN = Math.sqrt(RIDGE_LEN2);

/** Posición relativa a lo largo de la cresta (t) y distancia perpendicular en km (d). */
function ridgeCoords(lat: number, lon: number): { t: number; d: number } {
  const p = toKm(lat, lon);
  const px = p.x - RIDGE_A.x;
  const py = p.y - RIDGE_A.y;
  return {
    t: clamp((px * RIDGE_DX + py * RIDGE_DY) / RIDGE_LEN2, 0, 1),
    d: Math.abs(px * RIDGE_DY - py * RIDGE_DX) / RIDGE_LEN,
  };
}

/** Piso del relieve: costa/valles templados al oeste, Callejón de Huaylas (~2400 m) al centro. */
function baseTerrain(lon: number): number {
  const coast = 800 + 800 * clamp((lon + 78.2) / 0.5, 0, 1);
  return lerp(coast, 2400, smoothstep(-78.05, -77.7, lon));
}

/** Cordillera Negra: cadena al oeste del Callejón. */
function blackRange(lat: number, lon: number): number {
  return 3500 + 1300 * gauss(lon + 77.76, 0.04) * (0.85 + 0.15 * Math.cos((lat + 9.5) * 2.1));
}

/** Cadena oriental (lon > -77.3), 3500–4800 m. */
function easternRange(lon: number): number {
  return 3500 + 1300 * gauss(lon + 77.1, 0.12);
}

/** Cumbres de la Cordillera Blanca: 5000–6768 m, máximo hacia Huascarán. */
function whiteCrest(lat: number, lon: number): number {
  const { t, d } = ridgeCoords(lat, lon);
  const peak = 5000 + 1768 * gauss(t - 0.6, 0.4);
  return peak * gauss(d, 8);
}

/** Barrera transversal que bloquea el valle interior. */
function valleyBarrier(lat: number, lon: number): number {
  return 2900 * gauss(lat + 9.3, 0.06) * gauss(lon + 77.6, 0.14);
}

/** Modelo de elevación [ROWS][COLS] en msnm (row 0 = norte, col 0 = oeste). */
export function buildDem(): number[][] {
  const dem: number[][] = [];
  for (let row = 0; row < ROWS; row++) {
    const line: number[] = [];
    for (let col = 0; col < COLS; col++) {
      const { lat, lon } = cellCenter(row, col);
      const relief = Math.max(
        baseTerrain(lon),
        blackRange(lat, lon),
        easternRange(lon),
        whiteCrest(lat, lon),
        valleyBarrier(lat, lon),
      );
      line.push(Math.round(clamp(relief + 250 * terrainNoise(row, col), 700, 6800)));
    }
    dem.push(line);
  }
  return dem;
}

const DEM = buildDem();

const gfsRowOf = (row: number): number => Math.min(GFS_ROWS - 1, Math.floor((row * GFS_ROWS) / ROWS));
const gfsColOf = (col: number): number => Math.min(GFS_COLS - 1, Math.floor((col * GFS_COLS) / COLS));

/** Elevación media de cada celda gruesa GFS: el modelo global no ve el micro-relieve. */
const GFS_ELEV: number[][] = (() => {
  const sum = Array.from({ length: GFS_ROWS }, () => new Array<number>(GFS_COLS).fill(0));
  const count = Array.from({ length: GFS_ROWS }, () => new Array<number>(GFS_COLS).fill(0));
  for (let row = 0; row < ROWS; row++) {
    for (let col = 0; col < COLS; col++) {
      const gr = gfsRowOf(row);
      const gc = gfsColOf(col);
      sum[gr][gc] += DEM[row][col];
      count[gr][gc] += 1;
    }
  }
  return sum.map((line, gr) => line.map((s, gc) => Math.round(s / count[gr][gc])));
})();

interface CellState {
  temp: number;
  rh: number;
  wind: number;
  windDir: number;
  risk: number;
}

/** Ciclo diurno: mínimo ~05:00, máximo ~14:00. Rango [-1, 1]. */
function diurnalFactor(hour: number): number {
  if (hour >= 5 && hour <= 14) return -Math.cos((Math.PI * (hour - 5)) / 9);
  const shifted = hour < 5 ? hour + 24 : hour;
  return Math.cos((Math.PI * (shifted - 14)) / 15);
}

/**
 * Estado atmosférico de una celda en una hora.
 * `jitter` en [-1, 1] aporta variabilidad determinista; con `gfs` se aplica
 * la versión suavizada (amplitud ×0.65, viento más uniforme).
 */
function computeState(elev: number, hourIndex: number, jitter: number, gfs: boolean): CellState {
  const hour = localHour(hourIndex);
  const diurnal = diurnalFactor(hour);

  const amp = (9 - 4 * clamp((elev - 1000) / 3500, 0, 1)) * (gfs ? GFS_AMPLITUDE : 1);
  const temp = round1(Math.max(MIN_TEMP, 24 - 0.006 * (elev - 900) + amp * diurnal + 1.5 * jitter));

  const night = hour >= 21 || hour <= 7;
  const fogBoost = night && elev < VALLEY_MAX ? 30 + 5 * jitter : 0;
  const rh = round1(clamp(100 - (temp + 4) * 2 + fogBoost, 5, 100));

  const windPhase = 0.5 + 0.5 * Math.cos((2 * Math.PI * (hour - 16)) / 24);
  const ridge = clamp((elev - 3500) / 2500, 0, 1);
  const calm = 1 + 5 * windPhase;
  const exposed = 25 + 45 * windPhase;
  const wind = round1(Math.max(0, lerp(calm, exposed, ridge) + 3 * jitter) * (gfs ? 0.85 : 1));

  const rawDir =
    ridge < 0.5
      ? (windPhase >= 0.5 ? 20 : 200) + 15 * jitter
      : (jitter + 1) * 180 + hour * 15;
  const windDir = Math.round(((rawDir % 360) + 360) % 360) % 360;

  const frostPts = temp < 0 ? clamp(-temp * 9, 0, 45) : 0;
  const windPts = clamp((wind - 25) * 1.4, 0, 25);
  const fogPts = elev < VALLEY_MAX && rh >= 92 ? 10 + 10 * clamp((rh - 92) / 8, 0, 1) : 0;
  const heatPts = temp > 30 ? clamp((temp - 30) * 5, 0, 15) : 0;
  const risk = round1(clamp(frostPts + windPts + fogPts + heatPts, 0, 100));

  return { temp, rh, wind, windDir, risk };
}

function cellState(row: number, col: number, hourIndex: number): CellState {
  return computeState(DEM[row][col], hourIndex, noise(row, col, hourIndex), false);
}

function gfsState(gr: number, gc: number, hourIndex: number): CellState {
  return computeState(GFS_ELEV[gr][gc], hourIndex, 0, true);
}

const LAYER_UNIT: Record<LayerKey, string> = {
  temp: "°C",
  risk: "0-100",
  wind: "km/h",
  rh: "%",
};

const LAYER_PICK: Record<LayerKey, (s: CellState) => number> = {
  temp: (s) => s.temp,
  rh: (s) => s.rh,
  wind: (s) => s.wind,
  risk: (s) => s.risk,
};

const DAY_NAMES = ["Dom", "Lun", "Mar", "Mié", "Jue", "Vie", "Sáb"];

/** Etiquetas "Mar 08/12 06:00" desde las 06:00 de hoy (hora local de Perú). */
export function timestampsLima(count: number): string[] {
  const today = new Date();
  const labels: string[] = [];
  for (let i = 0; i < count; i++) {
    const absoluteHour = START_HOUR + i;
    const hour = absoluteHour % 24;
    const dayOffset = Math.floor(absoluteHour / 24);
    const date = new Date(today.getFullYear(), today.getMonth(), today.getDate() + dayOffset, hour);
    labels.push(
      `${DAY_NAMES[date.getDay()]} ${pad2(date.getDate())}/${pad2(date.getMonth() + 1)} ${pad2(hour)}:00`,
    );
  }
  return labels;
}

function haversineKm(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const toRad = Math.PI / 180;
  const dLat = (lat2 - lat1) * toRad;
  const dLon = (lon2 - lon1) * toRad;
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(lat1 * toRad) * Math.cos(lat2 * toRad) * Math.sin(dLon / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.sqrt(a));
}

const LANDMARK_SEED: Omit<LandmarkDTO, "row" | "col">[] = [
  { id: "huaraz", name: "Huaraz", category: "city", lat: -9.525, lon: -77.527, elevation_m: 3052 },
  { id: "caraz", name: "Caraz", category: "city", lat: -9.045, lon: -77.77, elevation_m: 2256 },
  { id: "yungay", name: "Yungay", category: "valley", lat: -9.133, lon: -77.58, elevation_m: 2430 },
  { id: "laguna69", name: "Laguna 69", category: "lagoon", lat: -9.358, lon: -77.475, elevation_m: 3800 },
  { id: "pastoruri", name: "Pastoruri", category: "mountain", lat: -9.63, lon: -77.56, elevation_m: 5200 },
  { id: "chavin", name: "Chavín de Huántar", category: "valley", lat: -9.592, lon: -77.174, elevation_m: 3180 },
];

const LANDMARKS: LandmarkDTO[] = LANDMARK_SEED.map((landmark) => ({
  ...landmark,
  ...cellOfCoord(landmark.lat, landmark.lon),
}));

// El DEM sintético debe coincidir con la elevación real declarada de cada
// landmark (si no, Huaraz aparecería con 3633 msnm en el panel).
for (const lm of LANDMARKS) {
  if (DEM[lm.row]?.[lm.col] !== undefined) DEM[lm.row][lm.col] = lm.elevation_m;
}

export const MOCK_META: GridMetaDTO = {
  rows: ROWS,
  cols: COLS,
  cell_size_km: 3,
  bounds: MOCK_BOUNDS,
  hours_available: HOURS,
  timestamps_lima: timestampsLima(HOURS),
  dem: DEM,
  landmarks: LANDMARKS,
};

export function mockHealth(): HealthResponseDTO {
  const now = new Date();
  const cycle = `${now.getFullYear()}-${pad2(now.getMonth() + 1)}-${pad2(now.getDate())}T06:00Z`;
  return {
    status: "ok",
    model_name: "ApuCast-Ensemble-3km (mock)",
    gfs_cycle_utc: cycle,
    inference_ms: 340,
    cache_age_minutes: 18,
    is_fallback_cache: true,
  };
}

/** Grilla completa de una capa para la hora indicada (0..47). */
export function mockGrid(hourIndex: number, layer: LayerKey): GridSnapshotDTO {
  const hour = clampHour(hourIndex);
  const pick = LAYER_PICK[layer];
  const values: number[][] = [];
  const flat: number[] = [];
  for (let row = 0; row < ROWS; row++) {
    const line: number[] = [];
    for (let col = 0; col < COLS; col++) {
      const v = pick(cellState(row, col, hour));
      line.push(v);
      flat.push(v);
    }
    values.push(line);
  }

  const coarse: number[][] = [];
  for (let gr = 0; gr < GFS_ROWS; gr++) {
    const line: number[] = [];
    for (let gc = 0; gc < GFS_COLS; gc++) {
      line.push(pick(gfsState(gr, gc, hour)));
    }
    coarse.push(line);
  }

  return {
    hour_index: hour,
    timestamp_lima: timestampsLima(HOURS)[hour],
    layer,
    unit: LAYER_UNIT[layer],
    min_val: round1(Math.min(...flat)),
    max_val: round1(Math.max(...flat)),
    values,
    gfs_coarse_bounds: MOCK_BOUNDS,
    gfs_coarse_values: coarse,
  };
}

function feelsLike(temp: number, rh: number, wind: number): number {
  if (temp <= 10) {
    if (wind < 4.8) return round1(temp);
    const v = Math.pow(wind, 0.16);
    return round1(13.12 + 0.6215 * temp - 11.37 * v + 0.3965 * temp * v);
  }
  const vapor = (rh / 100) * 6.105 * Math.exp((17.27 * temp) / (237.7 + temp));
  const windMs = wind / 3.6;
  return round1(temp + 0.33 * vapor - 0.7 * windMs - 4);
}

function nearestLandmark(lat: number, lon: number): LandmarkDTO {
  let best = LANDMARKS[0];
  let bestDist = Infinity;
  for (const landmark of LANDMARKS) {
    const dist = haversineKm(lat, lon, landmark.lat, landmark.lon);
    if (dist < bestDist) {
      bestDist = dist;
      best = landmark;
    }
  }
  return best;
}

/** Riesgo global: pico del índice en las horas nocturnas (21:00–07:00) de las 48 h. */
function overallRisk(hourly: HourlyPointStatDTO[]): RiskLevel {
  let peak = 0;
  for (const h of hourly) {
    const hour = localHour(h.hour_index);
    const night = hour >= 21 || hour <= 7;
    if (night && h.risk_score > peak) peak = h.risk_score;
  }
  if (peak >= 75) return "extreme";
  if (peak >= 50) return "high";
  if (peak >= 25) return "moderate";
  return "low";
}

const FROST_TITLES: Record<RiskLevel, string> = {
  low: "Riesgo bajo de helada nocturna",
  moderate: "Riesgo moderado de helada nocturna",
  high: "Riesgo alto de helada nocturna",
  extreme: "Riesgo extremo de helada nocturna",
};

function buildAlerts(hourly: HourlyPointStatDTO[], elevation: number): AlertItemDTO[] {
  const alerts: AlertItemDTO[] = [];
  const coldest = hourly.reduce((min, h) => (h.temp_c < min.temp_c ? h : min), hourly[0]);
  const hottest = hourly.reduce((max, h) => (h.temp_c > max.temp_c ? h : max), hourly[0]);
  const windiest = hourly.reduce((max, h) => (h.wind_kmh > max.wind_kmh ? h : max), hourly[0]);

  if (coldest.temp_c < 0) {
    const level: RiskLevel = coldest.temp_c < -8 ? "extreme" : coldest.temp_c < -3 ? "high" : "moderate";
    const windText = coldest.wind_kmh < 6 ? "viento calmo" : `viento de ${Math.round(coldest.wind_kmh)} km/h`;
    alerts.push({
      type: "frost",
      level,
      title: FROST_TITLES[level],
      detail: `Mínima de ${coldest.temp_c.toFixed(1)} °C a las ${coldest.timestamp_lima} con ${windText}.`,
      action: "Activar riego preventivo o cobertura antes de las 22:00.",
    });
  }

  const windy = hourly.filter((h) => h.wind_kmh > 40);
  if (windy.length > 0) {
    const level: RiskLevel = windiest.wind_kmh >= 60 ? "extreme" : "high";
    alerts.push({
      type: "wind",
      level,
      title: level === "extreme" ? "Viento extremo en zonas altas" : "Viento fuerte en zonas altas",
      detail: `Ráfagas de hasta ${Math.round(windiest.wind_kmh)} km/h a las ${windiest.timestamp_lima}; ${windy.length} h por encima de 40 km/h.`,
      action: "Postergar aspersiones y asegurar tutores en cultivos en altura.",
    });
  }

  const misty = hourly.filter((h) => h.rh_pct >= 92);
  if (elevation < VALLEY_MAX && misty.length > 0) {
    const peakRh = misty.reduce((max, h) => (h.rh_pct > max.rh_pct ? h : max), misty[0]);
    const first = misty[0];
    const last = misty[misty.length - 1];
    alerts.push({
      type: "fog",
      level: misty.length >= 6 ? "high" : "moderate",
      title: "Niebla persistente en el fondo de valle",
      detail: `Humedad de hasta ${Math.round(peakRh.rh_pct)} % entre las ${first.timestamp_lima} y las ${last.timestamp_lima} (${misty.length} h con HR ≥ 92 %).`,
      action: "Evitar aspersiones hasta que se disipe la niebla (aprox. 08:00).",
    });
  }

  if (hottest.temp_c > 30) {
    const hotHours = hourly.filter((h) => h.temp_c > 30).length;
    alerts.push({
      type: "heat",
      level: hottest.temp_c >= 34 ? "high" : "moderate",
      title: "Calor intenso en el valle",
      detail: `Pico de ${hottest.temp_c.toFixed(1)} °C a las ${hottest.timestamp_lima}, con ${hotHours} h por encima de 30 °C.`,
      action: "Programar riego profundo antes de las 10:00.",
    });
  }

  if (alerts.length === 0) {
    alerts.push({
      type: "safe",
      level: "low",
      title: "Sin riesgos críticos en las próximas 48 h",
      detail: `Temperatura entre ${coldest.temp_c.toFixed(1)} °C y ${hottest.temp_c.toFixed(1)} °C; viento máximo de ${Math.round(windiest.wind_kmh)} km/h.`,
      action: "Mantener monitoreo estándar.",
    });
  }

  return alerts;
}

/** Pronóstico de punto (celda row/col) con 48 horas, comparación GFS y alertas. */
export function mockPoint(row: number, col: number, hourIndex: number): PointForecastDTO {
  const r = clamp(Math.floor(row), 0, ROWS - 1);
  const c = clamp(Math.floor(col), 0, COLS - 1);
  const hour = clampHour(hourIndex);
  const { lat, lon } = cellCenter(r, c);
  const elevation = DEM[r][c];
  const gr = gfsRowOf(r);
  const gc = gfsColOf(c);

  const hourly: HourlyPointStatDTO[] = [];
  for (let h = 0; h < HOURS; h++) {
    const s = cellState(r, c, h);
    const g = gfsState(gr, gc, h);
    hourly.push({
      hour_index: h,
      timestamp_lima: `${pad2(localHour(h))}:00`,
      temp_c: s.temp,
      gfs_temp_c: g.temp,
      rh_pct: s.rh,
      wind_kmh: s.wind,
      wind_dir_deg: s.windDir,
      feels_like_c: feelsLike(s.temp, s.rh, s.wind),
      risk_score: s.risk,
    });
  }

  const current = hourly[hour];
  return {
    row: r,
    col: c,
    lat,
    lon,
    elevation_m: elevation,
    nearest_landmark: nearestLandmark(lat, lon).name,
    current_hour_index: hour,
    delta_vs_gfs_c: round1(current.temp_c - current.gfs_temp_c),
    overall_risk: overallRisk(hourly),
    alerts: buildAlerts(hourly, elevation),
    hourly,
  };
}
