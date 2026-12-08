import type { GridBoundsDTO } from "../types/api";
import { clamp, sampleColor, type LayerScale, type RGBA } from "./colorScales";

export const ROWS = 70;
export const COLS = 35;

export interface CellRef {
  row: number;
  col: number;
}

export type GPosition = [number, number];

export interface GLineStringGeometry {
  type: "LineString";
  coordinates: GPosition[];
}

export interface GPolygonGeometry {
  type: "Polygon";
  coordinates: GPosition[][];
}

export type GGeometry = GLineStringGeometry | GPolygonGeometry;

export interface GFeature<G extends GGeometry = GGeometry> {
  type: "Feature";
  geometry: G;
  properties: Record<string, unknown>;
}

export interface GFeatureCollection<G extends GGeometry = GGeometry> {
  type: "FeatureCollection";
  features: GFeature<G>[];
}

/** Latitud del borde i (0 = norte, rows = sur). Exacta en los extremos. */
function latAt(bounds: GridBoundsDTO, rows: number, i: number): number {
  return i >= rows ? bounds.south : bounds.north - (i * (bounds.north - bounds.south)) / rows;
}

/** Longitud del borde j (0 = oeste, cols = este). Exacta en los extremos. */
function lonAt(bounds: GridBoundsDTO, cols: number, j: number): number {
  return j >= cols ? bounds.east : bounds.west + (j * (bounds.east - bounds.west)) / cols;
}

function cellIndex(
  bounds: GridBoundsDTO,
  rows: number,
  cols: number,
  lat: number,
  lon: number,
): CellRef | null {
  if (lat > bounds.north || lat < bounds.south || lon < bounds.west || lon > bounds.east) {
    return null;
  }
  const rowFrac = ((bounds.north - lat) / (bounds.north - bounds.south)) * rows;
  const colFrac = ((lon - bounds.west) / (bounds.east - bounds.west)) * cols;
  return {
    row: clamp(Math.floor(rowFrac), 0, rows - 1),
    col: clamp(Math.floor(colFrac), 0, cols - 1),
  };
}

/** lat/lon → celda. row 0 = north (borde norte). Devuelve null si está fuera de bounds. */
export function latLonToCell(bounds: GridBoundsDTO, lat: number, lon: number): CellRef | null {
  return cellIndex(bounds, ROWS, COLS, lat, lon);
}

/** Centro geográfico de una celda (clampeada a los límites de la grilla). */
export function cellCenter(
  bounds: GridBoundsDTO,
  row: number,
  col: number,
): { lat: number; lon: number } {
  const r = clamp(row, 0, ROWS - 1);
  const c = clamp(col, 0, COLS - 1);
  return {
    lat: (latAt(bounds, ROWS, r) + latAt(bounds, ROWS, r + 1)) / 2,
    lon: (lonAt(bounds, COLS, c) + lonAt(bounds, COLS, c + 1)) / 2,
  };
}

/** Feature<Polygon> de UNA celda: anillo cerrado en sentido horario (NO, NE, SE, SO, NO). */
export function cellPolygonFeature(
  bounds: GridBoundsDTO,
  row: number,
  col: number,
  rows: number = ROWS,
  cols: number = COLS,
): GFeature<GPolygonGeometry> {
  const r = clamp(row, 0, rows - 1);
  const c = clamp(col, 0, cols - 1);
  const north = latAt(bounds, rows, r);
  const south = latAt(bounds, rows, r + 1);
  const west = lonAt(bounds, cols, c);
  const east = lonAt(bounds, cols, c + 1);
  const ring: GPosition[] = [
    [west, north],
    [east, north],
    [east, south],
    [west, south],
    [west, north],
  ];
  return {
    type: "Feature",
    geometry: { type: "Polygon", coordinates: [ring] },
    properties: { row: r, col: c },
  };
}

/**
 * Grilla de LÍNEAS: (rows+1) horizontales + (cols+1) verticales = 107 líneas con rows=70, cols=35.
 * Cada LineString cruza TODO el bounds (líneas completas, no por celda).
 */
export function gridLineFeatures(
  bounds: GridBoundsDTO,
  rows: number = ROWS,
  cols: number = COLS,
): GFeatureCollection<GLineStringGeometry> {
  const features: GFeature<GLineStringGeometry>[] = [];
  for (let i = 0; i <= rows; i++) {
    const lat = latAt(bounds, rows, i);
    features.push({
      type: "Feature",
      geometry: {
        type: "LineString",
        coordinates: [
          [bounds.west, lat],
          [bounds.east, lat],
        ],
      },
      properties: { orientation: "horizontal", index: i },
    });
  }
  for (let j = 0; j <= cols; j++) {
    const lon = lonAt(bounds, cols, j);
    features.push({
      type: "Feature",
      geometry: {
        type: "LineString",
        coordinates: [
          [lon, bounds.north],
          [lon, bounds.south],
        ],
      },
      properties: { orientation: "vertical", index: j },
    });
  }
  return { type: "FeatureCollection", features };
}

/** Coordenadas de las 4 esquinas de una imagen para MapLibre (tipo `Coordinates`). */
export type GImageCoordinates = [
  [number, number],
  [number, number],
  [number, number],
  [number, number],
];

/**
 * 4 esquinas para MapLibre `ImageSource`.
 * MapLibre exige: esquina superior izquierda de la imagen y sentido horario
 * → NO, NE, SE, SO (fila 0 del canvas = norte = arriba).
 */
export function imageSourceCoordinates(bounds: GridBoundsDTO): GImageCoordinates {
  return [
    [bounds.west, bounds.north],
    [bounds.east, bounds.north],
    [bounds.east, bounds.south],
    [bounds.west, bounds.south],
  ];
}

/** Dimensiones de la matriz coarse GFS usada por el backend. */
export const GFS_ROWS = 8;
export const GFS_COLS = 5;

/** Bounds de la fuente de imagen coarse GFS (mismos bounds que la grilla fina). */
export function gfsImageCoordinates(bounds: GridBoundsDTO): GImageCoordinates {
  return imageSourceCoordinates(bounds);
}

/**
 * Dibuja la matriz en un canvas de tamaño cols×rows (1 px por celda).
 * values[row][col] con row 0 = norte → canvas y = 0 (primera fila arriba).
 * opts.smooth === true (default) → suavizado al escalar por CSS;
 * opts.smooth === false → escalado por bloques "pixelated".
 * clearCanvas primero. NO hace escala en el canvas (siempre cols×rows px).
 */
export function renderMatrixToCanvas(
  canvas: HTMLCanvasElement,
  values: number[][],
  range: readonly [number, number],
  scale: LayerScale,
  opts?: { smooth?: boolean },
): void {
  const smooth = opts?.smooth ?? true;
  const rows = values.length;
  const cols = rows > 0 ? values[0].length : 0;

  canvas.width = cols;
  canvas.height = rows;
  canvas.style.imageRendering = smooth ? "auto" : "pixelated";

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.imageSmoothingEnabled = smooth;
  ctx.clearRect(0, 0, cols, rows);
  if (rows === 0 || cols === 0) return;

  const image = ctx.createImageData(cols, rows);
  const data = image.data;
  for (let r = 0; r < rows; r++) {
    const line = values[r];
    for (let c = 0; c < cols; c++) {
      const color = cellColor(scale, line[c], range);
      const idx = (r * cols + c) * 4;
      data[idx] = color[0];
      data[idx + 1] = color[1];
      data[idx + 2] = color[2];
      data[idx + 3] = color[3];
    }
  }
  ctx.putImageData(image, 0, 0);
}

/**
 * Dibuja una capa combinada de Temperatura + Viento (sensación térmica visual):
 * - El tono base viene de la temperatura (azul helado -> verde templado -> amarillo/naranja cálido).
 * - El viento fuerte (> 18 km/h) añade un matiz frío/violeta-cian proporcional a su intensidad,
 *   haciendo visibles las quebradas y pasos ventosos sobre el mapa térmico.
 */
export function renderTempWindToCanvas(
  canvas: HTMLCanvasElement,
  tempValues: number[][],
  windValues: number[][] | null,
  tempRange: readonly [number, number],
  tempScale: LayerScale,
  opts?: { smooth?: boolean },
): void {
  const smooth = opts?.smooth ?? true;
  const rows = tempValues.length;
  const cols = rows > 0 ? tempValues[0].length : 0;

  canvas.width = cols;
  canvas.height = rows;
  canvas.style.imageRendering = smooth ? "auto" : "pixelated";

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.imageSmoothingEnabled = smooth;
  ctx.clearRect(0, 0, cols, rows);
  if (rows === 0 || cols === 0) return;

  const image = ctx.createImageData(cols, rows);
  const data = image.data;
  for (let r = 0; r < rows; r++) {
    const tLine = tempValues[r];
    const wLine = windValues?.[r];
    for (let c = 0; c < cols; c++) {
      const tVal = tLine[c];
      const wVal = wLine ? wLine[c] : 0;
      // Ajuste perceptual de sensación térmica por viento en el color
      const windChillOffset = Number.isFinite(wVal) && wVal > 12 ? Math.min(4.5, (wVal - 12) * 0.1) : 0;
      const base = cellColor(tempScale, tVal - windChillOffset, tempRange);

      // Mezcla sutil de viento fuerte hacia violeta-cian para destacar ráfagas
      const windFactor = Number.isFinite(wVal) ? clamp((wVal - 18) / 38, 0, 0.45) : 0;
      const idx = (r * cols + c) * 4;
      data[idx] = Math.round(base[0] * (1 - windFactor) + 129 * windFactor);
      data[idx + 1] = Math.round(base[1] * (1 - windFactor) + 140 * windFactor);
      data[idx + 2] = Math.round(base[2] * (1 - windFactor) + 248 * windFactor);
      data[idx + 3] = base[3];
    }
  }
  ctx.putImageData(image, 0, 0);
}

/** Document.createElement("canvas") con width/height dados (solo en navegador). */
export function createMatrixCanvas(cols: number, rows: number): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = cols;
  canvas.height = rows;
  return canvas;
}

/** Color RGBA de una celda (para tooltips/leyendas). Valores no finitos → transparente. */
export function cellColor(
  scale: LayerScale,
  value: number,
  range?: readonly [number, number],
): RGBA {
  if (!Number.isFinite(value)) return [0, 0, 0, 0];
  return sampleColor(scale, value, range);
}

/** Elevación de la celda más cercana a lat/lon dentro de un DEM, o null fuera. */
export function elevationAtCell(
  dem: number[][],
  bounds: GridBoundsDTO,
  lat: number,
  lon: number,
): number | null {
  const rows = dem.length;
  const cols = rows > 0 ? dem[0].length : 0;
  if (rows === 0 || cols === 0) return null;
  const cell = cellIndex(bounds, rows, cols, lat, lon);
  if (!cell) return null;
  return dem[cell.row][cell.col];
}
