import type {
  GridMetaDTO,
  GridSnapshotDTO,
  HealthResponseDTO,
  LayerKey,
  PointForecastDTO,
} from "../types/api";
import { COLS, MOCK_META, ROWS, mockGrid, mockHealth, mockPoint } from "./mockData";

export type ApiMode = "live" | "mock";

const TIMEOUT_MS = 8000;

/** Limpia la URL base: sin espacios ni barras finales. Cadena vacía = sin backend. */
export function normalizeBase(raw: string | undefined): string {
  if (raw === undefined) return "";
  return raw.trim().replace(/\/+$/, "");
}

const BASE = normalizeBase(import.meta.env.VITE_API_BASE_URL);

let mode: ApiMode = BASE === "" ? "mock" : "live";
const listeners = new Set<(current: ApiMode) => void>();

export function getApiMode(): ApiMode {
  return mode;
}

/** Suscribe un callback a los cambios de modo. Devuelve la función de desuscripción. */
export function onApiModeChange(cb: (current: ApiMode) => void): () => void {
  listeners.add(cb);
  return () => {
    listeners.delete(cb);
  };
}

function setMode(next: ApiMode): void {
  if (next === mode) return;
  mode = next;
  listeners.forEach((cb) => {
    try {
      cb(next);
    } catch (err) {
      console.error("[ApuCast] Un suscriptor de modo API falló", err);
    }
  });
}

async function getJson(path: string): Promise<unknown> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const res = await fetch(BASE + path, { signal: controller.signal });
    if (!res.ok) throw new Error(`HTTP ${res.status} en ${path}`);
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

function isRecord(v: unknown): v is object {
  return typeof v === "object" && v !== null;
}

function isHealth(v: unknown): v is HealthResponseDTO {
  return isRecord(v) && typeof (v as Partial<HealthResponseDTO>).inference_ms === "number";
}

function isMeta(v: unknown): v is GridMetaDTO {
  if (!isRecord(v)) return false;
  const m = v as Partial<GridMetaDTO>;
  return (
    m.rows === ROWS &&
    m.cols === COLS &&
    Array.isArray(m.dem) &&
    Array.isArray(m.landmarks) &&
    Array.isArray(m.timestamps_lima) &&
    m.timestamps_lima.length > 0
  );
}

function isGrid(v: unknown): v is GridSnapshotDTO {
  if (!isRecord(v)) return false;
  const g = v as Partial<GridSnapshotDTO>;
  return (
    Array.isArray(g.values) &&
    g.values.length === ROWS &&
    Array.isArray(g.values[0]) &&
    g.values[0].length === COLS
  );
}

function isPoint(v: unknown): v is PointForecastDTO {
  if (!isRecord(v)) return false;
  const p = v as Partial<PointForecastDTO>;
  return Array.isArray(p.hourly) && p.hourly.length > 0 && typeof p.delta_vs_gfs_c === "number";
}

/**
 * Pide al backend y valida la forma de la respuesta. Ante cualquier fallo
 * cambia a modo mock y devuelve el dato simulado, sin lanzar excepciones.
 */
async function requestLive<T>(
  path: string,
  isValid: (data: unknown) => data is T,
  fallback: () => T,
): Promise<T> {
  if (mode === "mock") return fallback();
  try {
    const data = await getJson(path);
    if (!isValid(data)) throw new Error(`Respuesta con forma inesperada en ${path}`);
    return data;
  } catch (err) {
    console.warn(`[ApuCast] Backend no disponible (${path}); se usan datos mock.`, err);
    setMode("mock");
    return fallback();
  }
}

export async function fetchHealth(): Promise<HealthResponseDTO> {
  return requestLive("/health", isHealth, mockHealth);
}

export async function fetchMeta(): Promise<GridMetaDTO> {
  return requestLive("/meta", isMeta, () => MOCK_META);
}

export async function fetchGrid(hourIndex: number, layer: LayerKey): Promise<GridSnapshotDTO> {
  return requestLive(
    `/grid?hour_index=${hourIndex}&layer=${layer}`,
    isGrid,
    () => mockGrid(hourIndex, layer),
  );
}

export async function fetchPoint(row: number, col: number, hourIndex: number): Promise<PointForecastDTO> {
  return requestLive(
    `/point?row=${row}&col=${col}&hour_index=${hourIndex}`,
    isPoint,
    () => mockPoint(row, col, hourIndex),
  );
}
