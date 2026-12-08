import type { LayerKey } from "../types/api";

export type RGBA = readonly [number, number, number, number]; // 0..255, alfa 0..255

export interface ColorStop {
  offset: number; // 0..1
  color: RGBA;
}

export interface LayerScale {
  key: LayerKey;
  label: string;
  unit: string;
  domain: [number, number];
  stops: ColorStop[];
}

const stop = (offset: number, color: RGBA): ColorStop => ({ offset, color });

export const LAYER_SCALES: Record<LayerKey, LayerScale> = {
  temp: {
    key: "temp",
    label: "Temperatura",
    unit: "°C",
    domain: [-15, 28],
    stops: [
      stop(0, [11, 29, 81, 255]),
      stop(0.18, [30, 132, 229, 255]),
      stop(0.38, [34, 211, 238, 255]),
      stop(0.58, [74, 222, 128, 255]),
      stop(0.78, [250, 204, 21, 255]),
      stop(1, [239, 68, 68, 255]),
    ],
  },
  risk: {
    key: "risk",
    label: "Riesgo compuesto",
    unit: "0-100",
    domain: [0, 100],
    stops: [
      stop(0, [34, 197, 94, 255]),
      stop(0.35, [250, 204, 21, 255]),
      stop(0.6, [249, 115, 22, 255]),
      stop(0.8, [239, 68, 68, 255]),
      stop(1, [127, 29, 29, 255]),
    ],
  },
  wind: {
    key: "wind",
    label: "Viento",
    unit: "km/h",
    domain: [0, 70],
    stops: [
      stop(0, [186, 230, 253, 60]),
      stop(0.25, [56, 189, 248, 220]),
      stop(0.5, [129, 140, 248, 235]),
      stop(0.75, [168, 85, 247, 245]),
      stop(1, [232, 121, 249, 255]),
    ],
  },
  rh: {
    key: "rh",
    label: "Humedad",
    unit: "%",
    domain: [0, 100],
    stops: [
      stop(0, [253, 230, 138, 255]),
      stop(0.35, [167, 243, 208, 255]),
      stop(0.65, [56, 189, 248, 255]),
      stop(1, [29, 78, 216, 255]),
    ],
  },
};

export function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

/** Normaliza value dentro de range (clampeando) → 0..1. Si range inválido, devuelve 0.5 */
export function normalize(value: number, range: readonly [number, number]): number {
  const [min, max] = range;
  if (!(max > min) || !Number.isFinite(value)) return 0.5;
  return clamp((value - min) / (max - min), 0, 1);
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/** Posición 0..1 sobre la paleta para un valor, según el range efectivo. */
function paletteT(scale: LayerScale, value: number, range?: readonly [number, number]): number {
  if (range === undefined) return normalize(value, scale.domain);
  if (!(range[1] > range[0])) return 0.5;
  const lo = Math.max(range[0], scale.domain[0]);
  const hi = Math.min(range[1], scale.domain[1]);
  return hi > lo ? normalize(value, [lo, hi]) : normalize(value, scale.domain);
}

function colorAt(stops: readonly ColorStop[], t: number): RGBA {
  const first = stops[0];
  if (t <= first.offset) return first.color;
  for (let i = 1; i < stops.length; i++) {
    const next = stops[i];
    if (t <= next.offset) {
      const prev = stops[i - 1];
      const span = next.offset - prev.offset;
      const k = span > 0 ? (t - prev.offset) / span : 0;
      const ch = (idx: 0 | 1 | 2 | 3) =>
        clamp(Math.round(lerp(prev.color[idx], next.color[idx], k)), 0, 255);
      return [ch(0), ch(1), ch(2), ch(3)];
    }
  }
  return stops[stops.length - 1].color;
}

/** Interpola linealmente entre los stops vecinos. `range` opcional define el mapeo valor→0..1 (default: scale.domain). El range se recorta al domain. */
export function sampleColor(scale: LayerScale, value: number, range?: readonly [number, number]): RGBA {
  return colorAt(scale.stops, paletteT(scale, value, range));
}

/** "rgba(r, g, b, a)" con a = alfa/255 (3 dec) */
export function rgbaCss(c: RGBA): string {
  const alpha = Number((c[3] / 255).toFixed(3));
  return `rgba(${c[0]}, ${c[1]}, ${c[2]}, ${alpha})`;
}

/** Gradiente CSS horizontal para el divisor de leyenda, mapeado al range efectivo. */
export function legendGradient(scale: LayerScale, range?: readonly [number, number]): string {
  const [min, max] = scale.domain;
  let lo = min;
  let hi = max;
  if (range !== undefined && range[1] > range[0]) {
    const clippedLo = Math.max(range[0], min);
    const clippedHi = Math.min(range[1], max);
    if (clippedHi > clippedLo) {
      lo = clippedLo;
      hi = clippedHi;
    }
  }
  const effective: [number, number] = [lo, hi];

  const positions = [0, ...scale.stops.map((s) => s.offset).filter((p) => p > 0 && p < 1), 1];
  const parts = positions.map((p) => {
    const color = sampleColor(scale, lerp(lo, hi, p), effective);
    return `${rgbaCss(color)} ${Number((p * 100).toFixed(2))}%`;
  });
  return `linear-gradient(90deg, ${parts.join(", ")})`;
}
