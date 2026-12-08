import { describe, it, expect } from "vitest";
import {
  LAYER_SCALES,
  clamp,
  legendGradient,
  normalize,
  rgbaCss,
  sampleColor,
  type LayerScale,
} from "./colorScales";

describe("LAYER_SCALES", () => {
  it("tiene las 4 claves de capa", () => {
    expect(Object.keys(LAYER_SCALES).sort()).toEqual(["rh", "risk", "temp", "wind"]);
  });

  it("cada escala tiene stops que van de 0 a 1 en orden ascendente y domain válido", () => {
    for (const scale of Object.values(LAYER_SCALES)) {
      expect(scale.domain[0]).toBeLessThan(scale.domain[1]);
      expect(scale.stops[0].offset).toBe(0);
      expect(scale.stops[scale.stops.length - 1].offset).toBe(1);
      for (let i = 1; i < scale.stops.length; i++) {
        expect(scale.stops[i].offset).toBeGreaterThan(scale.stops[i - 1].offset);
      }
    }
  });
});

describe("normalize / clamp", () => {
  it("normaliza y clampea al rango", () => {
    expect(normalize(-5, [0, 10])).toBe(0);
    expect(normalize(15, [0, 10])).toBe(1);
    expect(normalize(5, [0, 10])).toBe(0.5);
  });

  it("devuelve 0.5 si el range es inválido", () => {
    expect(normalize(5, [10, 10])).toBe(0.5);
    expect(normalize(5, [10, 0])).toBe(0.5);
  });

  it("clamp limita el valor", () => {
    expect(clamp(-1, 0, 10)).toBe(0);
    expect(clamp(11, 0, 10)).toBe(10);
    expect(clamp(3, 0, 10)).toBe(3);
  });
});

describe("sampleColor", () => {
  it("en los extremos del dominio devuelve el primer y último stop", () => {
    for (const scale of Object.values(LAYER_SCALES)) {
      expect(sampleColor(scale, scale.domain[0])).toEqual(scale.stops[0].color);
      expect(sampleColor(scale, scale.domain[1])).toEqual(scale.stops[scale.stops.length - 1].color);
    }
  });

  it("temp se vuelve más cálido (canal rojo no decreciente) entre 0.4 y 0.78 del dominio", () => {
    const scale = LAYER_SCALES.temp;
    const [min, max] = scale.domain;
    const fractions = [0.4, 0.5, 0.6, 0.7, 0.78];
    const reds = fractions.map((f) => sampleColor(scale, min + f * (max - min))[0]);
    for (let i = 1; i < reds.length; i++) {
      expect(reds[i]).toBeGreaterThanOrEqual(reds[i - 1]);
    }
  });

  it("temp: valores fríos son más azules que rojos y valores cálidos más rojos que azules", () => {
    const cold = sampleColor(LAYER_SCALES.temp, -12);
    const hot = sampleColor(LAYER_SCALES.temp, 25);
    expect(cold[2]).toBeGreaterThan(cold[0]);
    expect(hot[0]).toBeGreaterThan(hot[2]);
  });

  it("con range recortado al domain no lanza y devuelve un RGBA válido", () => {
    const scale: LayerScale = {
      key: "risk",
      label: "Riesgo compuesto",
      unit: "0-100",
      domain: [0, 100],
      stops: LAYER_SCALES.risk.stops,
    };
    const color = sampleColor(scale, 105, [90, 120]);
    expect(color).toHaveLength(4);
    for (const channel of color) {
      expect(Number.isInteger(channel)).toBe(true);
      expect(channel).toBeGreaterThanOrEqual(0);
      expect(channel).toBeLessThanOrEqual(255);
    }
  });
});

describe("rgbaCss", () => {
  it("formatea RGBA con alfa normalizado", () => {
    expect(rgbaCss([255, 0, 0, 255])).toBe("rgba(255, 0, 0, 1)");
    expect(rgbaCss([0, 0, 0, 0])).toBe("rgba(0, 0, 0, 0)");
  });
});

describe("legendGradient", () => {
  it("temp produce un linear-gradient con al menos 6 paradas rgba", () => {
    const css = legendGradient(LAYER_SCALES.temp);
    expect(css).toContain("linear-gradient");
    const stops = css.match(/rgba\(/g) ?? [];
    expect(stops.length).toBeGreaterThanOrEqual(6);
  });

  it("con range [0, 50] sobre domain [0, 100] la primera parada está en 0% y la última en 100%", () => {
    const scale: LayerScale = {
      key: "risk",
      label: "Riesgo compuesto",
      unit: "0-100",
      domain: [0, 100],
      stops: LAYER_SCALES.risk.stops,
    };
    const css = legendGradient(scale, [0, 50]);
    const percents = [...css.matchAll(/rgba\([^)]*\) ([\d.]+)%/g)].map((m) => Number(m[1]));
    expect(percents[0]).toBe(0);
    expect(percents[percents.length - 1]).toBe(100);
  });
});
