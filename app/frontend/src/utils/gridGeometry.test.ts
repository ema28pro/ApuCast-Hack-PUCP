import { describe, it, expect } from "vitest";
import type { GridBoundsDTO } from "../types/api";
import {
  cellCenter,
  cellPolygonFeature,
  elevationAtCell,
  gridLineFeatures,
  imageSourceCoordinates,
  latLonToCell,
} from "./gridGeometry";

const B: GridBoundsDTO = { north: -8.4, south: -10.5, west: -78.2, east: -77.0 };
const DLAT = (B.north - B.south) / 70;
const DLON = (B.east - B.west) / 35;

describe("latLonToCell", () => {
  it("el centro del dominio cae en la fila ≈34/35 y columna ≈17", () => {
    const cell = latLonToCell(B, (B.north + B.south) / 2, (B.west + B.east) / 2);
    expect(cell).not.toBeNull();
    expect([34, 35]).toContain(cell!.row);
    expect(cell!.col).toBe(17);
  });

  it("borde norte → row 0", () => {
    expect(latLonToCell(B, B.north - 0.001, -77.6)?.row).toBe(0);
  });

  it("borde sur → row 69", () => {
    expect(latLonToCell(B, B.south + 0.001, -77.6)?.row).toBe(69);
  });

  it("fuera de bounds → null", () => {
    expect(latLonToCell(B, -7, -77.6)).toBeNull();
  });

  it("invariante: latLonToCell(cellCenter(r, c)) devuelve (r, c)", () => {
    const cells: [number, number][] = [
      [0, 0],
      [34, 17],
      [69, 34],
      [10, 5],
    ];
    for (const [row, col] of cells) {
      const center = cellCenter(B, row, col);
      expect(latLonToCell(B, center.lat, center.lon)).toEqual({ row, col });
    }
  });
});

describe("gridLineFeatures", () => {
  const fc = gridLineFeatures(B);

  it("produce 71 horizontales + 36 verticales = 107 LineString", () => {
    expect(fc.type).toBe("FeatureCollection");
    expect(fc.features.length).toBe(71 + 36);
    expect(fc.features.length).toBe(107);
    for (const f of fc.features) {
      expect(f.type).toBe("Feature");
      expect(f.geometry.type).toBe("LineString");
    }
  });

  it("las primeras 71 son horizontales y las últimas 36 verticales", () => {
    fc.features.slice(0, 71).forEach((f) => {
      const [a, b] = f.geometry.coordinates;
      expect(a[1]).toBe(b[1]);
      expect(a[0]).not.toBe(b[0]);
    });
    fc.features.slice(71).forEach((f) => {
      const [a, b] = f.geometry.coordinates;
      expect(a[0]).toBe(b[0]);
      expect(a[1]).not.toBe(b[1]);
    });
  });
});

describe("cellPolygonFeature", () => {
  it("la celda (0,0) tiene un anillo de 5 posiciones que empieza en (west, north)", () => {
    const f = cellPolygonFeature(B, 0, 0);
    expect(f.type).toBe("Feature");
    expect(f.geometry.type).toBe("Polygon");
    expect(f.geometry.coordinates).toHaveLength(1);
    const ring = f.geometry.coordinates[0];
    expect(ring).toHaveLength(5);
    expect(ring[0][0]).toBeCloseTo(B.west, 9);
    expect(ring[0][1]).toBeCloseTo(B.north, 9);
    expect(ring[4]).toEqual(ring[0]);
  });

  it("la celda (69,34) empieza en su esquina noroeste (east - dLon, south + dLat)", () => {
    const f = cellPolygonFeature(B, 69, 34);
    const first = f.geometry.coordinates[0][0];
    expect(first[0]).toBeCloseTo(B.east - DLON, 9);
    expect(first[1]).toBeCloseTo(B.south + DLAT, 9);
  });
});

describe("imageSourceCoordinates", () => {
  it("devuelve NO, NE, SE, SO en ese orden (top-left horario, como exige MapLibre)", () => {
    expect(imageSourceCoordinates(B)).toEqual([
      [B.west, B.north],
      [B.east, B.north],
      [B.east, B.south],
      [B.west, B.south],
    ]);
  });
});

describe("elevationAtCell", () => {
  it("devuelve el valor exacto del DEM en la celda del centro", () => {
    const dem: number[][] = [];
    for (let r = 0; r < 70; r++) {
      const row: number[] = [];
      for (let c = 0; c < 35; c++) row.push(r * 100 + c);
      dem.push(row);
    }
    const center = cellCenter(B, 34, 17);
    expect(elevationAtCell(dem, B, center.lat, center.lon)).toBe(34 * 100 + 17);
  });

  it("devuelve null fuera de bounds", () => {
    const dem = Array.from({ length: 70 }, () => new Array<number>(35).fill(1));
    expect(elevationAtCell(dem, B, -7, -77.6)).toBeNull();
  });
});
