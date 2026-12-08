import {
  COLS,
  MOCK_BOUNDS,
  MOCK_META,
  ROWS,
  mockGrid,
  mockPoint,
  timestampsLima,
} from "./mockData";

describe("MOCK_META", () => {
  it("tiene dimensiones, bounds, timestamps y landmarks coherentes", () => {
    expect(MOCK_META.rows).toBe(70);
    expect(MOCK_META.cols).toBe(35);
    expect(MOCK_META.bounds).toEqual({ north: -8.4, south: -10.5, west: -78.2, east: -77.0 });
    expect(MOCK_BOUNDS).toEqual(MOCK_META.bounds);
    expect(MOCK_META.timestamps_lima.length).toBe(48);
    expect(MOCK_META.landmarks.length).toBe(6);
    for (const landmark of MOCK_META.landmarks) {
      expect(landmark.row).toBeGreaterThanOrEqual(0);
      expect(landmark.row).toBeLessThanOrEqual(69);
      expect(landmark.col).toBeGreaterThanOrEqual(0);
      expect(landmark.col).toBeLessThanOrEqual(34);
    }
  });

  it("el DEM es de 70x35 con elevaciones entre 500 y 6900 m", () => {
    expect(MOCK_META.dem.length).toBe(70);
    for (const line of MOCK_META.dem) {
      expect(line.length).toBe(35);
      for (const elev of line) {
        expect(elev).toBeGreaterThanOrEqual(500);
        expect(elev).toBeLessThanOrEqual(6900);
      }
    }
  });
});

describe("timestampsLima", () => {
  it("usa el formato 'Mar 08/12 06:00' y empieza a las 06:00", () => {
    const labels = timestampsLima(48);
    expect(labels.length).toBe(48);
    expect(labels[0]).toMatch(/^(Dom|Lun|Mar|Mié|Jue|Vie|Sáb) \d{2}\/\d{2} 06:00$/);
    expect(labels[47]).toMatch(/ 05:00$/);
  });
});

describe("mockGrid", () => {
  it("devuelve la grilla 70x35 y la matriz GFS 8x5 con metadatos válidos", () => {
    const grid = mockGrid(0, "temp");
    expect(grid.values.length).toBe(ROWS);
    expect(grid.values[0].length).toBe(COLS);
    expect(grid.unit).toBe("°C");
    expect(grid.min_val).toBeLessThanOrEqual(grid.max_val);
    expect(grid.gfs_coarse_values.length).toBe(8);
    expect(grid.gfs_coarse_values[0].length).toBe(5);
  });

  it("al mediodía la cresta es más cálida que al amanecer", () => {
    // hourIndex 0 = 06:00 local (cerca del mínimo diurno, ~05:00) y
    // hourIndex 8 = 14:00 local (máximo diurno). Con START_HOUR = 6 es el par correcto.
    const dawn = mockGrid(0, "temp").values[35][17];
    const noon = mockGrid(8, "temp").values[35][17];
    expect(noon).toBeGreaterThan(dawn);
  });

  it("a la misma hora la costa es más cálida que la cresta", () => {
    const values = mockGrid(8, "temp").values;
    expect(values[60][2]).toBeGreaterThan(values[30][18]);
  });

  it("es determinista: dos llamadas producen JSON idéntico", () => {
    expect(JSON.stringify(mockGrid(3, "rh"))).toBe(JSON.stringify(mockGrid(3, "rh")));
  });
});

describe("mockPoint", () => {
  const point = mockPoint(35, 17, 8);

  it("devuelve 48 horas con Δ GFS coherente con la hora actual", () => {
    expect(point.hourly.length).toBe(48);
    const current = point.hourly[point.current_hour_index];
    expect(point.delta_vs_gfs_c).toBeCloseTo(current.temp_c - current.gfs_temp_c, 6);
  });

  it("tiene riesgo global válido, alertas completas y elevación positiva", () => {
    const levels = ["low", "moderate", "high", "extreme"];
    expect(levels).toContain(point.overall_risk);
    expect(point.alerts.length).toBeGreaterThanOrEqual(1);
    for (const alert of point.alerts) {
      expect(alert.title.trim().length).toBeGreaterThan(0);
      expect(alert.detail.trim().length).toBeGreaterThan(0);
      expect(alert.action.trim().length).toBeGreaterThan(0);
    }
    expect(point.elevation_m).toBeGreaterThan(0);
  });
});
