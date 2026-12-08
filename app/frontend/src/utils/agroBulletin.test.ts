import { describe, expect, it } from "vitest";
import type { AlertItemDTO, PointForecastDTO } from "../types/api";
import {
  buildSpanishSpokenText,
  buildWhatsAppText,
  translateAlertToQuechua,
} from "./agroBulletin";

const FROST_ALERT: AlertItemDTO = {
  type: "frost",
  level: "high",
  title: "Riesgo de helada",
  detail: "Temperatura bajo 0 °C en la madrugada.",
  action: "Activar riego preventivo o cobertura en cultivos de papa.",
};

const MOCK_POINT: PointForecastDTO = {
  row: 35,
  col: 17,
  lat: -9.53,
  lon: -77.53,
  elevation_m: 3052,
  nearest_landmark: "Huaraz",
  current_hour_index: 0,
  delta_vs_gfs_c: -5.7,
  overall_risk: "high",
  alerts: [FROST_ALERT],
  hourly: [
    {
      hour_index: 0,
      timestamp_lima: "05:00",
      temp_c: -1.2,
      gfs_temp_c: 4.5,
      rh_pct: 78,
      wind_kmh: 6,
      wind_dir_deg: 180,
      feels_like_c: -3.1,
      risk_score: 72,
    },
  ],
};

describe("agroBulletin", () => {
  it("traduce alertas de helada a Quechua Ancashino", () => {
    const qu = translateAlertToQuechua(FROST_ALERT, "Huaraz", -1.2, 6, 78);
    expect(qu.title).toContain("Qasa");
    expect(qu.action).toContain("tsapay");
    expect(qu.spokenText).toContain("Huaraz");
  });

  it("usa negación ancashina (-tsu) en viento fuerte", () => {
    const windAlert: AlertItemDTO = {
      type: "wind",
      level: "high",
      title: "Viento fuerte",
      detail: "Ráfagas en ladera.",
      action: "Evitar fumigación.",
    };
    const qu = translateAlertToQuechua(windAlert, "Caraz", 14, 42, 45);
    expect(qu.action).toContain("chaqchuytsu");
  });

  it("construye texto bilingüe Español + Quechua para WhatsApp", () => {
    const msg = buildWhatsAppText(MOCK_POINT, 0);
    expect(msg).toContain("ApuCast");
    expect(msg).toContain("Huaraz");
    expect(msg).toContain("Español:");
    expect(msg).toContain("Quechua Ancashino:");
    expect(msg).toContain("https://apucast.vercel.app");
  });

  it("construye locución clara en español", () => {
    const spoken = buildSpanishSpokenText(FROST_ALERT, "Huaraz", -1.2, 6, 78);
    expect(spoken).toContain("Boletín ApuCast para Huaraz");
    expect(spoken).toContain("Riesgo de helada");
  });
});
