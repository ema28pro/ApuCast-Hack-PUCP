/**
 * Fallback live weather client using Open-Meteo for locations in Peru
 * outside ApuCast's 3 km Cordillera Blanca coverage domain.
 */

export interface OpenMeteoHourlyItem {
  hour_index: number;
  timestamp_lima: string; // "HH:00"
  full_label: string;     // "Hoy 14:00" / "Mañana 06:00"
  temp_c: number;
  rh_pct: number;
  wind_kmh: number;
  wind_dir_deg: number;
  feels_like_c: number;
}

export interface OpenMeteoPointForecast {
  lat: number;
  lon: number;
  elevation_m: number;
  hourly: OpenMeteoHourlyItem[];
}

/** Bounding box covering Peru territory. */
export function isInsidePeru(lat: number, lon: number): boolean {
  return lat >= -18.5 && lat <= 0.1 && lon >= -81.5 && lon <= -68.5;
}

function calcWindChill(tempC: number, windKmh: number): number {
  if (tempC <= 10 && windKmh > 4.8) {
    const p = Math.pow(windKmh, 0.16);
    const wc = 13.12 + 0.6215 * tempC - 11.37 * p + 0.3965 * tempC * p;
    return Math.round(Math.min(wc, tempC) * 10) / 10;
  }
  return Math.round(tempC * 10) / 10;
}

export async function fetchOpenMeteoPoint(
  lat: number,
  lon: number,
): Promise<OpenMeteoPointForecast> {
  const params = new URLSearchParams({
    latitude: lat.toFixed(4),
    longitude: lon.toFixed(4),
    hourly: "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m",
    wind_speed_unit: "kmh",
    timezone: "America/Lima",
    forecast_days: "2",
  });

  const res = await fetch(`https://api.open-meteo.com/v1/forecast?${params.toString()}`);
  if (!res.ok) {
    throw new Error(`Open-Meteo devolvió HTTP ${res.status}`);
  }
  const data = (await res.json()) as {
    elevation?: number;
    hourly: {
      time: string[];
      temperature_2m: number[];
      relative_humidity_2m: number[];
      wind_speed_10m: number[];
      wind_direction_10m: number[];
    };
  };

  // Start from current Lima hour
  const nowStr = new Date().toLocaleString("sv-SE", { timeZone: "America/Lima" }).slice(0, 13);
  const startIdx = Math.max(
    0,
    data.hourly.time.findIndex((t) => t.replace("T", " ").slice(0, 13) >= nowStr),
  );

  const sliceLen = Math.min(36, data.hourly.time.length - startIdx);
  const hourly: OpenMeteoHourlyItem[] = [];
  for (let i = 0; i < sliceLen; i++) {
    const idx = startIdx + i;
    const rawTime = data.hourly.time[idx] ?? "";
    const hh = rawTime.slice(11, 16) || `${String(i % 24).padStart(2, "0")}:00`;
    const temp = Math.round((data.hourly.temperature_2m[idx] ?? 0) * 10) / 10;
    const rh = Math.round((data.hourly.relative_humidity_2m[idx] ?? 0) * 10) / 10;
    const wind = Math.round((data.hourly.wind_speed_10m[idx] ?? 0) * 10) / 10;
    const dir = Math.round(data.hourly.wind_direction_10m[idx] ?? 0);
    hourly.push({
      hour_index: i,
      timestamp_lima: hh,
      full_label: rawTime.slice(5, 16).replace("T", " "),
      temp_c: temp,
      rh_pct: rh,
      wind_kmh: wind,
      wind_dir_deg: dir,
      feels_like_c: calcWindChill(temp, wind),
    });
  }

  return {
    lat,
    lon,
    elevation_m: Math.round(data.elevation ?? 0),
    hourly,
  };
}
