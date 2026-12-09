import { useEffect, useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  CloudFog,
  Compass,
  Droplets,
  Loader2,
  MapPin,
  MessageCircle,
  Minus,
  Moon,
  ShieldCheck,
  Snowflake,
  Sun,
  Thermometer,
  Volume2,
  VolumeX,
  Wind,
} from "lucide-react";
import type { OpenMeteoPointForecast } from "../services/openMeteoClient";
import type { AlertItemDTO, PointForecastDTO, RiskLevel } from "../types/api";
import type { MapLayerOption } from "./TopBar";
import {
  buildSpanishSpokenText,
  shareBulletinToWhatsApp,
  speakBulletin,
  stopSpeaking,
  translateAlertToQuechua,
  type BulletinLang,
} from "../utils/agroBulletin";
import { LAYER_SCALES, legendGradient } from "../utils/colorScales";

export interface WeatherSheetProps {
  /** Pronóstico 3 km de ApuCast (cuando el punto está en la Cordillera Blanca). */
  point: PointForecastDTO | null;
  /** Pronóstico general Open-Meteo (cuando el punto está en Perú, fuera de la Cordillera Blanca). */
  outsideForecast: OpenMeteoPointForecast | null;
  outsideLoading: boolean;
  pointLoading: boolean;
  hourIndex: number;
  onHourChange: (hour: number) => void;
  mapLayer: MapLayerOption;
  tempMin: number;
  tempMax: number;
  onGoToCordillera: () => void;
  minimized: boolean;
  onToggleMinimize: () => void;
}

function compassLabel(deg: number): string {
  const dirs = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"];
  return dirs[Math.round((((deg % 360) + 360) % 360) / 45) % 8];
}

function hourIcon(tempC: number, windKmh: number, rhPct: number, timeLabel: string) {
  if (tempC <= 2) return <Snowflake className="h-4 w-4 text-sky-300" aria-hidden="true" />;
  if (windKmh >= 29) return <Wind className="h-4 w-4 text-indigo-300" aria-hidden="true" />;
  if (rhPct >= 90) return <CloudFog className="h-4 w-4 text-slate-300" aria-hidden="true" />;
  const hh = parseInt(timeLabel.slice(0, 2), 10);
  const isNight = Number.isFinite(hh) && (hh < 6 || hh >= 18);
  return isNight ? (
    <Moon className="h-4 w-4 text-indigo-200" aria-hidden="true" />
  ) : (
    <Sun className="h-4 w-4 text-amber-300" aria-hidden="true" />
  );
}

function alertBannerStyle(level: RiskLevel): string {
  if (level === "extreme") return "border-rose-500/45 bg-rose-500/15 text-rose-100";
  if (level === "high") return "border-orange-500/45 bg-orange-500/15 text-orange-100";
  if (level === "moderate") return "border-amber-500/40 bg-amber-500/15 text-amber-100";
  return "border-emerald-500/35 bg-emerald-500/15 text-emerald-100";
}

function alertIcon(alert: AlertItemDTO) {
  if (alert.type === "frost") return <Snowflake className="h-4 w-4 shrink-0" aria-hidden="true" />;
  if (alert.type === "wind") return <Wind className="h-4 w-4 shrink-0" aria-hidden="true" />;
  if (alert.type === "fog") return <CloudFog className="h-4 w-4 shrink-0" aria-hidden="true" />;
  if (alert.type === "safe") return <ShieldCheck className="h-4 w-4 shrink-0" aria-hidden="true" />;
  return <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />;
}

export default function WeatherSheet({
  point,
  outsideForecast,
  outsideLoading,
  pointLoading,
  hourIndex,
  onHourChange,
  mapLayer,
  tempMin,
  tempMax,
  onGoToCordillera,
  minimized,
  onToggleMinimize,
}: WeatherSheetProps) {
  const [expanded, setExpanded] = useState(false);
  const [bulletinLang, setBulletinLang] = useState<BulletinLang>("es");
  const [speaking, setSpeaking] = useState(false);
  const [sharing, setSharing] = useState(false);

  useEffect(() => {
    stopSpeaking();
    setSpeaking(false);
    return () => stopSpeaking();
  }, [point?.nearest_landmark, hourIndex]);

  const isOutside = !point && (outsideForecast !== null || outsideLoading);
  const activeHourly3km = point?.hourly[hourIndex] ?? point?.hourly[0] ?? null;
  const activeOutside =
    outsideForecast?.hourly[Math.min(hourIndex, Math.max(0, (outsideForecast?.hourly.length ?? 1) - 1))] ??
    null;

  const mainAlert = point?.alerts[0] ?? null;
  const legendScaleKey = mapLayer === "temp_wind" ? "temp" : mapLayer;
  const legendScale = LAYER_SCALES[legendScaleKey];
  const gradientCss = legendGradient(legendScale, [tempMin, tempMax]);
  const legendTitle =
    mapLayer === "temp_wind"
      ? "Temp. + Viento"
      : mapLayer === "risk"
        ? "Riesgo agrícola"
        : legendScale.label;
  const legendUnitSuffix =
    mapLayer === "temp_wind" || mapLayer === "temp"
      ? "°"
      : mapLayer === "rh"
        ? "%"
        : mapLayer === "wind"
          ? " km/h"
          : "";

  if (minimized) {
    const miniTitle = isOutside
      ? "Tu ubicación"
      : (point?.nearest_landmark ?? "Pronóstico");
    const miniTemp = isOutside
      ? (activeOutside ? `${Math.round(activeOutside.temp_c)}°` : "—")
      : (activeHourly3km ? `${Math.round(activeHourly3km.temp_c)}°` : "—");

    return (
      <section
        aria-label="Pronóstico minimizado"
        className="pointer-events-none fixed inset-x-2 bottom-2 z-20 flex justify-end md:inset-x-auto md:right-3 md:bottom-3"
      >
        <button
          type="button"
          onClick={onToggleMinimize}
          aria-label="Abrir pronóstico del clima"
          className="pointer-events-auto flex items-center gap-2.5 rounded-full border border-slate-700/80 bg-slate-950/90 px-3.5 py-2 text-xs text-white shadow-2xl backdrop-blur-xl transition hover:border-cyan-400/60 hover:bg-slate-900"
        >
          {activeHourly3km ? (
            hourIcon(
              activeHourly3km.temp_c,
              activeHourly3km.wind_kmh,
              activeHourly3km.rh_pct,
              activeHourly3km.timestamp_lima,
            )
          ) : (
            <MapPin className="h-4 w-4 text-cyan-300" aria-hidden="true" />
          )}
          <span className="max-w-[140px] truncate font-semibold">{miniTitle}</span>
          <span className="font-bold tabular-nums text-cyan-200">{miniTemp}</span>
          <ChevronUp className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
        </button>
      </section>
    );
  }

  return (
    <section
      aria-label="Pronóstico del clima"
      className="pointer-events-none fixed inset-x-2 bottom-2 z-20 flex justify-center md:inset-x-auto md:right-3 md:bottom-3 md:justify-end"
    >
      <div className="pointer-events-auto w-full max-w-md overflow-hidden rounded-2xl border border-slate-700/80 bg-slate-950/90 shadow-2xl backdrop-blur-xl md:w-[340px] md:rounded-3xl">
        {/* Mini barra superior explicando qué muestran los colores del mapa + minimizar */}
        <div className="flex items-center justify-between gap-2 border-b border-slate-800/80 bg-slate-900/70 px-3 py-1 text-[10px] text-slate-300 md:px-3.5 md:py-1.5">
          <span className="font-medium text-slate-200">{legendTitle}</span>
          <div className="flex items-center gap-2">
            <div className="flex items-center gap-1.5">
              <span className="tabular-nums text-sky-300">
                {Math.round(tempMin)}
                {legendUnitSuffix === "°" || legendUnitSuffix === "%" ? legendUnitSuffix : ""}
              </span>
              <span
                className="h-1.5 w-14 rounded-full md:w-16"
                style={{ background: gradientCss }}
                aria-hidden="true"
              />
              <span className="tabular-nums text-amber-300">
                {Math.round(tempMax)}
                {legendUnitSuffix}
              </span>
            </div>
            <button
              type="button"
              onClick={onToggleMinimize}
              aria-label="Minimizar panel"
              title="Minimizar"
              className="rounded-md p-0.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
            >
              <Minus className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>

        <div className="p-2 md:p-3">
          {isOutside && (
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1.5 rounded-xl border border-amber-500/40 bg-amber-500/12 px-2.5 py-1.5 text-[11px] text-amber-100 md:mb-2.5 md:rounded-2xl md:px-3 md:py-2 md:text-xs">
              <span>Aún no tenemos cobertura de alta precisión aquí.</span>
              <button
                type="button"
                onClick={onGoToCordillera}
                className="rounded-lg bg-cyan-500/25 px-2 py-0.5 text-[10px] font-semibold text-cyan-100 hover:bg-cyan-500/35 md:rounded-xl md:px-2.5 md:py-1 md:text-[11px]"
              >
                Ver Cordillera Blanca
              </button>
            </div>
          )}

          {/* Estado cargando */}
          {(pointLoading && !point) || (outsideLoading && !outsideForecast) ? (
            <div className="flex items-center justify-center gap-2 py-4 text-xs text-slate-300 md:py-6">
              <Loader2 className="h-4 w-4 animate-spin text-cyan-400" aria-hidden="true" />
              Cargando pronóstico de esta zona…
            </div>
          ) : isOutside && outsideForecast && activeOutside ? (
            /* MODO FUERA DE COBERTURA 3 KM (PERÚ GENERAL · OPEN-METEO) */
            <>
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <MapPin className="h-3.5 w-3.5 shrink-0 text-amber-300" aria-hidden="true" />
                    <h2 className="truncate text-sm font-bold text-white md:text-base">
                      Tu ubicación
                    </h2>
                    <span className="shrink-0 rounded-full bg-amber-500/20 px-1.5 py-0.5 text-[9px] font-semibold text-amber-200 md:text-[10px]">
                      Open-Meteo
                    </span>
                  </div>
                  <p className="mt-0.5 hidden text-[11px] text-slate-400 md:block">
                    Sens. {Math.round(activeOutside.feels_like_c)}°C · Viento {Math.round(activeOutside.wind_kmh)} km/h · Hum. {Math.round(activeOutside.rh_pct)}%
                  </p>
                </div>
                <div className="text-right leading-none">
                  <span className="text-2xl font-bold tabular-nums text-white md:text-3xl">
                    {Math.round(activeOutside.temp_c)}°
                  </span>
                </div>
              </div>

              {/* Tira horaria estilo app de clima (4 visibles + scroll horizontal estilizado) */}
              <div className="apu-scroll mt-1.5 flex snap-x snap-mandatory gap-1.5 overflow-x-auto pb-1.5 md:mt-3 md:gap-2 md:pb-2">
                {outsideForecast.hourly.slice(0, 24).map((h) => {
                  const active = h.hour_index === Math.min(hourIndex, outsideForecast.hourly.length - 1);
                  return (
                    <button
                      key={h.hour_index}
                      type="button"
                      onClick={() => onHourChange(h.hour_index)}
                      className={`flex w-[calc(25%-5px)] shrink-0 snap-start flex-col items-center rounded-xl border px-1.5 py-1.5 text-center transition md:w-[calc(25%-6px)] md:rounded-2xl md:px-2 md:py-2.5 ${
                        active
                          ? "border-amber-400/70 bg-amber-500/20 text-white"
                          : "border-slate-800 bg-slate-900/70 text-slate-300 hover:border-slate-700"
                      }`}
                    >
                      <span className="text-[10px] font-medium md:text-[11px]">
                        {h.hour_index === 0 ? "Ahora" : h.timestamp_lima}
                      </span>
                      <span className="my-0.5 md:my-1">{hourIcon(h.temp_c, h.wind_kmh, h.rh_pct, h.timestamp_lima)}</span>
                      <span className="text-sm font-bold tabular-nums md:text-base">{Math.round(h.temp_c)}°</span>
                      <span className="text-[9px] text-slate-400 tabular-nums md:text-[10px]">{Math.round(h.wind_kmh)} km/h</span>
                    </button>
                  );
                })}
              </div>
            </>
          ) : point && activeHourly3km ? (
            /* MODO PRINCIPAL: CORDILLERA BLANCA ALTA PRECISIÓN 3 KM */
            <>
              {/* Fila principal: Lugar + Temperatura grande + flecha de detalles */}
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <h2 className="truncate text-sm font-bold text-white md:text-base">
                    {point.nearest_landmark}
                  </h2>
                  <p className="mt-0.5 hidden text-[11px] text-slate-300 md:block">
                    Sens. <strong className="text-white">{Math.round(activeHourly3km.feels_like_c)}°</strong>
                    {" · "}Viento <strong className="text-white">{Math.round(activeHourly3km.wind_kmh)} km/h</strong>
                    {" · "}Hum. <strong className="text-white">{Math.round(activeHourly3km.rh_pct)}%</strong>
                  </p>
                </div>

                <div className="flex items-center gap-2">
                  <div className="text-right leading-none">
                    <p className="text-2xl font-bold tabular-nums text-white md:text-3xl">
                      {Math.round(activeHourly3km.temp_c)}°
                    </p>
                    <p className="mt-0.5 text-[9px] text-slate-400 md:text-[10px]">
                      {hourIndex === 0 ? "Ahora" : activeHourly3km.timestamp_lima}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setExpanded((v) => !v)}
                    aria-label={expanded ? "Ocultar detalles" : "Ver más detalles"}
                    className="inline-flex items-center rounded-xl border border-slate-700 bg-slate-900 p-1.5 text-slate-200 hover:bg-slate-800"
                  >
                    {expanded ? (
                      <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                    ) : (
                      <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                  </button>
                </div>
              </div>

              {/* Info extra desplegable ARRIBA en 3 píldoras horizontales (sin scrollbar) */}
              {expanded && (
                <div className="mt-2 space-y-1.5 md:mt-2.5 md:space-y-2">
                  <div className="grid grid-cols-3 gap-1.5">
                    <div className="flex flex-col items-center rounded-xl border border-slate-800 bg-slate-900/80 px-1.5 py-1.5 text-center md:rounded-2xl md:px-2 md:py-2">
                      <span className="flex items-center gap-1 text-[10px] text-slate-400">
                        <Thermometer className="h-3 w-3 text-cyan-300" aria-hidden="true" />
                        Sensación
                      </span>
                      <span className="mt-0.5 text-xs font-bold tabular-nums text-white">
                        {activeHourly3km.feels_like_c.toFixed(1)}°C
                      </span>
                    </div>
                    <div className="flex flex-col items-center rounded-xl border border-slate-800 bg-slate-900/80 px-1.5 py-1.5 text-center md:rounded-2xl md:px-2 md:py-2">
                      <span className="flex items-center gap-1 text-[10px] text-slate-400">
                        <Droplets className="h-3 w-3 text-sky-300" aria-hidden="true" />
                        Humedad
                      </span>
                      <span className="mt-0.5 text-xs font-bold tabular-nums text-white">
                        {Math.round(activeHourly3km.rh_pct)}%
                      </span>
                    </div>
                    <div className="flex flex-col items-center rounded-xl border border-slate-800 bg-slate-900/80 px-1.5 py-1.5 text-center md:rounded-2xl md:px-2 md:py-2">
                      <span className="flex items-center gap-1 text-[10px] text-slate-400">
                        <Compass className="h-3 w-3 text-indigo-300" aria-hidden="true" />
                        Viento {compassLabel(activeHourly3km.wind_dir_deg)}
                      </span>
                      <span className="mt-0.5 text-xs font-bold tabular-nums text-white">
                        {activeHourly3km.wind_kmh.toFixed(0)} km/h
                      </span>
                    </div>
                  </div>

                  {point.alerts.length > 1 && (
                    <div className="space-y-1.5">
                      {point.alerts.slice(1).map((a, idx) => (
                        <div
                          key={idx}
                          className={`flex items-start gap-2 rounded-xl border px-2.5 py-1.5 text-[11px] ${alertBannerStyle(
                            a.level,
                          )}`}
                        >
                          <span className="mt-0.5">{alertIcon(a)}</span>
                          <div>
                            <p className="font-semibold">{a.title}</p>
                            <p className="opacity-85">{a.detail}</p>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* Alerta principal en lenguaje claro + ES/QU + Audio + WhatsApp (imagen + texto) */}
              {mainAlert && (() => {
                const qu = translateAlertToQuechua(
                  mainAlert,
                  point.nearest_landmark,
                  activeHourly3km.temp_c,
                  activeHourly3km.wind_kmh,
                  activeHourly3km.rh_pct,
                );
                const displayTitle = bulletinLang === "qu" ? qu.title : mainAlert.title;
                const displayAction = bulletinLang === "qu" ? qu.action : mainAlert.action;

                const handleSpeak = () => {
                  if (speaking) {
                    stopSpeaking();
                    setSpeaking(false);
                    return;
                  }
                  const spoken =
                    bulletinLang === "qu"
                      ? qu.spokenText
                      : buildSpanishSpokenText(
                          mainAlert,
                          point.nearest_landmark,
                          activeHourly3km.temp_c,
                          activeHourly3km.wind_kmh,
                          activeHourly3km.rh_pct,
                        );
                  speakBulletin(spoken, bulletinLang, setSpeaking);
                };

                const handleShareWhatsApp = async () => {
                  if (sharing) return;
                  setSharing(true);
                  try {
                    await shareBulletinToWhatsApp(point, hourIndex);
                  } finally {
                    setSharing(false);
                  }
                };

                return (
                  <div
                    className={`mt-1.5 rounded-xl border px-2.5 py-1.5 text-[11px] md:mt-2.5 md:rounded-2xl md:px-2.5 md:py-2 md:text-[12.5px] ${alertBannerStyle(
                      mainAlert.level,
                    )}`}
                  >
                    <div className="flex items-start justify-between gap-2 md:items-center">
                      <div className="flex min-w-0 items-start gap-1.5 md:gap-2">
                        <span className="mt-0.5">{alertIcon(mainAlert)}</span>
                        <div className={`min-w-0 leading-snug md:leading-[1.35] ${expanded ? "" : "line-clamp-1 md:line-clamp-none"}`}>
                          <span className="font-semibold">{displayTitle}: </span>
                          <span className="opacity-90">{displayAction}</span>
                        </div>
                      </div>

                      {/* Controles discretos: horizontal en móvil, columna compacta en el borde derecho en PC */}
                      <div className="flex shrink-0 items-center gap-1 md:flex-col md:items-center md:gap-[3px]">
                        <div
                          role="group"
                          aria-label="Idioma de la alerta"
                          className="flex overflow-hidden rounded-md border border-white/15 bg-slate-950/50 text-[9px] font-semibold md:w-6 md:flex-col md:text-[8px] md:leading-none"
                        >
                          <button
                            type="button"
                            onClick={() => setBulletinLang("es")}
                            className={`px-1.5 py-0.5 text-center transition md:px-0 md:py-[3px] ${
                              bulletinLang === "es"
                                ? "bg-white/20 text-white"
                                : "text-slate-300/75 hover:text-white"
                            }`}
                          >
                            ES
                          </button>
                          <button
                            type="button"
                            onClick={() => setBulletinLang("qu")}
                            className={`px-1.5 py-0.5 text-center transition md:px-0 md:py-[3px] ${
                              bulletinLang === "qu"
                                ? "bg-cyan-400/30 text-cyan-100"
                                : "text-slate-300/75 hover:text-white"
                            }`}
                          >
                            QU
                          </button>
                        </div>

                        <button
                          type="button"
                          onClick={handleSpeak}
                          aria-label={speaking ? "Detener audio" : "Escuchar alerta"}
                          title={speaking ? "Detener audio" : `Escuchar en ${bulletinLang === "qu" ? "Quechua" : "Español"}`}
                          className={`flex h-6 w-6 items-center justify-center rounded-md border transition md:h-5 md:w-6 ${
                            speaking
                              ? "border-cyan-400/60 bg-cyan-500/25 text-cyan-100"
                              : "border-white/15 bg-slate-950/50 text-slate-200 hover:bg-slate-950/80"
                          }`}
                        >
                          {speaking ? (
                            <VolumeX className="h-3 w-3" aria-hidden="true" />
                          ) : (
                            <Volume2 className="h-3 w-3" aria-hidden="true" />
                          )}
                        </button>

                        <button
                          type="button"
                          onClick={() => void handleShareWhatsApp()}
                          disabled={sharing}
                          aria-label="Compartir boletín por WhatsApp"
                          title="Compartir boletín (imagen + texto ES/QU) por WhatsApp"
                          className="flex h-6 w-6 items-center justify-center rounded-md border border-emerald-400/35 bg-emerald-500/20 text-emerald-200 transition hover:bg-emerald-500/35 disabled:opacity-60 md:h-5 md:w-6"
                        >
                          {sharing ? (
                            <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                          ) : (
                            <MessageCircle className="h-3 w-3" aria-hidden="true" />
                          )}
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })()}

              {/* Tira horizontal de próximas horas (4 visibles + scroll horizontal estilizado) */}
              <div className="mt-1.5 md:mt-3">
                <p className="mb-1.5 hidden text-[11px] font-medium text-slate-400 md:block">
                  Próximas horas (desliza para ver más):
                </p>
                <div className="apu-scroll flex snap-x snap-mandatory gap-1.5 overflow-x-auto pb-1.5 md:gap-2 md:pb-2">
                  {point.hourly.slice(0, 24).map((h) => {
                    const active = h.hour_index === hourIndex;
                    return (
                      <button
                        key={h.hour_index}
                        type="button"
                        onClick={() => onHourChange(h.hour_index)}
                        className={`flex w-[calc(25%-5px)] shrink-0 snap-start flex-col items-center rounded-xl border px-1.5 py-1.5 text-center transition md:w-[calc(25%-6px)] md:rounded-2xl md:px-2 md:py-2.5 ${
                          active
                            ? "border-cyan-400 bg-cyan-500/20 text-white shadow-md"
                            : "border-slate-800 bg-slate-900/75 text-slate-300 hover:border-slate-700"
                        }`}
                      >
                        <span className="text-[10px] font-medium md:text-[11px]">
                          {h.hour_index === 0 ? "Ahora" : h.timestamp_lima}
                        </span>
                        <span className="my-0.5 md:my-1">
                          {hourIcon(h.temp_c, h.wind_kmh, h.rh_pct, h.timestamp_lima)}
                        </span>
                        <span className="text-sm font-bold tabular-nums md:text-base">
                          {Math.round(h.temp_c)}°
                        </span>
                        <span className="text-[9px] text-slate-400 tabular-nums md:text-[10px]">
                          {Math.round(h.wind_kmh)} km/h
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </>
          ) : (
            <p className="py-3 text-center text-xs text-slate-400">
              Toca cualquier punto del mapa o presiona <strong>Mi ubicación</strong> para ver el pronóstico.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}
