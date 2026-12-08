import type { ReactNode } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  CloudFog,
  Droplets,
  Gauge,
  Lightbulb,
  MapPin,
  Navigation,
  Scale,
  Snowflake,
  Sun,
  Thermometer,
  Wind,
} from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  AlertItemDTO,
  HourlyPointStatDTO,
  PointForecastDTO,
  RiskLevel,
} from "../types/api";

export interface SidePanelProps {
  point: PointForecastDTO | null;
  hourIndex: number;
  loading: boolean;
  open: boolean;
  onToggle: () => void;
  /** timestamps_lima completos (ej. "Mar 08/12 06:00") para etiquetas del gráfico */
  timestamps: string[];
}

const RISK_LABEL: Record<RiskLevel, string> = {
  low: "Bajo",
  moderate: "Moderado",
  high: "Alto",
  extreme: "Extremo",
};

const RISK_CHIP: Record<RiskLevel, string> = {
  low: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
  moderate: "border-amber-500/40 bg-amber-500/15 text-amber-300",
  high: "border-orange-500/40 bg-orange-500/15 text-orange-300",
  extreme: "border-red-500/40 bg-red-500/15 text-red-300",
};

const ALERT_TONE: Record<RiskLevel, { card: string; icon: string }> = {
  low: {
    card: "border-emerald-500/30 bg-emerald-500/10",
    icon: "text-emerald-300",
  },
  moderate: {
    card: "border-amber-500/30 bg-amber-500/10",
    icon: "text-amber-300",
  },
  high: { card: "border-orange-500/30 bg-orange-500/10", icon: "text-orange-300" },
  extreme: { card: "border-red-500/30 bg-red-500/10", icon: "text-red-300" },
};

function alertIcon(type: AlertItemDTO["type"]) {
  switch (type) {
    case "frost":
      return Snowflake;
    case "wind":
      return Wind;
    case "fog":
      return CloudFog;
    case "heat":
      return Sun;
    case "safe":
      return CheckCircle2;
    default:
      return AlertTriangle;
  }
}

function fmtHour(timestamps: string[], index: number): string {
  const full = timestamps[index];
  if (!full) return "";
  const parts = full.split(" ");
  return parts.length > 1 ? parts[parts.length - 1] : full;
}

interface ChartRow extends HourlyPointStatDTO {
  label: string;
}

export default function SidePanel({
  point,
  hourIndex,
  loading,
  open,
  onToggle,
  timestamps,
}: SidePanelProps) {
  const hourly = point?.hourly ?? [];
  const idx = Math.min(Math.max(hourIndex, 0), Math.max(hourly.length - 1, 0));
  const h: HourlyPointStatDTO | null = hourly.length > 0 ? hourly[idx] : null;

  const delta = h ? h.temp_c - h.gfs_temp_c : 0;
  const deltaNegative = delta < 0;
  const deltaText = `${delta >= 0 ? "+" : ""}${delta.toFixed(1)}`;

  const data: ChartRow[] = hourly.map((row) => ({
    ...row,
    label: fmtHour(timestamps, row.hour_index),
  }));

  return (
    <>
      {/* Botón para reabrir cuando el panel está colapsado */}
      {!open && (
        <button
          type="button"
          onClick={onToggle}
          title="Mostrar panel de detalle"
          aria-label="Mostrar panel de detalle"
          className="panel absolute side-anchor z-30 grid h-10 w-10 place-items-center rounded-xl text-slate-300 transition-colors hover:text-cyan-300"
        >
          <ChevronLeft className="h-5 w-5" aria-hidden="true" />
        </button>
      )}

      <aside
        aria-label="Detalle del punto seleccionado"
        className={[
          "absolute sidepanel-anchor z-20",
          "flex w-[min(360px,calc(100vw-1.5rem))] flex-col overflow-hidden rounded-2xl",
          "transition-all duration-300 ease-out",
          open
            ? "pointer-events-auto opacity-100"
            : "pointer-events-none translate-x-[120%] opacity-0",
        ].join(" ")}
      >
        <div className="panel flex h-full flex-col">
          <div className="flex items-start justify-between gap-2 border-b border-slate-800 px-4 py-3">
            <div className="min-w-0">
              <p className="text-[10px] uppercase tracking-widest text-slate-500">
                Celda seleccionada
              </p>
              <h2 className="truncate text-base font-semibold text-slate-100">
                {point?.nearest_landmark ?? "—"}
              </h2>
              {point && (
                <p className="mt-0.5 flex items-center gap-2 text-[11px] text-slate-400 tabular-nums">
                  <MapPin className="h-3 w-3 shrink-0 text-cyan-400" aria-hidden="true" />
                  {point.lat.toFixed(3)}, {point.lon.toFixed(3)}
                  <span className="text-slate-600">·</span>
                  {Math.round(point.elevation_m)} msnm
                </p>
              )}
            </div>
            <div className="flex shrink-0 items-center gap-1.5">
              {point && (
                <span
                  className={`chip ${RISK_CHIP[point.overall_risk]}`}
                  title="Riesgo compuesto en las próximas 48 h"
                >
                  {RISK_LABEL[point.overall_risk]}
                </span>
              )}
              <button
                type="button"
                onClick={onToggle}
                title="Ocultar panel"
                aria-label="Ocultar panel"
                className="grid h-7 w-7 place-items-center rounded-lg border border-slate-800 text-slate-400 transition-colors hover:text-slate-200"
              >
                <ChevronRight className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          </div>

          <div className="scrollbar-slim flex-1 space-y-3 overflow-y-auto px-4 py-3">
            {loading && !point && (
              <div className="space-y-3">
                <div className="h-24 animate-pulse rounded-xl bg-slate-800/70" />
                <div className="h-20 animate-pulse rounded-xl bg-slate-800/70" />
                <div className="h-44 animate-pulse rounded-xl bg-slate-800/70" />
              </div>
            )}

            {!point && !loading && (
              <div className="mt-8 text-center">
                <Gauge className="mx-auto h-8 w-8 text-slate-600" aria-hidden="true" />
                <p className="mt-3 text-sm text-slate-300">
                  Selecciona una celda en el mapa
                </p>
                <p className="mt-1 text-xs leading-relaxed text-slate-500">
                  Haz clic en cualquier punto de la Cordillera Blanca o usa las
                  ubicaciones rápidas para ver el detalle 48 h.
                </p>
              </div>
            )}

            {point && h && (
              <>
                {/* Comparación GFS 27 km vs ApuCast 3 km */}
                <section className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                  <div className="flex items-center justify-between">
                    <p className="text-[10px] uppercase tracking-widest text-slate-500">
                      GFS 27 km vs ApuCast 3 km
                    </p>
                    <Scale className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
                  </div>
                  <div className="mt-2 grid grid-cols-3 items-center gap-1 text-center">
                    <div>
                      <p className="text-[10px] text-slate-500">GFS 27 km</p>
                      <p className="text-xl font-semibold text-slate-300 tabular-nums">
                        {h.gfs_temp_c.toFixed(1)}°
                      </p>
                    </div>
                    <div className="border-x border-slate-800">
                      <p className="text-[10px] text-slate-500">ApuCast 3 km</p>
                      <p className="text-xl font-semibold text-cyan-300 tabular-nums">
                        {h.temp_c.toFixed(1)}°
                      </p>
                    </div>
                    <div>
                      <p className="text-[10px] text-slate-500">Δ relieve</p>
                      <p
                        className={`text-xl font-semibold tabular-nums ${
                          deltaNegative ? "text-amber-300" : "text-violet-300"
                        }`}
                      >
                        {deltaText}°
                      </p>
                    </div>
                  </div>
                  <p className="mt-2 text-[11px] leading-snug text-slate-400">
                    {deltaNegative
                      ? `Δ ${deltaText} °C detectados gracias al relieve 3 km (el modelo global no ve el valle).`
                      : `Δ +${Math.abs(delta).toFixed(1)} °C: el aire en el valle 3 km es más cálido que la malla gruesa.`}
                  </p>
                </section>

                {/* KPIs de la hora activa */}
                <section className="grid grid-cols-2 gap-2">
                  <KpiCard
                    icon={Thermometer}
                    tone="text-rose-300"
                    label="Temperatura"
                    value={`${h.temp_c.toFixed(1)} °C`}
                  />
                  <KpiCard
                    icon={Gauge}
                    tone="text-amber-300"
                    label="Sensación térmica"
                    value={`${h.feels_like_c.toFixed(1)} °C`}
                  />
                  <KpiCard
                    icon={Droplets}
                    tone="text-sky-300"
                    label="Humedad"
                    value={`${Math.round(h.rh_pct)} %`}
                  />
                  <KpiCard
                    icon={Navigation}
                    tone="text-violet-300"
                    label="Viento"
                    value={`${Math.round(h.wind_kmh)} km/h`}
                    extra={
                      <span
                        className="inline-block text-violet-300"
                        style={{ transform: `rotate(${(h.wind_dir_deg + 180) % 360}deg)` }}
                        title={`${Math.round(h.wind_dir_deg)}°`}
                      >
                        <Navigation className="h-4 w-4" aria-hidden="true" />
                      </span>
                    }
                  />
                </section>

                {/* Alertas */}
                <section>
                  <p className="mb-2 text-[10px] uppercase tracking-widest text-slate-500">
                    Alertas y acciones recomendadas
                  </p>
                  <div className="space-y-2">
                    {point.alerts.length === 0 && (
                      <p className="rounded-lg border border-slate-800 bg-slate-950/50 px-3 py-2 text-[11px] text-slate-400">
                        Sin alertas activas para esta celda.
                      </p>
                    )}
                    {point.alerts.map((a, i) => {
                      const Icon = alertIcon(a.type);
                      const tone = ALERT_TONE[a.level];
                      return (
                        <article
                          key={`${a.type}-${i}`}
                          className={`rounded-xl border p-3 ${tone.card}`}
                        >
                          <div className="flex items-start gap-2">
                            <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${tone.icon}`} aria-hidden="true" />
                            <div className="min-w-0">
                              <p className="text-[13px] font-medium leading-snug text-slate-100">
                                {a.title}
                              </p>
                              <p className="mt-1 text-[11px] leading-relaxed text-slate-300">
                                {a.detail}
                              </p>
                              <p className="mt-1.5 flex items-start gap-1.5 text-[11px] leading-relaxed text-slate-200">
                                <Lightbulb className="mt-0.5 h-3 w-3 shrink-0 text-amber-300" aria-hidden="true" />
                                <span>{a.action}</span>
                              </p>
                            </div>
                          </div>
                        </article>
                      );
                    })}
                  </div>
                </section>

                {/* Gráfico 48 h */}
                <section className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                  <div className="flex items-center justify-between">
                    <p className="text-[10px] uppercase tracking-widest text-slate-500">
                      Temperatura 48 h
                    </p>
                    <div className="flex items-center gap-3 text-[10px] text-slate-400">
                      <span className="flex items-center gap-1">
                        <span className="h-0.5 w-4 rounded bg-cyan-400" />
                        ApuCast 3 km
                      </span>
                      <span className="flex items-center gap-1">
                        <span className="h-0.5 w-4 rounded border-t-2 border-dashed border-slate-400" />
                        GFS 27 km
                      </span>
                    </div>
                  </div>
                  <div className="mt-2 h-44 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={data} margin={{ top: 6, right: 8, left: -18, bottom: 0 }}>
                        <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
                        <XAxis
                          dataKey="hour_index"
                          type="number"
                          domain={[0, 47]}
                          ticks={[0, 6, 12, 18, 24, 30, 36, 42, 47]}
                          tick={{ fill: "#64748b", fontSize: 10 }}
                          tickLine={false}
                          axisLine={{ stroke: "#1e293b" }}
                          tickFormatter={(v: number) => fmtHour(timestamps, v) || String(v)}
                        />
                        <YAxis
                          width={40}
                          tick={{ fill: "#64748b", fontSize: 10 }}
                          tickLine={false}
                          axisLine={false}
                          domain={["auto", "auto"]}
                        />
                        <Tooltip
                          contentStyle={{
                            background: "#0f172a",
                            border: "1px solid #1e293b",
                            borderRadius: 10,
                            fontSize: 11,
                          }}
                          labelStyle={{ color: "#94a3b8" }}
                          labelFormatter={(v: number) => timestamps[v] ?? `Hora ${v}`}
                          formatter={(value: number | string, name: string) => [
                            `${Number(value).toFixed(1)} °C`,
                            name,
                          ]}
                        />
                        <ReferenceLine
                          x={idx}
                          stroke="#22d3ee"
                          strokeDasharray="4 3"
                          strokeWidth={1}
                        />
                        <Line
                          type="monotone"
                          dataKey="temp_c"
                          name="ApuCast 3 km"
                          stroke="#22d3ee"
                          strokeWidth={2}
                          dot={false}
                          activeDot={{ r: 3 }}
                          isAnimationActive={false}
                        />
                        <Line
                          type="monotone"
                          dataKey="gfs_temp_c"
                          name="GFS 27 km"
                          stroke="#94a3b8"
                          strokeWidth={1.5}
                          strokeDasharray="6 4"
                          dot={false}
                          activeDot={{ r: 3 }}
                          isAnimationActive={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                  <p className="mt-1 text-[10px] text-slate-500">
                    Hora activa: {fmtHour(timestamps, idx) || "—"} · riesgo{" "}
                    {Math.round(h.risk_score)}/100
                  </p>
                </section>

              </>
            )}
          </div>
        </div>
      </aside>
    </>
  );
}

interface KpiCardProps {
  icon: typeof Thermometer;
  tone: string;
  label: string;
  value: string;
  extra?: ReactNode;
}

function KpiCard({ icon: Icon, tone, label, value, extra }: KpiCardProps) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/60 px-3 py-2.5">
      <div className="flex items-center justify-between">
        <p className="text-[10px] text-slate-500">{label}</p>
        <Icon className={`h-3.5 w-3.5 ${tone}`} aria-hidden="true" />
      </div>
      <p className="mt-1 flex items-center gap-1.5 text-lg font-semibold text-slate-100 tabular-nums">
        {value}
        {extra}
      </p>
    </div>
  );
}
