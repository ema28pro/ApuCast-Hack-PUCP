import {
  Box,
  Droplets,
  Grid3x3,
  Map as MapIcon,
  Mountain,
  Scale,
  ShieldAlert,
  Thermometer,
  Wind,
  type LucideIcon,
} from "lucide-react";
import type { HealthResponseDTO, LayerKey } from "../types/api";

export interface TopBarProps {
  layer: LayerKey;
  onLayerChange: (layer: LayerKey) => void;
  viewMode: "2d" | "3d";
  onViewModeChange: (mode: "2d" | "3d") => void;
  showGrid3km: boolean;
  onToggleGrid3km: () => void;
  compareGfs: boolean;
  onToggleCompareGfs: () => void;
  health: HealthResponseDTO | null;
  selectedLabel: string;
}

const LAYER_OPTIONS: { key: LayerKey; label: string; icon: LucideIcon }[] = [
  { key: "risk", label: "Riesgo compuesto", icon: ShieldAlert },
  { key: "temp", label: "Temperatura", icon: Thermometer },
  { key: "wind", label: "Viento", icon: Wind },
  { key: "rh", label: "Humedad", icon: Droplets },
];

const VIEW_OPTIONS: { key: "2d" | "3d"; label: string; icon: LucideIcon }[] = [
  { key: "2d", label: "2D", icon: MapIcon },
  { key: "3d", label: "3D", icon: Box },
];

const SEGMENT_BASE =
  "flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium border transition-colors";
const SEGMENT_ACTIVE = "bg-cyan-500/15 text-cyan-300 border-cyan-500/40";
const SEGMENT_INACTIVE = "text-slate-400 hover:text-slate-200 border-transparent";

const TOGGLE_BASE =
  "flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-medium transition-colors";

export default function TopBar({
  layer,
  onLayerChange,
  viewMode,
  onViewModeChange,
  showGrid3km,
  onToggleGrid3km,
  compareGfs,
  onToggleCompareGfs,
  health,
  selectedLabel,
}: TopBarProps) {
  const isOk = health?.status === "ok";
  const statusText = !health
    ? "Sin conexión"
    : isOk
      ? "En vivo (GFS + IA)"
      : "Degradado";
  const statusDot = !health ? "bg-rose-400" : isOk ? "bg-emerald-400" : "bg-amber-400";
  const healthDetail = health
    ? `${health.inference_ms} ms · ciclo ${health.gfs_cycle_utc}`
    : null;

  return (
    <header
      className="pointer-events-auto absolute left-1/2 topbar-anchor z-30 w-[min(1100px,calc(100vw-1rem))] -translate-x-1/2"
      title={`Punto seleccionado: ${selectedLabel}`}
    >
      <div className="panel rounded-2xl px-3 py-2 flex items-center gap-3 flex-wrap">
        <div className="flex items-center gap-2 min-w-0">
          <Mountain className="h-5 w-5 shrink-0 text-cyan-400" aria-hidden="true" />
          <div className="flex flex-col leading-tight">
            <span className="font-semibold tracking-tight">ApuCast</span>
            <span className="hidden lg:inline text-xs text-slate-400">
              Pronóstico 3 km · Cordillera Blanca
            </span>
          </div>
        </div>

        <div className="flex items-center gap-1 rounded-xl bg-slate-950/60 p-1 mx-auto">
          {LAYER_OPTIONS.map(({ key, label, icon: Icon }) => {
            const active = layer === key;
            return (
              <button
                key={key}
                type="button"
                title={label}
                aria-label={label}
                aria-pressed={active}
                onClick={() => onLayerChange(key)}
                className={`${SEGMENT_BASE} ${active ? SEGMENT_ACTIVE : SEGMENT_INACTIVE}`}
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span className="hidden sm:inline">{label}</span>
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          <div className="flex items-center gap-1 rounded-xl bg-slate-950/60 p-1">
            {VIEW_OPTIONS.map(({ key, label, icon: Icon }) => {
              const active = viewMode === key;
              const text = key === "2d" ? "Mapa 2D" : "Relieve 3D";
              return (
                <button
                  key={key}
                  type="button"
                  title={text}
                  aria-label={text}
                  aria-pressed={active}
                  onClick={() => onViewModeChange(key)}
                  className={`${SEGMENT_BASE} ${active ? SEGMENT_ACTIVE : SEGMENT_INACTIVE}`}
                >
                  <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span className="hidden lg:inline">{label}</span>
                </button>
              );
            })}
          </div>

          <button
            type="button"
            title="Mostrar grilla de 3 km"
            aria-label="Mostrar grilla de 3 km"
            aria-pressed={showGrid3km}
            onClick={onToggleGrid3km}
            className={`${TOGGLE_BASE} ${
              showGrid3km
                ? "text-cyan-300 bg-cyan-500/15 border-cyan-500/40"
                : "text-slate-500 border-transparent hover:text-slate-300"
            }`}
          >
            <Grid3x3 className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span className="hidden xl:inline">Grilla 3 km</span>
          </button>

          <button
            type="button"
            title="Comparar con GFS 27 km"
            aria-label="Comparar con GFS 27 km"
            aria-pressed={compareGfs}
            onClick={onToggleCompareGfs}
            className={`${TOGGLE_BASE} ${
              compareGfs
                ? "text-amber-300 bg-amber-500/15 border-amber-500/40"
                : "text-slate-500 border-transparent hover:text-slate-300"
            }`}
          >
            <Scale className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span className="hidden xl:inline">GFS 27 km</span>
          </button>

          <div
            className="chip flex items-center gap-2 border-slate-800 bg-slate-950/60 text-slate-200"
            title={healthDetail ? `${statusText} · ${healthDetail}` : statusText}
          >
            <span className={`h-2 w-2 rounded-full ${statusDot}`} aria-hidden="true" />
            <span>{statusText}</span>
            {healthDetail && (
              <span className="hidden lg:inline text-slate-400">{healthDetail}</span>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}
