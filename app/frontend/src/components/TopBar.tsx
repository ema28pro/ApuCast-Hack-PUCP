import { useEffect, useRef, useState } from "react";
import {
  Box,
  Building2,
  ChevronDown,
  Droplets,
  Layers,
  Loader2,
  LocateFixed,
  MapPin,
  Mountain,
  ShieldAlert,
  Thermometer,
  Trees,
  Waves,
  Wind,
} from "lucide-react";
import type { LandmarkDTO, LayerKey } from "../types/api";

export type MapLayerOption = "temp_wind" | LayerKey;

export interface TopBarProps {
  mapLayer: MapLayerOption;
  onMapLayerChange: (layer: MapLayerOption) => void;
  viewMode: "2d" | "3d";
  onViewModeChange: (mode: "2d" | "3d") => void;
  landmarks: LandmarkDTO[];
  activeLandmarkId: string | null;
  onSelectLandmark: (lm: LandmarkDTO) => void;
  locating: boolean;
  onLocateMe: () => void;
}

const LAYER_OPTIONS: Array<{
  id: MapLayerOption;
  label: string;
  shortLabel: string;
  hint: string;
}> = [
  { id: "temp_wind", label: "Temp. + Viento", shortLabel: "Temp. + Viento", hint: "°C · km/h" },
  { id: "temp", label: "Temperatura", shortLabel: "Temperatura", hint: "°C" },
  { id: "wind", label: "Viento", shortLabel: "Viento", hint: "km/h" },
  { id: "rh", label: "Humedad", shortLabel: "Humedad", hint: "%" },
  { id: "risk", label: "Riesgo agrícola", shortLabel: "Riesgo", hint: "0–100" },
];

function layerIcon(layer: MapLayerOption) {
  if (layer === "temp_wind") return <Layers className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />;
  if (layer === "temp") return <Thermometer className="h-3.5 w-3.5 text-amber-300" aria-hidden="true" />;
  if (layer === "wind") return <Wind className="h-3.5 w-3.5 text-indigo-300" aria-hidden="true" />;
  if (layer === "rh") return <Droplets className="h-3.5 w-3.5 text-sky-300" aria-hidden="true" />;
  return <ShieldAlert className="h-3.5 w-3.5 text-rose-300" aria-hidden="true" />;
}

function categoryIcon(category: LandmarkDTO["category"]) {
  if (category === "city") return <Building2 className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />;
  if (category === "lagoon") return <Waves className="h-3.5 w-3.5 text-sky-300" aria-hidden="true" />;
  if (category === "mountain") return <Mountain className="h-3.5 w-3.5 text-indigo-300" aria-hidden="true" />;
  return <Trees className="h-3.5 w-3.5 text-emerald-300" aria-hidden="true" />;
}

export default function TopBar({
  mapLayer,
  onMapLayerChange,
  viewMode,
  onViewModeChange,
  landmarks,
  activeLandmarkId,
  onSelectLandmark,
  locating,
  onLocateMe,
}: TopBarProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [layerOpen, setLayerOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const layerRef = useRef<HTMLDivElement | null>(null);

  const activeLm = landmarks.find((l) => l.id === activeLandmarkId) ?? null;
  const activeLayerMeta = LAYER_OPTIONS.find((l) => l.id === mapLayer) ?? LAYER_OPTIONS[0];

  useEffect(() => {
    if (!menuOpen && !layerOpen) return;
    const onOutsideClick = (e: MouseEvent) => {
      const target = e.target as Node;
      if (menuRef.current && !menuRef.current.contains(target)) {
        setMenuOpen(false);
      }
      if (layerRef.current && !layerRef.current.contains(target)) {
        setLayerOpen(false);
      }
    };
    window.addEventListener("mousedown", onOutsideClick);
    return () => window.removeEventListener("mousedown", onOutsideClick);
  }, [menuOpen, layerOpen]);

  return (
    <header className="pointer-events-none absolute inset-x-3 top-3 z-30 flex flex-wrap items-center justify-between gap-2">
      {/* Identidad limpia */}
      <div className="pointer-events-auto flex items-center gap-2.5 rounded-2xl border border-slate-700/70 bg-slate-900/85 px-3.5 py-2 shadow-lg backdrop-blur-md">
        <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-cyan-500/20 text-cyan-300">
          <Mountain className="h-4.5 w-4.5" aria-hidden="true" />
        </span>
        <div className="leading-tight">
          <p className="text-sm font-bold tracking-tight text-white">ApuCast</p>
          <p className="text-[11px] text-slate-400">Clima exacto para el campo</p>
        </div>
      </div>

      {/* Controles simples con dropdowns estilizados */}
      <div className="pointer-events-auto flex items-center gap-2">
        {/* Dropdown de capa del mapa */}
        <div ref={layerRef} className="relative">
          <button
            type="button"
            onClick={() => {
              setLayerOpen((v) => !v);
              setMenuOpen(false);
            }}
            aria-expanded={layerOpen}
            aria-label="Cambiar capa del mapa"
            className="inline-flex items-center gap-1.5 rounded-2xl border border-slate-700/70 bg-slate-900/85 px-3 py-2 text-xs font-semibold text-slate-100 shadow-lg backdrop-blur-md transition hover:border-cyan-500/40 hover:bg-slate-800/90"
          >
            {layerIcon(mapLayer)}
            <span className="hidden max-w-[115px] truncate sm:inline">
              {activeLayerMeta.shortLabel}
            </span>
            <ChevronDown
              className={`h-3.5 w-3.5 text-slate-400 transition-transform ${
                layerOpen ? "rotate-180" : ""
              }`}
              aria-hidden="true"
            />
          </button>

          {layerOpen && (
            <div className="absolute right-0 mt-2 w-56 overflow-hidden rounded-2xl border border-slate-700/80 bg-slate-950/95 p-1.5 shadow-2xl backdrop-blur-xl">
              <p className="px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                Capa del mapa
              </p>
              <div className="space-y-0.5">
                {LAYER_OPTIONS.map((opt) => {
                  const isActive = opt.id === mapLayer;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => {
                        onMapLayerChange(opt.id);
                        setLayerOpen(false);
                      }}
                      className={`flex w-full items-center justify-between gap-2 rounded-xl px-2.5 py-2 text-left text-xs transition ${
                        isActive
                          ? "bg-cyan-500/20 text-white"
                          : "text-slate-200 hover:bg-slate-800/80"
                      }`}
                    >
                      <span className="flex min-w-0 items-center gap-2">
                        {layerIcon(opt.id)}
                        <span className="truncate font-medium">{opt.label}</span>
                      </span>
                      <span className="shrink-0 text-[10px] tabular-nums text-slate-400">
                        {opt.hint}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {landmarks.length > 0 && (
          <div ref={menuRef} className="relative">
            <button
              type="button"
              onClick={() => {
                setMenuOpen((v) => !v);
                setLayerOpen(false);
              }}
              aria-expanded={menuOpen}
              className="inline-flex items-center gap-2 rounded-2xl border border-slate-700/70 bg-slate-900/85 px-3 py-2 text-xs font-semibold text-slate-100 shadow-lg backdrop-blur-md transition hover:border-cyan-500/40 hover:bg-slate-800/90"
            >
              {activeLm ? (
                categoryIcon(activeLm.category)
              ) : (
                <MapPin className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />
              )}
              <span className="max-w-[120px] truncate">
                {activeLm ? activeLm.name : "Elegir lugar"}
              </span>
              <ChevronDown
                className={`h-3.5 w-3.5 text-slate-400 transition-transform ${
                  menuOpen ? "rotate-180" : ""
                }`}
                aria-hidden="true"
              />
            </button>

            {menuOpen && (
              <div className="absolute right-0 mt-2 w-60 overflow-hidden rounded-2xl border border-slate-700/80 bg-slate-950/95 p-1.5 shadow-2xl backdrop-blur-xl">
                <p className="px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                  Lugares en Áncash
                </p>
                <div className="space-y-0.5">
                  {landmarks.map((lm) => {
                    const isActive = lm.id === activeLandmarkId;
                    return (
                      <button
                        key={lm.id}
                        type="button"
                        onClick={() => {
                          onSelectLandmark(lm);
                          setMenuOpen(false);
                        }}
                        className={`flex w-full items-center justify-between gap-2 rounded-xl px-2.5 py-2 text-left text-xs transition ${
                          isActive
                            ? "bg-cyan-500/20 text-white"
                            : "text-slate-200 hover:bg-slate-800/80"
                        }`}
                      >
                        <span className="flex items-center gap-2 min-w-0">
                          {categoryIcon(lm.category)}
                          <span className="truncate font-medium">{lm.name}</span>
                        </span>
                        <span className="shrink-0 text-[11px] tabular-nums text-slate-400">
                          {Math.round(lm.elevation_m)} m
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}

        <button
          type="button"
          onClick={onLocateMe}
          disabled={locating}
          className="inline-flex items-center gap-1.5 rounded-2xl border border-cyan-500/40 bg-cyan-500/20 px-3 py-2 text-xs font-semibold text-cyan-100 shadow-lg backdrop-blur-md transition hover:bg-cyan-500/30 disabled:opacity-60"
        >
          {locating ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
          ) : (
            <LocateFixed className="h-3.5 w-3.5" aria-hidden="true" />
          )}
          <span className="hidden sm:inline">Mi ubicación</span>
        </button>

        <button
          type="button"
          onClick={() => onViewModeChange(viewMode === "3d" ? "2d" : "3d")}
          title="Cambiar vista 2D / 3D"
          className="inline-flex items-center gap-1 rounded-2xl border border-slate-700/70 bg-slate-900/85 px-3 py-2 text-xs font-semibold text-slate-200 shadow-lg backdrop-blur-md transition hover:bg-slate-800"
        >
          <Box className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />
          {viewMode.toUpperCase()}
        </button>
      </div>
    </header>
  );
}
