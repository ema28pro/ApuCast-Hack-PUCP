import { useEffect, useRef, useState } from "react";
import {
  Box,
  Building2,
  ChevronDown,
  Droplets,
  Info,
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
  X,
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
  onOpenAbout: () => void;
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

const LAYER_INFO: Record<
  MapLayerOption,
  { title: string; formula: string; reference: string }
> = {
  temp_wind: {
    title: "Mapa combinado: Temperatura + Viento",
    formula:
      "Mezcla la temperatura a 2 m (°C) con la rapidez del viento √(U² + V²) para distinguir en una vista zonas frías y quebradas ventosas.",
    reference:
      "El color indica temperatura (°C); el brillo y contraste se intensifican donde aumenta el viento (km/h).",
  },
  temp: {
    title: "Temperatura del aire a 2 m (°C)",
    formula:
      "Calculada mediante downscaling IA sobre el relieve real (DEM): T(°C) = T(K) − 273.15, calibrada para la Cordillera Blanca.",
    reference:
      "Umbrales SENAMHI: ≤ 2 °C enfriamiento agrícola · ≤ 0 °C helada meteorológica · ≤ −3 °C helada severa.",
  },
  wind: {
    title: "Rapidez del viento a 10 m (km/h)",
    formula:
      "Magnitud del vector de viento √(U² + V²) × 3.6 km/h ajustada al relieve de valles y quebradas.",
    reference:
      "Escala Beaufort (OMM): ≥ 29 km/h deriva al fumigar (F5) · ≥ 39 km/h fuerte (F6) · ≥ 50 km/h muy fuerte (F7).",
  },
  rh: {
    title: "Humedad relativa a 2 m (%)",
    formula:
      "Porcentaje de saturación de humedad en el aire predicho por el modelo, acotado físicamente entre 0 % y 100 %.",
    reference:
      "≥ 90 % indica neblina densa; activa alerta de rancha (Criterio Hutton) si T_mín ≥ 10 °C por ≥ 6 h.",
  },
  risk: {
    title: "Índice de riesgo agrícola (0–100)",
    formula:
      "Índice compuesto propio de ApuCast: amenaza dominante + 0.25 × amenazas secundarias (helada, viento, neblina/rancha y sensación térmica NWS).",
    reference:
      "Escala visual: 0–34 bajo (verde) · 35–59 moderado (amarillo) · 60–79 alto (naranja) · 80–100 extremo (rojo).",
  },
};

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
  onOpenAbout,
}: TopBarProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [layerOpen, setLayerOpen] = useState(false);
  const [infoHover, setInfoHover] = useState(false);
  const [infoPinned, setInfoPinned] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const layerRef = useRef<HTMLDivElement | null>(null);
  const infoRef = useRef<HTMLDivElement | null>(null);

  const showLayerInfo = infoHover || infoPinned;
  const activeLm = landmarks.find((l) => l.id === activeLandmarkId) ?? null;
  const activeLayerMeta = LAYER_OPTIONS.find((l) => l.id === mapLayer) ?? LAYER_OPTIONS[0];
  const activeLayerInfo = LAYER_INFO[mapLayer];

  useEffect(() => {
    if (!menuOpen && !layerOpen && !infoPinned) return;
    const onOutsideClick = (e: MouseEvent) => {
      const target = e.target as Node;
      if (menuRef.current && !menuRef.current.contains(target)) {
        setMenuOpen(false);
      }
      if (layerRef.current && !layerRef.current.contains(target)) {
        setLayerOpen(false);
      }
      if (infoRef.current && !infoRef.current.contains(target)) {
        setInfoPinned(false);
      }
    };
    window.addEventListener("mousedown", onOutsideClick);
    return () => window.removeEventListener("mousedown", onOutsideClick);
  }, [menuOpen, layerOpen, infoPinned]);

  return (
    <header className="pointer-events-none absolute inset-x-3 top-3 z-30 flex flex-wrap items-center justify-between gap-2">
      {/* Identidad limpia (clic lleva a /about) */}
      <a
        href="/about"
        onClick={(e) => {
          e.preventDefault();
          onOpenAbout();
        }}
        title="Acerca de ApuCast"
        className="pointer-events-auto flex items-center gap-2.5 rounded-2xl border border-slate-700/70 bg-slate-900/85 px-3.5 py-2 shadow-lg backdrop-blur-md transition-colors hover:border-cyan-500/40"
      >
        <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-cyan-500/20 text-cyan-300">
          <Mountain className="h-4.5 w-4.5" aria-hidden="true" />
        </span>
        <div className="leading-tight">
          <p className="text-sm font-bold tracking-tight text-white">ApuCast</p>
          <p className="text-[11px] text-slate-400">Clima exacto para el campo</p>
        </div>
      </a>

      {/* Controles simples con dropdowns estilizados */}
      <div className="pointer-events-auto flex items-center gap-2">
        {/* Info ⓘ de la capa activa (hover en PC / click en PC y móvil) */}
        <div
          ref={infoRef}
          className="relative"
          onMouseEnter={() => setInfoHover(true)}
          onMouseLeave={() => setInfoHover(false)}
        >
          <button
            type="button"
            onClick={() => {
              setInfoPinned((v) => !v);
              setLayerOpen(false);
              setMenuOpen(false);
            }}
            aria-expanded={showLayerInfo}
            aria-label="Cómo se calcula esta capa"
            title="Cómo se calcula esta capa"
            className={`flex h-8 w-8 items-center justify-center rounded-full border shadow-lg backdrop-blur-md transition ${
              showLayerInfo
                ? "border-cyan-400/70 bg-cyan-500/20 text-cyan-200"
                : "border-slate-700/70 bg-slate-900/85 text-slate-300 hover:border-cyan-500/40 hover:text-cyan-200"
            }`}
          >
            <Info className="h-3.5 w-3.5" aria-hidden="true" />
          </button>

          {showLayerInfo && (
            <div className="absolute right-0 top-full z-40 pt-2">
              <div className="w-72 rounded-2xl border border-slate-700/90 bg-slate-950/95 p-3 text-xs text-slate-200 shadow-2xl backdrop-blur-xl">
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-1.5 font-bold text-white">
                    {layerIcon(mapLayer)}
                    <span>{activeLayerInfo.title}</span>
                  </div>
                  {infoPinned && (
                    <button
                      type="button"
                      onClick={() => {
                        setInfoPinned(false);
                        setInfoHover(false);
                      }}
                      aria-label="Cerrar explicación"
                      className="rounded-md p-0.5 text-slate-400 hover:bg-slate-800 hover:text-white"
                    >
                      <X className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  )}
                </div>
                <p className="mt-1.5 text-[11px] leading-relaxed text-slate-300">
                  {activeLayerInfo.formula}
                </p>
                <p className="mt-2 rounded-xl border border-slate-800 bg-slate-900/80 px-2.5 py-1.5 text-[10.5px] leading-snug text-cyan-200/90">
                  {activeLayerInfo.reference}
                </p>
              </div>
            </div>
          )}
        </div>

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
