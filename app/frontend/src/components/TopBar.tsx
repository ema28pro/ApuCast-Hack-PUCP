import { useEffect, useRef, useState } from "react";
import {
  Box,
  Building2,
  ChevronDown,
  Loader2,
  LocateFixed,
  MapPin,
  Mountain,
  Trees,
  Waves,
} from "lucide-react";
import type { LandmarkDTO } from "../types/api";

export interface TopBarProps {
  viewMode: "2d" | "3d";
  onViewModeChange: (mode: "2d" | "3d") => void;
  landmarks: LandmarkDTO[];
  activeLandmarkId: string | null;
  onSelectLandmark: (lm: LandmarkDTO) => void;
  locating: boolean;
  onLocateMe: () => void;
}

function categoryIcon(category: LandmarkDTO["category"]) {
  if (category === "city") return <Building2 className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />;
  if (category === "lagoon") return <Waves className="h-3.5 w-3.5 text-sky-300" aria-hidden="true" />;
  if (category === "mountain") return <Mountain className="h-3.5 w-3.5 text-indigo-300" aria-hidden="true" />;
  return <Trees className="h-3.5 w-3.5 text-emerald-300" aria-hidden="true" />;
}

export default function TopBar({
  viewMode,
  onViewModeChange,
  landmarks,
  activeLandmarkId,
  onSelectLandmark,
  locating,
  onLocateMe,
}: TopBarProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  const activeLm = landmarks.find((l) => l.id === activeLandmarkId) ?? null;

  useEffect(() => {
    if (!menuOpen) return;
    const onOutsideClick = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    window.addEventListener("mousedown", onOutsideClick);
    return () => window.removeEventListener("mousedown", onOutsideClick);
  }, [menuOpen]);

  return (
    <header className="pointer-events-none absolute inset-x-3 top-3 z-30 flex flex-wrap items-center justify-between gap-2">
      {/* Identidad limpia */}
      <div className="pointer-events-auto flex items-center gap-2.5 rounded-2xl border border-slate-700/70 bg-slate-900/85 px-3.5 py-2 shadow-lg backdrop-blur-md">
        <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-cyan-500/20 text-cyan-300">
          <Mountain className="h-4.5 w-4.5" aria-hidden="true" />
        </span>
        <div className="leading-tight">
          <p className="text-sm font-bold tracking-tight text-white">ApuCast</p>
          <p className="text-[11px] text-slate-400">Clima en la Cordillera Blanca</p>
        </div>
      </div>

      {/* Controles simples con dropdown estilizado */}
      <div className="pointer-events-auto flex items-center gap-2">
        {landmarks.length > 0 && (
          <div ref={menuRef} className="relative">
            <button
              type="button"
              onClick={() => setMenuOpen((v) => !v)}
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
