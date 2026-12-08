import { Box, Loader2, LocateFixed, MapPin, Mountain } from "lucide-react";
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

export default function TopBar({
  viewMode,
  onViewModeChange,
  landmarks,
  activeLandmarkId,
  onSelectLandmark,
  locating,
  onLocateMe,
}: TopBarProps) {
  return (
    <header className="pointer-events-none absolute inset-x-3 top-3 z-20 flex flex-wrap items-center justify-between gap-2">
      {/* Identidad limpia */}
      <div className="pointer-events-auto flex items-center gap-2.5 rounded-2xl border border-slate-700/70 bg-slate-900/85 px-3.5 py-2 shadow-lg backdrop-blur-md">
        <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-cyan-500/20 text-cyan-300">
          <Mountain className="h-4.5 w-4.5" aria-hidden="true" />
        </span>
        <div className="leading-tight">
          <p className="text-sm font-bold tracking-tight text-white">ApuCast</p>
          <p className="text-[11px] text-slate-400">Clima 3 km · Cordillera Blanca</p>
        </div>
      </div>

      {/* Solo 3 controles simples */}
      <div className="pointer-events-auto flex items-center gap-2">
        {landmarks.length > 0 && (
          <div className="relative flex items-center rounded-2xl border border-slate-700/70 bg-slate-900/85 px-2.5 py-1.5 shadow-lg backdrop-blur-md">
            <MapPin className="mr-1.5 h-3.5 w-3.5 shrink-0 text-cyan-300" aria-hidden="true" />
            <select
              aria-label="Elegir un lugar de la Cordillera Blanca"
              value={activeLandmarkId ?? ""}
              onChange={(e) => {
                const found = landmarks.find((l) => l.id === e.target.value);
                if (found) onSelectLandmark(found);
              }}
              className="bg-transparent pr-1 text-xs font-medium text-slate-100 outline-none cursor-pointer"
            >
              <option value="" className="bg-slate-900 text-slate-300">
                Ir a un pueblo…
              </option>
              {landmarks.map((lm) => (
                <option key={lm.id} value={lm.id} className="bg-slate-900 text-slate-100">
                  {lm.name} ({Math.round(lm.elevation_m)} m)
                </option>
              ))}
            </select>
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
