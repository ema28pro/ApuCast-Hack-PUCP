import { Building2, Mountain, Route, Waves, type LucideIcon } from "lucide-react";
import type { LandmarkDTO } from "../types/api";

export interface QuickLocationsProps {
  landmarks: LandmarkDTO[];
  activeId: string | null;
  onSelect: (lm: LandmarkDTO) => void;
}

const CATEGORY_ICONS: Record<LandmarkDTO["category"], LucideIcon> = {
  city: Building2,
  valley: Route,
  mountain: Mountain,
  lagoon: Waves,
};

export default function QuickLocations({ landmarks, activeId, onSelect }: QuickLocationsProps) {
  const sorted = [...landmarks].sort((a, b) => a.elevation_m - b.elevation_m);

  return (
    <div className="pointer-events-auto absolute left-3 quick-anchor z-20 flex flex-col gap-2">
      <div className="panel rounded-xl p-2 max-w-[220px]">
        <p className="text-[10px] uppercase tracking-widest text-slate-500 mb-1">
          Ubicaciones rápidas
        </p>

        {sorted.length === 0 ? (
          <p className="text-[11px] text-slate-500">Cargando lugares…</p>
        ) : (
          <div className="flex flex-col gap-1">
            {sorted.map((lm) => {
              const Icon = CATEGORY_ICONS[lm.category];
              const active = activeId === lm.id;
              return (
                <button
                  key={lm.id}
                  type="button"
                  title={`${lm.name} · ${lm.elevation_m} m`}
                  aria-pressed={active}
                  onClick={() => onSelect(lm)}
                  className={`flex items-center gap-2 rounded-lg px-2 py-1.5 text-left text-xs transition-colors border ${
                    active
                      ? "bg-cyan-500/15 text-cyan-200 border-cyan-500/40"
                      : "text-slate-300 hover:bg-slate-800/70 border-slate-800"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span className="flex-1 truncate">{lm.name}</span>
                  <span className="hidden sm:block text-[10px] text-slate-500 tabular-nums">
                    {`${lm.elevation_m} m`}
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
