import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, Loader2, RefreshCw } from "lucide-react";
import MapView from "./components/MapView";
import QuickLocations from "./components/QuickLocations";
import SidePanel from "./components/SidePanel";
import TimelineBar from "./components/TimelineBar";
import TopBar from "./components/TopBar";
import { fetchGrid, fetchHealth, fetchMeta, fetchPoint } from "./services/apiClient";
import type {
  GridMetaDTO,
  GridSnapshotDTO,
  HealthResponseDTO,
  LandmarkDTO,
  LayerKey,
  PointForecastDTO,
} from "./types/api";
import { LAYER_SCALES } from "./utils/colorScales";
import type { CellRef } from "./utils/gridGeometry";

export default function App() {
  const [meta, setMeta] = useState<GridMetaDTO | null>(null);
  const [health, setHealth] = useState<HealthResponseDTO | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  const [layer, setLayer] = useState<LayerKey>("risk");
  const [hourIndex, setHourIndex] = useState(0);
  const [viewMode, setViewMode] = useState<"2d" | "3d">("3d");
  const [showGrid3km, setShowGrid3km] = useState(true);
  const [compareGfs, setCompareGfs] = useState(false);
  const [panelOpen, setPanelOpen] = useState(true);

  const [selected, setSelected] = useState<CellRef | null>(null);
  const [activeLandmarkId, setActiveLandmarkId] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<GridSnapshotDTO | null>(null);
  const [point, setPoint] = useState<PointForecastDTO | null>(null);
  const [pointLoading, setPointLoading] = useState(false);
  const [booting, setBooting] = useState(true);

  // Boot: salud + meta desde el backend real
  useEffect(() => {
    let alive = true;
    setBooting(true);
    setBootError(null);
    void (async () => {
      try {
        const [h, m] = await Promise.all([fetchHealth(), fetchMeta()]);
        if (!alive) return;
        setHealth(h);
        setMeta(m);
        const fallback = m.landmarks.find((l) => l.id === "huaraz") ?? m.landmarks[0];
        if (fallback) {
          setSelected({ row: fallback.row, col: fallback.col });
          setActiveLandmarkId(fallback.id);
        }
      } catch (err) {
        if (!alive) return;
        setBootError(err instanceof Error ? err.message : "No se pudo conectar con el backend.");
      } finally {
        if (alive) setBooting(false);
      }
    })();
    return () => {
      alive = false;
    };
  }, [reloadKey]);

  // Snapshot de la capa activa para la hora activa
  useEffect(() => {
    if (!meta) return;
    let alive = true;
    void fetchGrid(hourIndex, layer)
      .then((s) => {
        if (alive) setSnapshot(s);
      })
      .catch((err) => {
        if (alive) console.error("[ApuCast] Error al cargar /grid:", err);
      });
    return () => {
      alive = false;
    };
  }, [meta, hourIndex, layer]);

  // Pronóstico del punto seleccionado (48 h + alertas)
  useEffect(() => {
    if (!meta || !selected) {
      setPoint(null);
      setPointLoading(false);
      return;
    }
    let alive = true;
    setPointLoading(true);
    void fetchPoint(selected.row, selected.col, hourIndex)
      .then((p) => {
        if (!alive) return;
        setPoint(p);
        setPointLoading(false);
      })
      .catch((err) => {
        if (!alive) return;
        console.error("[ApuCast] Error al cargar /point:", err);
        setPointLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [meta, selected, hourIndex]);

  const handleMapSelect = useCallback((cell: CellRef) => {
    setActiveLandmarkId(null);
    setSelected(cell);
  }, []);

  const handleLandmark = useCallback((lm: LandmarkDTO) => {
    setActiveLandmarkId(lm.id);
    setSelected({ row: lm.row, col: lm.col });
  }, []);

  const scale = LAYER_SCALES[layer];
  const activeSnapshot = snapshot && snapshot.layer === layer ? snapshot : null;
  const minVal = activeSnapshot?.min_val ?? scale.domain[0];
  const maxVal = activeSnapshot?.max_val ?? scale.domain[1];
  const unit = activeSnapshot?.unit ?? scale.unit;
  const timestamps = meta?.timestamps_lima ?? [];

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-slate-950">
      <MapView
        meta={meta}
        snapshot={snapshot}
        viewMode={viewMode}
        showGrid3km={showGrid3km}
        compareGfs={compareGfs}
        selected={selected}
        onSelect={handleMapSelect}
      />

      <TopBar
        layer={layer}
        onLayerChange={setLayer}
        viewMode={viewMode}
        onViewModeChange={setViewMode}
        showGrid3km={showGrid3km}
        onToggleGrid3km={() => setShowGrid3km((v) => !v)}
        compareGfs={compareGfs}
        onToggleCompareGfs={() => setCompareGfs((v) => !v)}
        health={health}
        selectedLabel={point?.nearest_landmark ?? "—"}
      />

      <div className="hidden md:block">
        <QuickLocations
          landmarks={meta?.landmarks ?? []}
          activeId={activeLandmarkId}
          onSelect={handleLandmark}
        />
      </div>

      <SidePanel
        point={point}
        hourIndex={hourIndex}
        loading={pointLoading}
        open={panelOpen}
        onToggle={() => setPanelOpen((v) => !v)}
        timestamps={timestamps}
      />

      <TimelineBar
        timestamps={timestamps}
        hourIndex={hourIndex}
        onHourChange={setHourIndex}
        layer={layer}
        minVal={minVal}
        maxVal={maxVal}
        unit={unit}
      />

      {booting && (
        <div className="absolute inset-0 z-50 grid place-items-center bg-slate-950/75 backdrop-blur-sm">
          <div className="panel rounded-2xl px-8 py-6 text-center">
            <Loader2 className="mx-auto h-6 w-6 animate-spin text-cyan-400" aria-hidden="true" />
            <p className="mt-3 text-sm font-medium text-slate-200">Cargando ApuCast…</p>
            <p className="mt-1 text-xs text-slate-500">
              Pronóstico 3 km · Cordillera Blanca
            </p>
          </div>
        </div>
      )}

      {!booting && bootError && (
        <div className="absolute inset-0 z-50 grid place-items-center bg-slate-950/80 backdrop-blur-sm p-4">
          <div className="panel max-w-md rounded-2xl px-7 py-6 text-center">
            <AlertTriangle className="mx-auto h-7 w-7 text-amber-400" aria-hidden="true" />
            <p className="mt-3 text-sm font-semibold text-slate-100">
              No se pudo conectar con el backend de ApuCast
            </p>
            <p className="mt-1.5 text-xs text-slate-400 break-words">{bootError}</p>
            <button
              type="button"
              onClick={() => setReloadKey((k) => k + 1)}
              className="mt-4 inline-flex items-center gap-2 rounded-xl border border-cyan-500/40 bg-cyan-500/15 px-4 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25 transition-colors"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              Reintentar
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
