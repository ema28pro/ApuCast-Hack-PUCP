import { useCallback, useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import MapView from "./components/MapView";
import QuickLocations from "./components/QuickLocations";
import SidePanel from "./components/SidePanel";
import TimelineBar from "./components/TimelineBar";
import TopBar from "./components/TopBar";
import {
  fetchGrid,
  fetchHealth,
  fetchMeta,
  fetchPoint,
  getApiMode,
  onApiModeChange,
  type ApiMode,
} from "./services/apiClient";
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
  const [mode, setMode] = useState<ApiMode>(() => getApiMode());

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

  // El cliente avisa si cambió a modo mock (backend caído o sin VITE_API_BASE_URL)
  useEffect(() => onApiModeChange(setMode), []);

  // Boot: salud + meta (siempre resuelve, con fallback a mock dentro del cliente)
  useEffect(() => {
    let alive = true;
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
      } finally {
        if (alive) setBooting(false);
      }
    })();
    return () => {
      alive = false;
    };
  }, []);

  // Snapshot de la capa activa para la hora activa
  useEffect(() => {
    let alive = true;
    void fetchGrid(hourIndex, layer).then((s) => {
      if (alive) setSnapshot(s);
    });
    return () => {
      alive = false;
    };
  }, [hourIndex, layer]);

  // Pronóstico del punto seleccionado (48 h + alertas)
  useEffect(() => {
    if (!selected) {
      setPoint(null);
      setPointLoading(false);
      return;
    }
    let alive = true;
    setPointLoading(true);
    void fetchPoint(selected.row, selected.col, hourIndex).then((p) => {
      if (!alive) return;
      setPoint(p);
      setPointLoading(false);
    });
    return () => {
      alive = false;
    };
  }, [selected, hourIndex]);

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
        mode={mode}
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
    </div>
  );
}
