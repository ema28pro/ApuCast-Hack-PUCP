import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, Loader2, LocateFixed, RefreshCw, X } from "lucide-react";
import AboutPage from "./components/AboutPage";
import MapView, { type MapPin } from "./components/MapView";
import TopBar, { type MapLayerOption } from "./components/TopBar";
import WeatherSheet from "./components/WeatherSheet";
import { fetchGrid, fetchHealth, fetchMeta, fetchPoint } from "./services/apiClient";
import {
  fetchOpenMeteoPoint,
  isInsidePeru,
  type OpenMeteoPointForecast,
} from "./services/openMeteoClient";
import type {
  GridMetaDTO,
  GridSnapshotDTO,
  LandmarkDTO,
  PointForecastDTO,
} from "./types/api";
import { latLonToCell, type CellRef } from "./utils/gridGeometry";

export default function App() {
  const [pathname, setPathname] = useState<string>(() => window.location.pathname);
  const [meta, setMeta] = useState<GridMetaDTO | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const [booting, setBooting] = useState(true);

  const [hourIndex, setHourIndex] = useState(0);
  const [mapLayer, setMapLayer] = useState<MapLayerOption>("temp_wind");
  const [viewMode, setViewMode] = useState<"2d" | "3d">("3d");

  const [selected, setSelected] = useState<CellRef | null>(null);
  const [pin, setPin] = useState<MapPin | null>(null);
  const [activeLandmarkId, setActiveLandmarkId] = useState<string | null>(null);

  const [tempSnapshot, setTempSnapshot] = useState<GridSnapshotDTO | null>(null);
  const [windSnapshot, setWindSnapshot] = useState<GridSnapshotDTO | null>(null);
  const [point, setPoint] = useState<PointForecastDTO | null>(null);
  const [pointLoading, setPointLoading] = useState(false);

  const [outsideForecast, setOutsideForecast] = useState<OpenMeteoPointForecast | null>(null);
  const [outsideLoading, setOutsideLoading] = useState(false);
  const [locating, setLocating] = useState(false);
  const [sheetMinimized, setSheetMinimized] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [showGeoPrompt, setShowGeoPrompt] = useState<boolean>(() => {
    try {
      return !sessionStorage.getItem("apucast_geo_asked");
    } catch {
      return true;
    }
  });

  const navigateTo = useCallback((nextPath: string) => {
    if (window.location.pathname !== nextPath) {
      window.history.pushState({}, "", nextPath);
    }
    setPathname(nextPath);
  }, []);

  useEffect(() => {
    const onPopState = () => setPathname(window.location.pathname);
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 5500);
    return () => clearTimeout(t);
  }, [toast]);

  const selectCordilleraDefault = useCallback((m: GridMetaDTO) => {
    const huaraz = m.landmarks.find((l) => l.id === "huaraz") ?? m.landmarks[0];
    if (!huaraz) return;
    setOutsideForecast(null);
    setActiveLandmarkId(huaraz.id);
    setSelected({ row: huaraz.row, col: huaraz.col });
    setPin({ lat: huaraz.lat, lon: huaraz.lon, inDomain: true });
    setSheetMinimized(false);
  }, []);

  const handleSelectOutside = useCallback(
    (latLon: { lat: number; lon: number }) => {
      setActiveLandmarkId(null);
      setSelected(null);
      setPoint(null);

      if (!isInsidePeru(latLon.lat, latLon.lon)) {
        setPin(null);
        setOutsideForecast(null);
        showToast("Tu ubicación está fuera del Perú.");
        return;
      }

      setPin({ lat: latLon.lat, lon: latLon.lon, inDomain: false });
      setSheetMinimized(false);
      showToast("Aún no tenemos cobertura de alta precisión aquí. Mostrando Open-Meteo.");
      setOutsideLoading(true);
      void fetchOpenMeteoPoint(latLon.lat, latLon.lon)
        .then((res) => {
          setOutsideForecast(res);
        })
        .catch(() => {
          setOutsideForecast(null);
          showToast("No se pudo obtener el clima general de Open-Meteo.");
        })
        .finally(() => {
          setOutsideLoading(false);
        });
    },
    [showToast],
  );

  const locateUser = useCallback(
    (m: GridMetaDTO | null) => {
      if (!navigator.geolocation) {
        showToast("Tu navegador no permite detectar la ubicación.");
        return;
      }
      setLocating(true);
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          setLocating(false);
          const lat = pos.coords.latitude;
          const lon = pos.coords.longitude;
          if (!isInsidePeru(lat, lon)) {
            showToast("Tu ubicación está fuera del Perú.");
            return;
          }
          const cell = m ? latLonToCell(m.bounds, lat, lon) : null;
          if (cell) {
            setOutsideForecast(null);
            setActiveLandmarkId(null);
            setSelected(cell);
            setPin({ lat, lon, inDomain: true });
            setSheetMinimized(false);
          } else {
            handleSelectOutside({ lat, lon });
          }
        },
        () => {
          setLocating(false);
          showToast("No se pudo obtener tu ubicación. Toca cualquier punto del mapa.");
        },
        { enableHighAccuracy: false, timeout: 8000, maximumAge: 300000 },
      );
    },
    [handleSelectOutside, showToast],
  );

  const dismissGeoPrompt = (accept: boolean) => {
    setShowGeoPrompt(false);
    try {
      sessionStorage.setItem("apucast_geo_asked", "1");
    } catch {
      // ignore storage errors
    }
    if (accept) {
      locateUser(meta);
    }
  };

  // Boot: salud + meta desde el backend real
  useEffect(() => {
    let alive = true;
    setBooting(true);
    setBootError(null);
    void (async () => {
      try {
        const [, m] = await Promise.all([fetchHealth(), fetchMeta()]);
        if (!alive) return;
        setMeta(m);
        selectCordilleraDefault(m);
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
  }, [reloadKey, selectCordilleraDefault]);

  // Carga la capa activa del mapa (mezcla Temp.+Viento o capa individual)
  useEffect(() => {
    if (!meta) return;
    let alive = true;
    if (mapLayer === "temp_wind") {
      void Promise.all([fetchGrid(hourIndex, "temp"), fetchGrid(hourIndex, "wind")])
        .then(([tSnap, wSnap]) => {
          if (!alive) return;
          setTempSnapshot(tSnap);
          setWindSnapshot(wSnap);
        })
        .catch((err) => {
          if (alive) console.error("[ApuCast] Error al cargar /grid:", err);
        });
    } else {
      void fetchGrid(hourIndex, mapLayer)
        .then((snap) => {
          if (!alive) return;
          setTempSnapshot(snap);
          setWindSnapshot(null);
        })
        .catch((err) => {
          if (alive) console.error("[ApuCast] Error al cargar /grid:", err);
        });
    }
    return () => {
      alive = false;
    };
  }, [meta, hourIndex, mapLayer]);

  // Pronóstico del punto seleccionado (dentro de la Cordillera Blanca 3 km)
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

  const handleSelectCell = useCallback((cell: CellRef, latLon: { lat: number; lon: number }) => {
    setOutsideForecast(null);
    setActiveLandmarkId(null);
    setSelected(cell);
    setPin({ lat: latLon.lat, lon: latLon.lon, inDomain: true });
    setSheetMinimized(false);
  }, []);

  const handleSelectLandmark = useCallback((lm: LandmarkDTO) => {
    setOutsideForecast(null);
    setActiveLandmarkId(lm.id);
    setSelected({ row: lm.row, col: lm.col });
    setPin({ lat: lm.lat, lon: lm.lon, inDomain: true });
    setSheetMinimized(false);
  }, []);

  if (pathname === "/about" || pathname === "/about/") {
    return <AboutPage onBack={() => navigateTo("/")} />;
  }

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-slate-950">
      <MapView
        meta={meta}
        mapLayer={mapLayer}
        tempSnapshot={tempSnapshot}
        windSnapshot={windSnapshot}
        viewMode={viewMode}
        showGrid3km={true}
        compareGfs={false}
        selected={selected}
        pin={pin}
        onSelectCell={handleSelectCell}
        onSelectOutside={handleSelectOutside}
      />

      <TopBar
        mapLayer={mapLayer}
        onMapLayerChange={setMapLayer}
        viewMode={viewMode}
        onViewModeChange={setViewMode}
        landmarks={meta?.landmarks ?? []}
        activeLandmarkId={activeLandmarkId}
        onSelectLandmark={handleSelectLandmark}
        locating={locating}
        onLocateMe={() => locateUser(meta)}
        onOpenAbout={() => navigateTo("/about")}
      />

      {/* Notificación toast flotante (no ocupa espacio en el panel) */}
      {toast && (
        <div
          role="status"
          className="fixed inset-x-3 top-28 z-40 flex items-center justify-between gap-2.5 rounded-2xl border border-amber-500/40 bg-slate-950/95 px-3.5 py-2 text-xs font-medium text-amber-100 shadow-2xl backdrop-blur-xl sm:inset-x-auto sm:left-1/2 sm:top-16 sm:max-w-md sm:-translate-x-1/2"
        >
          <div className="flex min-w-0 items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-300" aria-hidden="true" />
            <span className="leading-snug">{toast}</span>
          </div>
          <button
            type="button"
            onClick={() => setToast(null)}
            aria-label="Cerrar notificación"
            className="shrink-0 rounded-lg p-0.5 text-slate-400 hover:bg-slate-800 hover:text-white"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      )}

      {/* Diálogo amable pidiendo ubicación ANTES del permiso del navegador */}
      {!booting && !bootError && showGeoPrompt && (
        <div className="fixed inset-0 z-50 grid place-items-center bg-slate-950/60 p-4 backdrop-blur-sm">
          <div className="w-full max-w-sm rounded-3xl border border-slate-700/80 bg-slate-900/95 p-6 text-center shadow-2xl">
            <span className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-cyan-500/20 text-cyan-300">
              <LocateFixed className="h-6 w-6" aria-hidden="true" />
            </span>
            <h2 className="mt-3 text-base font-bold text-white">¿Usar tu ubicación actual?</h2>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-300">
              Así ubicamos tu parcela o pueblo en el mapa y te mostramos el pronóstico más cercano.
            </p>
            <div className="mt-5 flex flex-col gap-2 sm:flex-row">
              <button
                type="button"
                onClick={() => dismissGeoPrompt(true)}
                className="flex-1 rounded-xl bg-cyan-500 px-4 py-2.5 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400"
              >
                Sí, usar mi ubicación
              </button>
              <button
                type="button"
                onClick={() => dismissGeoPrompt(false)}
                className="flex-1 rounded-xl border border-slate-700 bg-slate-800/80 px-4 py-2.5 text-xs font-medium text-slate-200 transition hover:bg-slate-800"
              >
                Elegir en el mapa
              </button>
            </div>
          </div>
        </div>
      )}

      <WeatherSheet
        point={point}
        outsideForecast={outsideForecast}
        outsideLoading={outsideLoading}
        pointLoading={pointLoading}
        hourIndex={hourIndex}
        onHourChange={setHourIndex}
        mapLayer={mapLayer}
        tempMin={tempSnapshot?.min_val ?? -4}
        tempMax={tempSnapshot?.max_val ?? 26}
        onGoToCordillera={() => meta && selectCordilleraDefault(meta)}
        minimized={sheetMinimized}
        onToggleMinimize={() => setSheetMinimized((v) => !v)}
      />

      {(booting || (!bootError && !tempSnapshot)) && (
        <div
          role="status"
          className="pointer-events-none fixed left-1/2 top-28 z-40 flex -translate-x-1/2 items-center gap-2.5 whitespace-nowrap rounded-full border border-cyan-500/40 bg-slate-950/85 px-4 py-2 text-xs font-medium text-cyan-100 shadow-2xl backdrop-blur-xl sm:top-16"
        >
          <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-300" aria-hidden="true" />
          <span>Calibrando mapa climático…</span>
        </div>
      )}

      {!booting && bootError && (
        <div className="absolute inset-0 z-50 grid place-items-center bg-slate-950/80 backdrop-blur-sm p-4">
          <div className="max-w-md rounded-3xl border border-slate-800 bg-slate-900/95 px-7 py-6 text-center shadow-2xl">
            <AlertTriangle className="mx-auto h-7 w-7 text-amber-400" aria-hidden="true" />
            <p className="mt-3 text-sm font-semibold text-slate-100">
              No se pudo conectar con ApuCast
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
