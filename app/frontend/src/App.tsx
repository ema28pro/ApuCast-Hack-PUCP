import { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, Loader2, RefreshCw } from "lucide-react";
import MapView, { type MapPin } from "./components/MapView";
import TopBar from "./components/TopBar";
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
  const [meta, setMeta] = useState<GridMetaDTO | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const [booting, setBooting] = useState(true);

  const [hourIndex, setHourIndex] = useState(0);
  const [viewMode, setViewMode] = useState<"2d" | "3d">("3d");
  const [compareGfs, setCompareGfs] = useState(false);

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
  const [locationNotice, setLocationNotice] = useState<string | null>(null);

  const geoAttemptedRef = useRef(false);

  const selectCordilleraDefault = useCallback((m: GridMetaDTO) => {
    const huaraz = m.landmarks.find((l) => l.id === "huaraz") ?? m.landmarks[0];
    if (!huaraz) return;
    setOutsideForecast(null);
    setLocationNotice(null);
    setActiveLandmarkId(huaraz.id);
    setSelected({ row: huaraz.row, col: huaraz.col });
    setPin({ lat: huaraz.lat, lon: huaraz.lon, inDomain: true });
  }, []);

  const handleSelectOutside = useCallback((latLon: { lat: number; lon: number }) => {
    setActiveLandmarkId(null);
    setSelected(null);
    setPoint(null);

    if (!isInsidePeru(latLon.lat, latLon.lon)) {
      setPin(null);
      setOutsideForecast(null);
      setLocationNotice(
        "Esta ubicación está fuera del Perú. ApuCast ofrece alta precisión de 3 km en la Cordillera Blanca.",
      );
      return;
    }

    setPin({ lat: latLon.lat, lon: latLon.lon, inDomain: false });
    setLocationNotice(
      "Lo sentimos, aún no tenemos pronóstico de 3 km en esta zona (solo Cordillera Blanca). Te mostramos el clima general de Open-Meteo:",
    );
    setOutsideLoading(true);
    void fetchOpenMeteoPoint(latLon.lat, latLon.lon)
      .then((res) => {
        setOutsideForecast(res);
      })
      .catch(() => {
        setOutsideForecast(null);
        setLocationNotice(
          "Lo sentimos, aún no tenemos cobertura de 3 km en esta zona y Open-Meteo no respondió.",
        );
      })
      .finally(() => {
        setOutsideLoading(false);
      });
  }, []);

  const locateUser = useCallback(
    (m: GridMetaDTO | null, silentOnError: boolean) => {
      if (!navigator.geolocation) {
        if (!silentOnError) {
          setLocationNotice("Tu navegador no permite detectar la ubicación.");
        }
        return;
      }
      setLocating(true);
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          setLocating(false);
          const lat = pos.coords.latitude;
          const lon = pos.coords.longitude;
          if (!isInsidePeru(lat, lon)) {
            if (!silentOnError) {
              setLocationNotice(
                "Tu ubicación está fuera del Perú. Mostrando la Cordillera Blanca (3 km).",
              );
            }
            return;
          }
          const cell = m ? latLonToCell(m.bounds, lat, lon) : null;
          if (cell) {
            setOutsideForecast(null);
            setLocationNotice(null);
            setActiveLandmarkId(null);
            setSelected(cell);
            setPin({ lat, lon, inDomain: true });
          } else {
            handleSelectOutside({ lat, lon });
          }
        },
        () => {
          setLocating(false);
          if (!silentOnError) {
            setLocationNotice(
              "No se pudo obtener tu ubicación. Toca cualquier punto del mapa para ver su clima.",
            );
          }
        },
        { enableHighAccuracy: false, timeout: 8000, maximumAge: 300000 },
      );
    },
    [handleSelectOutside],
  );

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
        if (!geoAttemptedRef.current) {
          geoAttemptedRef.current = true;
          locateUser(m, true);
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
  }, [reloadKey, selectCordilleraDefault, locateUser]);

  // Carga en paralelo Temperatura + Viento para la capa mezclada del mapa
  useEffect(() => {
    if (!meta) return;
    let alive = true;
    void Promise.all([fetchGrid(hourIndex, "temp"), fetchGrid(hourIndex, "wind")])
      .then(([tSnap, wSnap]) => {
        if (!alive) return;
        setTempSnapshot(tSnap);
        setWindSnapshot(wSnap);
      })
      .catch((err) => {
        if (alive) console.error("[ApuCast] Error al cargar /grid:", err);
      });
    return () => {
      alive = false;
    };
  }, [meta, hourIndex]);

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
    setLocationNotice(null);
    setActiveLandmarkId(null);
    setSelected(cell);
    setPin({ lat: latLon.lat, lon: latLon.lon, inDomain: true });
  }, []);

  const handleSelectLandmark = useCallback((lm: LandmarkDTO) => {
    setOutsideForecast(null);
    setLocationNotice(null);
    setActiveLandmarkId(lm.id);
    setSelected({ row: lm.row, col: lm.col });
    setPin({ lat: lm.lat, lon: lm.lon, inDomain: true });
  }, []);

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-slate-950">
      <MapView
        meta={meta}
        tempSnapshot={tempSnapshot}
        windSnapshot={windSnapshot}
        viewMode={viewMode}
        showGrid3km={true}
        compareGfs={compareGfs}
        selected={selected}
        pin={pin}
        onSelectCell={handleSelectCell}
        onSelectOutside={handleSelectOutside}
      />

      <TopBar
        viewMode={viewMode}
        onViewModeChange={setViewMode}
        landmarks={meta?.landmarks ?? []}
        activeLandmarkId={activeLandmarkId}
        onSelectLandmark={handleSelectLandmark}
        locating={locating}
        onLocateMe={() => locateUser(meta, false)}
      />

      <WeatherSheet
        point={point}
        outsideForecast={outsideForecast}
        outsideLoading={outsideLoading}
        pointLoading={pointLoading}
        hourIndex={hourIndex}
        onHourChange={setHourIndex}
        tempMin={tempSnapshot?.min_val ?? -4}
        tempMax={tempSnapshot?.max_val ?? 26}
        compareGfs={compareGfs}
        onToggleCompareGfs={() => setCompareGfs((v) => !v)}
        onGoToCordillera={() => meta && selectCordilleraDefault(meta)}
        locationNotice={locationNotice}
      />

      {booting && (
        <div className="absolute inset-0 z-50 grid place-items-center bg-slate-950/75 backdrop-blur-sm">
          <div className="rounded-3xl border border-slate-800 bg-slate-900/90 px-8 py-6 text-center shadow-2xl">
            <Loader2 className="mx-auto h-6 w-6 animate-spin text-cyan-400" aria-hidden="true" />
            <p className="mt-3 text-sm font-semibold text-slate-100">Cargando ApuCast…</p>
            <p className="mt-1 text-xs text-slate-400">Pronóstico 3 km · Cordillera Blanca</p>
          </div>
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
