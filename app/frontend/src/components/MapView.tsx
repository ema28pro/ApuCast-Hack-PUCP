import { useEffect, useRef, useState } from "react";
import {
  AttributionControl,
  Map as MapLibreMap,
  Marker,
  NavigationControl,
  type GeoJSONSource,
  type ImageSource,
  type StyleSpecification,
} from "maplibre-gl";
import type { FeatureCollection } from "geojson";
import type { GridBoundsDTO, GridMetaDTO, GridSnapshotDTO } from "../types/api";
import type { MapLayerOption } from "./TopBar";
import { LAYER_SCALES } from "../utils/colorScales";
import {
  COLS,
  ROWS,
  cellCenter,
  cellPolygonFeature,
  createMatrixCanvas,
  gridLineFeatures,
  imageSourceCoordinates,
  latLonToCell,
  renderMatrixToCanvas,
  renderTempWindToCanvas,
  type CellRef,
  type GImageCoordinates,
} from "../utils/gridGeometry";

export interface MapPin {
  lat: number;
  lon: number;
  inDomain: boolean;
}

export interface MapViewProps {
  meta: GridMetaDTO | null;
  mapLayer: MapLayerOption;
  tempSnapshot: GridSnapshotDTO | null;
  windSnapshot: GridSnapshotDTO | null;
  viewMode: "2d" | "3d";
  showGrid3km: boolean;
  compareGfs: boolean;
  selected: CellRef | null;
  pin: MapPin | null;
  onSelectCell: (cell: CellRef, latLon: { lat: number; lon: number }) => void;
  onSelectOutside: (latLon: { lat: number; lon: number }) => void;
}

const CENTER: [number, number] = [-77.55, -9.45];
const ZOOM = 8.8;
const PITCH_3D = 58;
const BEARING_3D = -20;
const OPACITY_HEAT = 0.58;
const OPACITY_HEAT_COMPARE = 0.3;
/** Limita el paneo del mapa únicamente al territorio del Perú [SO, NE]. */
const PERU_MAX_BOUNDS: [[number, number], [number, number]] = [
  [-82.0, -18.8],
  [-68.0, 0.5],
];

/** Bounds de respaldo solo para crear las fuentes antes de llegar `/meta`. */
const FALLBACK_BOUNDS: GridBoundsDTO = {
  north: -8.3896,
  south: -10.2777,
  west: -78.0467,
  east: -77.0899,
};

const EMPTY_FC = { type: "FeatureCollection", features: [] } as unknown as FeatureCollection;

const BASE_STYLE: StyleSpecification = {
  version: 8,
  sources: {
    basemap: {
      type: "raster",
      // Dark Gray Base de Esri: sin API key ni token (CARTO exige key para raster)
      tiles: [
        "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
      ],
      tileSize: 256,
      maxzoom: 16,
      attribution:
        '© <a href="https://www.esri.com/">Esri</a>, HERE, Garmin, FAO, NOAA, USGS, OpenStreetMap contributors',
    },
  },
  layers: [
    {
      id: "basemap-dark",
      type: "raster",
      source: "basemap",
      paint: { "raster-fade-duration": 0 },
    },
  ],
};

/** GeoJSON propio (tipos estructurales) → tipos GeoJSON de MapLibre. */
function toFc(data: unknown): FeatureCollection {
  return data as FeatureCollection;
}

function drawToImage(map: MapLibreMap, sourceId: string, canvas: HTMLCanvasElement): void {
  const source = map.getSource<ImageSource>(sourceId);
  if (!source) return;
  try {
    source.updateImage({
      url: canvas.toDataURL("image/png"),
      coordinates: currentCoordinates(map, sourceId),
    });
  } catch {
    // el source aún no terminó de cargar: el siguiente snapshot reintenta
  }
}

function currentCoordinates(map: MapLibreMap, sourceId: string): GImageCoordinates {
  const source = map.getSource<ImageSource>(sourceId);
  const coords = source?.coordinates;
  return coords
    ? (coords as unknown as GImageCoordinates)
    : imageSourceCoordinates(FALLBACK_BOUNDS);
}

function addOverlays(map: MapLibreMap, heatUrl: string, gfsUrl: string): void {
  // Relieve: DEM gratuito de AWS Terrarium (hillshade siempre + terrain en 3D)
  map.addSource("terrarium", {
    type: "raster-dem",
    tiles: ["https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"],
    tileSize: 256,
    encoding: "terrarium",
    maxzoom: 15,
    attribution: "AWS Terrain Tiles",
  });
  map.addLayer({
    id: "hillshade",
    type: "hillshade",
    source: "terrarium",
    paint: {
      "hillshade-exaggeration": 0.35,
      "hillshade-shadow-color": "#020617",
      "hillshade-highlight-color": "#334155",
      "hillshade-accent-color": "#0f172a",
    },
  });

  // Zona de calor 3 km: canvas 35x70 escalado con suavizado (1 solo quad, sin 2450 polígonos)
  map.addSource("apuc-heat", {
    type: "image",
    url: heatUrl,
    coordinates: imageSourceCoordinates(FALLBACK_BOUNDS),
  });
  map.addLayer({
    id: "apuc-heat-layer",
    type: "raster",
    source: "apuc-heat",
    paint: {
      "raster-opacity": OPACITY_HEAT,
      "raster-resampling": "linear",
      "raster-fade-duration": 0,
    },
  });

  // GFS 27 km: bloques gruesos con bordes visibles (nearest)
  map.addSource("apuc-gfs", {
    type: "image",
    url: gfsUrl,
    coordinates: imageSourceCoordinates(FALLBACK_BOUNDS),
  });
  map.addLayer({
    id: "apuc-gfs-layer",
    type: "raster",
    source: "apuc-gfs",
    layout: { visibility: "none" },
    paint: {
      "raster-opacity": 0.78,
      "raster-resampling": "nearest",
      "raster-fade-duration": 0,
    },
  });

  // Grilla de 3 km: 107 líneas punteadas
  map.addSource("grid-3km", {
    type: "geojson",
    data: toFc(gridLineFeatures(FALLBACK_BOUNDS)),
  });
  map.addLayer({
    id: "grid-3km-layer",
    type: "line",
    source: "grid-3km",
    paint: {
      "line-color": "#e2e8f0",
      "line-width": 1,
      "line-opacity": 0.18,
      "line-dasharray": [2, 3],
    },
  });

  // Hover + celda seleccionada: un único polígono cada uno
  map.addSource("hover-cell", { type: "geojson", data: EMPTY_FC });
  map.addLayer({
    id: "hover-cell-layer",
    type: "line",
    source: "hover-cell",
    paint: {
      "line-color": "#f8fafc",
      "line-width": 1,
      "line-opacity": 0.55,
      "line-dasharray": [2, 2],
    },
  });

  map.addSource("selected-cell", { type: "geojson", data: EMPTY_FC });
  map.addLayer({
    id: "selected-cell-fill",
    type: "fill",
    source: "selected-cell",
    paint: { "fill-color": "#0ea5e9", "fill-opacity": 0.18 },
  });
  map.addLayer({
    id: "selected-cell-line",
    type: "line",
    source: "selected-cell",
    paint: { "line-color": "#22d3ee", "line-width": 2, "line-opacity": 0.95 },
  });
}

export default function MapView({
  meta,
  mapLayer,
  tempSnapshot,
  windSnapshot,
  viewMode,
  showGrid3km,
  compareGfs,
  selected,
  pin,
  onSelectCell,
  onSelectOutside,
}: MapViewProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const heatCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const gfsCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const markersRef = useRef<Marker[]>([]);
  const pinMarkerRef = useRef<Marker | null>(null);
  const metaRef = useRef<GridMetaDTO | null>(meta);
  const selectCellRef = useRef(onSelectCell);
  const selectOutsideRef = useRef(onSelectOutside);
  const lastLocalPickRef = useRef<string | null>(null);
  const [loaded, setLoaded] = useState(false);

  // refs siempre frescos (los handlers del mapa se registran una sola vez)
  useEffect(() => {
    metaRef.current = meta;
    selectCellRef.current = onSelectCell;
    selectOutsideRef.current = onSelectOutside;
  });

  useEffect(() => {
    const el = containerRef.current;
    if (!el || mapRef.current) return;

    const heatCanvas = createMatrixCanvas(COLS, ROWS);
    const gfsCanvas = createMatrixCanvas(5, 8);
    heatCanvasRef.current = heatCanvas;
    gfsCanvasRef.current = gfsCanvas;

    const map = new MapLibreMap({
      container: el,
      style: BASE_STYLE,
      center: CENTER,
      zoom: ZOOM,
      pitch: PITCH_3D,
      bearing: BEARING_3D,
      minZoom: 6,
      maxZoom: 15,
      maxPitch: 70,
      maxBounds: PERU_MAX_BOUNDS,
      attributionControl: false,
      renderWorldCopies: false,
    });
    mapRef.current = map;

    map.addControl(new AttributionControl({ compact: true }), "bottom-left");
    map.addControl(new NavigationControl({ visualizePitch: true }), "bottom-left");

    map.on("load", () => {
      addOverlays(map, heatCanvas.toDataURL("image/png"), gfsCanvas.toDataURL("image/png"));
      setLoaded(true);
    });

    map.on("error", (e) => {
      // Un tile caído (p. ej. sin internet) no debe romper la demo
      const msg = (e as unknown as { error?: Error }).error?.message;
      if (msg && import.meta.env.DEV) console.debug("[maplibre]", msg);
    });

    map.on("click", (e) => {
      const bounds = metaRef.current?.bounds;
      const lat = e.lngLat.lat;
      const lon = e.lngLat.lng;
      lastLocalPickRef.current = `${lat.toFixed(3)},${lon.toFixed(3)}`;
      if (bounds) {
        const cell = latLonToCell(bounds, lat, lon);
        if (cell) {
          selectCellRef.current(cell, { lat, lon });
          return;
        }
      }
      selectOutsideRef.current({ lat, lon });
    });

    map.on("mousemove", (e) => {
      const bounds = metaRef.current?.bounds;
      const source = map.getSource<GeoJSONSource>("hover-cell");
      if (!bounds || !source) return;
      const cell = latLonToCell(bounds, e.lngLat.lat, e.lngLat.lng);
      if (cell) {
        source.setData(toFc(cellPolygonFeature(bounds, cell.row, cell.col)));
        map.getCanvas().style.cursor = "pointer";
      } else {
        source.setData(EMPTY_FC);
        map.getCanvas().style.cursor = "";
      }
    });

    map.on("mouseout", () => {
      map.getSource<GeoJSONSource>("hover-cell")?.setData(EMPTY_FC);
      map.getCanvas().style.cursor = "";
    });

    return () => {
      markersRef.current.forEach((m) => m.remove());
      markersRef.current = [];
      pinMarkerRef.current?.remove();
      pinMarkerRef.current = null;
      map.remove();
      mapRef.current = null;
      heatCanvasRef.current = null;
      gfsCanvasRef.current = null;
      setLoaded(false);
    };
  }, []);

  // Meta → bounds de fuentes, grilla 3 km y landmarks
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded || !meta) return;
    const coords = imageSourceCoordinates(meta.bounds);
    map.getSource<ImageSource>("apuc-heat")?.setCoordinates(coords);
    map.getSource<ImageSource>("apuc-gfs")?.setCoordinates(coords);
    map
      .getSource<GeoJSONSource>("grid-3km")
      ?.setData(toFc(gridLineFeatures(meta.bounds, meta.rows, meta.cols)));

    markersRef.current.forEach((m) => m.remove());
    markersRef.current = meta.landmarks.map((lm) => {
      const el = document.createElement("button");
      el.type = "button";
      el.className = "apu-marker";
      el.title = `${lm.name} · ${lm.elevation_m} msnm`;
      el.setAttribute("aria-label", `Seleccionar ${lm.name}`);
      const dot = document.createElement("span");
      dot.className = "apu-marker-dot";
      const label = document.createElement("span");
      label.className = "apu-marker-label";
      label.textContent = lm.name;
      el.append(dot, label);
      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const cell = { row: lm.row, col: lm.col };
        lastLocalPickRef.current = `${lm.lat.toFixed(3)},${lm.lon.toFixed(3)}`;
        selectCellRef.current(cell, { lat: lm.lat, lon: lm.lon });
      });
      return new Marker({ element: el, anchor: "top" }).setLngLat([lm.lon, lm.lat]).addTo(map);
    });
  }, [loaded, meta]);

  // Animación de calibración / timelapse suave sobre el mapa mientras llega el primer snapshot real
  useEffect(() => {
    const map = mapRef.current;
    const heat = heatCanvasRef.current;
    if (!map || !loaded || tempSnapshot || !heat) return;

    const scale = LAYER_SCALES.temp;
    const range: [number, number] = [-6, 24];
    let frame = 0;

    const tick = () => {
      const phase = frame * 0.22;
      const scanRow = (frame * 2.4) % ROWS;
      const values: number[][] = new Array(ROWS);
      for (let r = 0; r < ROWS; r++) {
        const row = new Array<number>(COLS);
        const scanDist = Math.abs(r - scanRow);
        const scanBoost = scanDist < 4 ? (1 - scanDist / 4) * 5.5 : 0;
        for (let c = 0; c < COLS; c++) {
          const x = c / (COLS - 1);
          const y = r / (ROWS - 1);
          // Gradiente andino (costa cálida oeste -> nevados fríos centro-este) + onda timelapse diurna
          const base = 20 - 19 * x - 3 * Math.sin(y * Math.PI);
          const wave = 5.5 * Math.sin(phase + y * 3.2 - x * 2.4);
          row[c] = base + wave + scanBoost;
        }
        values[r] = row;
      }
      renderMatrixToCanvas(heat, values, range, scale, { smooth: true });
      drawToImage(map, "apuc-heat", heat);
      frame += 1;
    };

    tick();
    const id = window.setInterval(tick, 140);
    return () => {
      window.clearInterval(id);
    };
  }, [loaded, tempSnapshot]);

  // Snapshot activo → canvas de calor (mezcla Temp.+Viento o capa individual)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded || !tempSnapshot) return;
    const scaleKey = mapLayer === "temp_wind" ? "temp" : mapLayer;
    const scale = LAYER_SCALES[scaleKey];
    const range: [number, number] = [tempSnapshot.min_val, tempSnapshot.max_val];

    const heat = heatCanvasRef.current;
    if (heat && tempSnapshot.values.length > 0 && tempSnapshot.values[0].length > 0) {
      if (mapLayer === "temp_wind") {
        const windVals =
          windSnapshot && windSnapshot.values.length === tempSnapshot.values.length
            ? windSnapshot.values
            : null;
        renderTempWindToCanvas(heat, tempSnapshot.values, windVals, range, scale, { smooth: true });
      } else {
        renderMatrixToCanvas(heat, tempSnapshot.values, range, scale, { smooth: true });
      }
      drawToImage(map, "apuc-heat", heat);
    }

    const gfs = gfsCanvasRef.current;
    const coarse = tempSnapshot.gfs_coarse_values;
    if (gfs && coarse?.length > 0 && coarse[0].length > 0) {
      renderMatrixToCanvas(gfs, coarse, range, scale, { smooth: false });
      map
        .getSource<ImageSource>("apuc-gfs")
        ?.setCoordinates(imageSourceCoordinates(tempSnapshot.gfs_coarse_bounds));
      drawToImage(map, "apuc-gfs", gfs);
    }
  }, [loaded, mapLayer, tempSnapshot, windSnapshot]);

  // Capa activa: la opacidad de la leyenda se mantiene en el canvas (0.58)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    if (map.getLayer("apuc-heat-layer")) {
      map.setPaintProperty(
        "apuc-heat-layer",
        "raster-opacity",
        compareGfs ? OPACITY_HEAT_COMPARE : OPACITY_HEAT,
      );
    }
    if (map.getLayer("apuc-gfs-layer")) {
      map.setLayoutProperty(
        "apuc-gfs-layer",
        "visibility",
        compareGfs ? "visible" : "none",
      );
    }
  }, [loaded, compareGfs]);

  // Grilla punteada de 3 km
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded || !map.getLayer("grid-3km-layer")) return;
    map.setLayoutProperty(
      "grid-3km-layer",
      "visibility",
      showGrid3km ? "visible" : "none",
    );
  }, [loaded, showGrid3km]);

  // 2D / 3D
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    map.setTerrain(
      viewMode === "3d" ? { source: "terrarium", exaggeration: 1.4 } : null,
    );
    map.easeTo({
      pitch: viewMode === "3d" ? PITCH_3D : 0,
      bearing: viewMode === "3d" ? BEARING_3D : 0,
      duration: 700,
      essential: true,
    });
  }, [loaded, viewMode]);

  // Celda seleccionada (dibujada en grilla 3 km)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    const source = map.getSource<GeoJSONSource>("selected-cell");
    if (!source) return;
    const bounds = meta?.bounds;
    if (!selected || !bounds) {
      source.setData(EMPTY_FC);
      return;
    }
    source.setData(toFc(cellPolygonFeature(bounds, selected.row, selected.col)));
  }, [loaded, meta, selected]);

  // Pin de ubicación del usuario / punto activo (dentro o fuera del dominio 3 km)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loaded) return;
    pinMarkerRef.current?.remove();
    pinMarkerRef.current = null;
    if (!pin) return;

    const el = document.createElement("div");
    el.className = "relative flex items-center justify-center pointer-events-none";
    const ring = document.createElement("span");
    ring.className = pin.inDomain
      ? "absolute h-7 w-7 rounded-full bg-cyan-400/35 animate-ping"
      : "absolute h-7 w-7 rounded-full bg-amber-400/35 animate-ping";
    const dot = document.createElement("span");
    dot.className = pin.inDomain
      ? "relative h-3.5 w-3.5 rounded-full bg-cyan-300 border-2 border-white shadow-lg"
      : "relative h-3.5 w-3.5 rounded-full bg-amber-400 border-2 border-white shadow-lg";
    el.append(ring, dot);

    pinMarkerRef.current = new Marker({ element: el, anchor: "center" })
      .setLngLat([pin.lon, pin.lat])
      .addTo(map);

    const key = `${pin.lat.toFixed(3)},${pin.lon.toFixed(3)}`;
    if (lastLocalPickRef.current === key) return;
    lastLocalPickRef.current = key;

    const targetLat = selected && meta?.bounds ? cellCenter(meta.bounds, selected.row, selected.col).lat : pin.lat;
    const targetLon = selected && meta?.bounds ? cellCenter(meta.bounds, selected.row, selected.col).lon : pin.lon;
    map.flyTo({
      center: [targetLon, targetLat],
      zoom: pin.inDomain ? Math.max(map.getZoom(), 9.6) : 8.5,
      duration: 1100,
      essential: true,
    });
  }, [loaded, meta, pin, selected]);

  return <div ref={containerRef} className="absolute inset-0 h-full w-full" />;
}
