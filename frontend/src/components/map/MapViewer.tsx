"use client";

import React, { useEffect, useRef, useState } from "react";
import maplibregl from "maplibre-gl";
import { AlertTriangle, Layers, MapPin } from "lucide-react";
import { API_BASE } from "@/lib/api";
import { toGeoJsonLineString } from "@/lib/offline_gps";
import {
  usePlanetScopeMetadataQuery,
  useStudyRegionsQuery,
  useTileMetadataQuery,
} from "@/lib/queries";
import { useAlpineStore, type BasemapStyle } from "@/lib/store";

const BASEMAP_SOURCES: Record<
  BasemapStyle,
  { label: string; tiles: string[]; attribution: string }
> = {
  satellite: {
    label: "Satellite",
    tiles: [
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    ],
    attribution: "Esri, Maxar, Earthstar Geographics",
  },
  streets: {
    label: "Streets",
    tiles: [
      "https://a.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png",
    ],
    attribution: "© OpenStreetMap contributors © CARTO",
  },
  terrain: {
    label: "Terrain",
    tiles: ["https://tile.opentopomap.org/{z}/{x}/{y}.png"],
    attribution: "© OpenTopoMap (CC-BY-SA)",
  },
};

function toBboxGeoJson(
  bounds: [number, number, number, number] | null | undefined
): GeoJSON.FeatureCollection {
  if (!bounds || bounds.length !== 4) {
    return { type: "FeatureCollection", features: [] };
  }
  const [west, south, east, north] = bounds;
  return {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: { role: "analyzed_aoi" },
        geometry: {
          type: "Polygon",
          coordinates: [
            [
              [west, south],
              [east, south],
              [east, north],
              [west, north],
              [west, south],
            ],
          ],
        },
      },
    ],
  };
}

export default function MapViewer() {
  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const [mapLoaded, setMapLoaded] = useState(false);

  const studyRegionId = useAlpineStore((s) => s.studyRegionId);
  const selectedSceneId = useAlpineStore((s) => s.selectedSceneId);
  const activeResultKey = useAlpineStore((s) => s.activeResultKey);
  const activeAoiBounds = useAlpineStore((s) => s.activeAoiBounds);
  const basemap = useAlpineStore((s) => s.basemap);
  const tileOpacity = useAlpineStore((s) => s.tileOpacity);
  const showPlanetScope = useAlpineStore((s) => s.showPlanetScope);
  const showUdm2 = useAlpineStore((s) => s.showUdm2);
  const showClassified = useAlpineStore((s) => s.showClassified);
  const showUncertainty = useAlpineStore((s) => s.showUncertainty);
  const showVectors = useAlpineStore((s) => s.showVectors);
  const gpsPoints = useAlpineStore((s) => s.gpsPoints);

  const setBasemap = useAlpineStore((s) => s.setBasemap);
  const setTileOpacity = useAlpineStore((s) => s.setTileOpacity);
  const togglePlanetScope = useAlpineStore((s) => s.togglePlanetScope);
  const toggleUdm2 = useAlpineStore((s) => s.toggleUdm2);
  const toggleClassified = useAlpineStore((s) => s.toggleClassified);
  const toggleUncertainty = useAlpineStore((s) => s.toggleUncertainty);
  const toggleVectors = useAlpineStore((s) => s.toggleVectors);

  const { data: studyRegions } = useStudyRegionsQuery();
  const { data: tileMeta } = useTileMetadataQuery(studyRegionId, activeResultKey);

  const activeRegion = studyRegions?.find((r) => r.region_id === studyRegionId);
  const effectiveSceneId =
    selectedSceneId || activeRegion?.scenes[0]?.scene_id || "manali_jun26";
  const activeScene = activeRegion?.scenes.find(
    (sc) => sc.scene_id === effectiveSceneId
  );

  const { data: psMeta } = usePlanetScopeMetadataQuery(
    studyRegionId,
    effectiveSceneId
  );

  const targetBbox =
    activeScene?.bbox_wgs84 ||
    activeRegion?.bbox_wgs84 || [77.0056, 32.1002, 77.4009, 32.4227];
  const centerCoords: [number, number] = activeRegion
    ? [activeRegion.center.lon, activeRegion.center.lat]
    : [77.203, 32.261];

  const planetScopeAvailable = Boolean(psMeta?.imagery_available ?? true);
  const udm2Available = Boolean(psMeta?.has_udm2);
  const classifiedAvailable = Boolean(tileMeta?.tiles_available);
  const uncertaintyAvailable = Boolean(tileMeta?.uncertainty_available);

  useEffect(() => {
    const container = mapContainerRef.current;
    if (!container) return;

    const initialStyle: maplibregl.StyleSpecification = {
      version: 8,
      sources: {
        "basemap-satellite": {
          type: "raster",
          tiles: BASEMAP_SOURCES.satellite.tiles,
          tileSize: 256,
          attribution: BASEMAP_SOURCES.satellite.attribution,
        },
        "basemap-streets": {
          type: "raster",
          tiles: BASEMAP_SOURCES.streets.tiles,
          tileSize: 256,
          attribution: BASEMAP_SOURCES.streets.attribution,
        },
        "basemap-terrain": {
          type: "raster",
          tiles: BASEMAP_SOURCES.terrain.tiles,
          tileSize: 256,
          attribution: BASEMAP_SOURCES.terrain.attribution,
        },
      },
      layers: [
        {
          id: "basemap-satellite-layer",
          type: "raster",
          source: "basemap-satellite",
          layout: { visibility: basemap === "satellite" ? "visible" : "none" },
        },
        {
          id: "basemap-streets-layer",
          type: "raster",
          source: "basemap-streets",
          layout: { visibility: basemap === "streets" ? "visible" : "none" },
        },
        {
          id: "basemap-terrain-layer",
          type: "raster",
          source: "basemap-terrain",
          layout: { visibility: basemap === "terrain" ? "visible" : "none" },
        },
      ],
    };

    const map = new maplibregl.Map({
      container,
      style: initialStyle,
      bounds: [
        [targetBbox[0], targetBbox[1]],
        [targetBbox[2], targetBbox[3]],
      ],
      fitBoundsOptions: { padding: 36 },
    });

    map.addControl(new maplibregl.NavigationControl(), "top-left");

    map.on("load", () => {
      // 1. PlanetScope RGB Observation Layer
      map.addSource("planetscope-rgb", {
        type: "raster",
        tiles: [
          `${API_BASE}/tiles/planetscope/${encodeURIComponent(studyRegionId)}/${encodeURIComponent(effectiveSceneId)}/{z}/{x}/{y}.png`,
        ],
        tileSize: 256,
        minzoom: 10,
        maxzoom: 16,
      });
      map.addLayer({
        id: "planetscope-rgb-layer",
        type: "raster",
        source: "planetscope-rgb",
        paint: { "raster-opacity": 0.95, "raster-fade-duration": 200 },
        layout: { visibility: showPlanetScope ? "visible" : "none" },
      });

      // 2. Optional UDM2 Quality-Mask Layer
      map.addSource("udm2-mask", {
        type: "raster",
        tiles: [
          `${API_BASE}/tiles/udm2/${encodeURIComponent(studyRegionId)}/${encodeURIComponent(effectiveSceneId)}/{z}/{x}/{y}.png`,
        ],
        tileSize: 256,
        minzoom: 10,
        maxzoom: 16,
      });
      map.addLayer({
        id: "udm2-mask-layer",
        type: "raster",
        source: "udm2-mask",
        paint: { "raster-opacity": 0.7 },
        layout: { visibility: udm2Available && showUdm2 ? "visible" : "none" },
      });

      // 3. Classified Terrain Overlay
      const rqs = activeResultKey ? `?result_key=${encodeURIComponent(activeResultKey)}` : "";
      map.addSource("classified-terrain", {
        type: "raster",
        tiles: [
          `${API_BASE}/tiles/classified/${encodeURIComponent(studyRegionId)}/{z}/{x}/{y}.png${rqs}`,
        ],
        tileSize: 256,
        minzoom: 11,
        maxzoom: 14,
      });
      map.addLayer({
        id: "classified-terrain-layer",
        type: "raster",
        source: "classified-terrain",
        paint: { "raster-opacity": tileOpacity, "raster-fade-duration": 250 },
        layout: {
          visibility: classifiedAvailable && showClassified ? "visible" : "none",
        },
      });

      // 4. Vector Snow Contours
      map.addSource("snow-contours", {
        type: "geojson",
        data: `${API_BASE}/tiles/vectors/${encodeURIComponent(studyRegionId)}/snow_contours.geojson`,
      });
      map.addLayer({
        id: "snow-contours-fill",
        type: "fill",
        source: "snow-contours",
        paint: { "fill-color": "#38bdf8", "fill-opacity": 0.22 },
        layout: {
          visibility: classifiedAvailable && showVectors ? "visible" : "none",
        },
      });
      map.addLayer({
        id: "snow-contours-line",
        type: "line",
        source: "snow-contours",
        paint: { "line-color": "#38bdf8", "line-width": 1.5 },
        layout: {
          visibility: classifiedAvailable && showVectors ? "visible" : "none",
        },
      });

      // 5. Analyzed AOI Boundary Box
      map.addSource("analyzed-aoi-boundary", {
        type: "geojson",
        data: toBboxGeoJson(activeAoiBounds),
      });
      map.addLayer({
        id: "analyzed-aoi-fill",
        type: "fill",
        source: "analyzed-aoi-boundary",
        paint: { "fill-color": "#f59e0b", "fill-opacity": 0.06 },
      });
      map.addLayer({
        id: "analyzed-aoi-outline",
        type: "line",
        source: "analyzed-aoi-boundary",
        paint: {
          "line-color": "#f59e0b",
          "line-width": 2.5,
          "line-dasharray": [3, 2],
        },
      });

      // 6. Offline GPS Breadcrumb & Return Track Layer
      map.addSource("gps-track", {
        type: "geojson",
        data: toGeoJsonLineString(gpsPoints),
      });
      map.addLayer({
        id: "gps-track-line",
        type: "line",
        source: "gps-track",
        paint: {
          "line-color": "#f59e0b",
          "line-width": 3,
          "line-dasharray": [2, 1],
        },
      });

      setMapLoaded(true);
    });

    mapRef.current = map;

    const observer = new ResizeObserver(() => {
      map.resize();
    });
    observer.observe(container);

    return () => {
      observer.disconnect();
      setMapLoaded(false);
      map.remove();
      mapRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Basemap switcher
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapLoaded) return;
    (["satellite", "streets", "terrain"] as BasemapStyle[]).forEach((style) => {
      const layerId = `basemap-${style}-layer`;
      if (map.getLayer(layerId)) {
        map.setLayoutProperty(
          layerId,
          "visibility",
          basemap === style ? "visible" : "none"
        );
      }
    });
  }, [basemap, mapLoaded]);

  // Overlay opacity & visibility
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapLoaded) return;

    if (map.getLayer("planetscope-rgb-layer")) {
      map.setLayoutProperty(
        "planetscope-rgb-layer",
        "visibility",
        planetScopeAvailable && showPlanetScope ? "visible" : "none"
      );
    }

    if (map.getLayer("udm2-mask-layer")) {
      map.setLayoutProperty(
        "udm2-mask-layer",
        "visibility",
        udm2Available && showUdm2 ? "visible" : "none"
      );
    }

    if (map.getLayer("classified-terrain-layer")) {
      map.setPaintProperty(
        "classified-terrain-layer",
        "raster-opacity",
        tileOpacity
      );
      map.setLayoutProperty(
        "classified-terrain-layer",
        "visibility",
        classifiedAvailable && showClassified ? "visible" : "none"
      );
    }

    const vectorVis = classifiedAvailable && showVectors ? "visible" : "none";
    if (map.getLayer("snow-contours-fill")) {
      map.setLayoutProperty("snow-contours-fill", "visibility", vectorVis);
    }
    if (map.getLayer("snow-contours-line")) {
      map.setLayoutProperty("snow-contours-line", "visibility", vectorVis);
    }
  }, [
    tileOpacity,
    showPlanetScope,
    showUdm2,
    showClassified,
    showVectors,
    planetScopeAvailable,
    udm2Available,
    classifiedAvailable,
    mapLoaded,
  ]);

  // Fit map bounds & update sources when study region or scene changes
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapLoaded) return;

    const psSrc = map.getSource("planetscope-rgb") as
      | maplibregl.RasterTileSource
      | undefined;
    if (psSrc && typeof psSrc.setTiles === "function") {
      psSrc.setTiles([
        `${API_BASE}/tiles/planetscope/${encodeURIComponent(studyRegionId)}/${encodeURIComponent(effectiveSceneId)}/{z}/{x}/{y}.png`,
      ]);
    }

    const udmSrc = map.getSource("udm2-mask") as
      | maplibregl.RasterTileSource
      | undefined;
    if (udmSrc && typeof udmSrc.setTiles === "function") {
      udmSrc.setTiles([
        `${API_BASE}/tiles/udm2/${encodeURIComponent(studyRegionId)}/${encodeURIComponent(effectiveSceneId)}/{z}/{x}/{y}.png`,
      ]);
    }

    const rasterSrc = map.getSource("classified-terrain") as
      | maplibregl.RasterTileSource
      | undefined;
    const rqs = activeResultKey ? `?result_key=${encodeURIComponent(activeResultKey)}` : "";
    if (rasterSrc && typeof rasterSrc.setTiles === "function") {
      rasterSrc.setTiles([
        `${API_BASE}/tiles/classified/${encodeURIComponent(studyRegionId)}/{z}/{x}/{y}.png${rqs}`,
      ]);
    }

    const vectorSrc = map.getSource("snow-contours") as
      | maplibregl.GeoJSONSource
      | undefined;
    if (vectorSrc && typeof vectorSrc.setData === "function") {
      vectorSrc.setData(
        `${API_BASE}/tiles/vectors/${encodeURIComponent(studyRegionId)}/snow_contours.geojson${rqs}`
      );
    }

    map.fitBounds(
      [
        [targetBbox[0], targetBbox[1]],
        [targetBbox[2], targetBbox[3]],
      ],
      { padding: 36, duration: 900 }
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [studyRegionId, effectiveSceneId, activeResultKey, mapLoaded]);

  // Update GPS track polyline reactively
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapLoaded) return;
    const gpsSrc = map.getSource("gps-track") as maplibregl.GeoJSONSource | undefined;
    if (gpsSrc && typeof gpsSrc.setData === "function") {
      gpsSrc.setData(toGeoJsonLineString(gpsPoints));
    }
  }, [gpsPoints, mapLoaded]);

  // Update Analyzed AOI bounding box reactively
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapLoaded) return;
    const aoiSrc = map.getSource("analyzed-aoi-boundary") as
      | maplibregl.GeoJSONSource
      | undefined;
    if (aoiSrc && typeof aoiSrc.setData === "function") {
      aoiSrc.setData(toBboxGeoJson(activeAoiBounds));
    }
  }, [activeAoiBounds, mapLoaded]);

  const paletteEntries = tileMeta ? Object.values(tileMeta.color_palette) : [];

  return (
    <div className="relative w-full h-[400px] sm:h-[480px] lg:h-[540px] rounded-xl overflow-hidden border border-slate-700/50 bg-slate-950">
      <div ref={mapContainerRef} className="w-full h-full" />

      {/* Basemap Switcher */}
      <div
        role="group"
        aria-label="Basemap provider"
        className="absolute top-3 left-14 z-10 inline-flex rounded-lg bg-slate-950/85 backdrop-blur-md border border-slate-700/70 p-0.5 shadow-lg"
      >
        {(["satellite", "streets", "terrain"] as BasemapStyle[]).map((b) => (
          <button
            key={b}
            type="button"
            onClick={() => setBasemap(b)}
            className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${
              basemap === b
                ? "bg-sky-500/25 text-sky-200 border border-sky-400/40"
                : "text-slate-300 hover:text-white"
            }`}
          >
            {BASEMAP_SOURCES[b].label}
          </button>
        ))}
      </div>

      {/* Explicit Model Overlay Unavailable Notice */}
      {tileMeta && !classifiedAvailable && (
        <div
          role="status"
          className="absolute bottom-14 left-3 right-3 sm:right-auto sm:max-w-md z-10 flex items-start gap-2 rounded-lg bg-slate-950/90 border border-amber-500/40 backdrop-blur-md px-3 py-2 text-xs text-amber-200 shadow-lg"
        >
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <p className="font-medium text-amber-100">
              Model Classification & Uncertainty Overlays Unavailable
            </p>
            <p className="text-[11px] text-slate-300">
              PlanetScope RGB imagery is streamed from the Phase 1 registry;
              pre-rendered model classification tiles are not generated for{" "}
              <span className="font-mono text-amber-200">{studyRegionId}</span>.
            </p>
          </div>
        </div>
      )}

      {/* Layer Controls */}
      <div className="absolute top-3 right-3 z-10 w-64 rounded-xl bg-slate-950/85 backdrop-blur-md border border-slate-700/70 p-3 shadow-xl space-y-2.5">
        <div className="flex items-center justify-between text-xs text-slate-200">
          <span className="flex items-center gap-1.5 font-semibold">
            <Layers className="w-3.5 h-3.5 text-sky-400" />
            Map Layers
          </span>
          <span className="font-mono text-[11px] text-slate-400">
            {classifiedAvailable ? `${Math.round(tileOpacity * 100)}%` : "N/A"}
          </span>
        </div>

        <label className="block">
          <span className="sr-only">Model overlay opacity</span>
          <input
            type="range"
            min={0}
            max={100}
            disabled={!classifiedAvailable}
            value={Math.round(tileOpacity * 100)}
            onChange={(e) => setTileOpacity(Number(e.target.value) / 100)}
            className="w-full accent-sky-400 cursor-pointer h-1.5 bg-slate-800 rounded-lg disabled:opacity-40 disabled:cursor-not-allowed"
          />
        </label>

        <div className="space-y-1.5">
          <button
            type="button"
            disabled={!planetScopeAvailable}
            onClick={togglePlanetScope}
            className="w-full text-xs px-2.5 py-1.5 rounded-lg border border-slate-700/70 bg-slate-900/80 text-slate-200 flex items-center justify-between disabled:opacity-45 disabled:cursor-not-allowed"
          >
            <span>PlanetScope RGB</span>
            <span className="font-mono text-[10px]">
              {!planetScopeAvailable ? "UNAVAILABLE" : showPlanetScope ? "ON" : "OFF"}
            </span>
          </button>

          <button
            type="button"
            disabled={!udm2Available}
            title="Quality-Mask Indicator (UDM2), not human-verified ground truth"
            onClick={toggleUdm2}
            className="w-full text-xs px-2.5 py-1.5 rounded-lg border border-slate-700/70 bg-slate-900/80 text-slate-200 flex items-center justify-between disabled:opacity-45 disabled:cursor-not-allowed"
          >
            <span>UDM2 Quality Mask</span>
            <span className="font-mono text-[10px]">
              {!udm2Available ? "NO MASK" : showUdm2 ? "ON" : "OFF"}
            </span>
          </button>

          <button
            type="button"
            disabled={!classifiedAvailable}
            onClick={toggleClassified}
            className="w-full text-xs px-2.5 py-1.5 rounded-lg border border-slate-700/70 bg-slate-900/80 text-slate-200 flex items-center justify-between disabled:opacity-45 disabled:cursor-not-allowed"
          >
            <span>Classified Terrain</span>
            <span className="font-mono text-[10px]">
              {!classifiedAvailable ? "UNAVAILABLE" : showClassified ? "ON" : "OFF"}
            </span>
          </button>

          <button
            type="button"
            disabled={!uncertaintyAvailable}
            onClick={toggleUncertainty}
            className="w-full text-xs px-2.5 py-1.5 rounded-lg border border-slate-700/70 bg-slate-900/80 text-slate-200 flex items-center justify-between disabled:opacity-45 disabled:cursor-not-allowed"
          >
            <span>Entropy Uncertainty</span>
            <span className="font-mono text-[10px]">
              {!uncertaintyAvailable ? "UNAVAILABLE" : showUncertainty ? "ON" : "OFF"}
            </span>
          </button>

          <button
            type="button"
            disabled={!classifiedAvailable}
            onClick={toggleVectors}
            className="w-full text-xs px-2.5 py-1.5 rounded-lg border border-slate-700/70 bg-slate-900/80 text-slate-200 flex items-center justify-between disabled:opacity-45 disabled:cursor-not-allowed"
          >
            <span>Snow Contours</span>
            <span className="font-mono text-[10px]">
              {!classifiedAvailable ? "UNAVAILABLE" : showVectors ? "ON" : "OFF"}
            </span>
          </button>
        </div>

        {paletteEntries.length > 0 && (
          <div className="pt-2 border-t border-slate-800 grid grid-cols-2 gap-1">
            {paletteEntries.map((entry) => (
              <div
                key={entry.label}
                className="flex items-center gap-1.5 text-[10px] text-slate-300"
              >
                <span
                  className="w-2.5 h-2.5 rounded-sm shrink-0 border border-white/20"
                  style={{ backgroundColor: entry.hex }}
                />
                <span className="truncate capitalize">
                  {entry.label
                    .replace("light_haze", "light haze")
                    .replace("heavy_haze", "heavy haze")
                    .replace(/_/g, "/")}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Scene & PlanetScope Provenance Badge */}
      <div className="absolute bottom-3 left-3 right-3 sm:right-auto z-10 flex flex-wrap items-center gap-2 rounded-lg bg-slate-950/85 backdrop-blur-md border border-slate-700/70 px-2.5 py-1.5 text-[11px] text-slate-300">
        <MapPin className="w-3.5 h-3.5 text-sky-400" />
        <span className="font-semibold text-slate-100">
          {activeRegion?.name || studyRegionId}
        </span>
        {psMeta && (
          <span className="font-mono text-sky-300">
            {psMeta.scene_id} · {psMeta.acquisition_date} · {psMeta.bands}b ·{" "}
            {psMeta.resolution_m}m
          </span>
        )}
        <span className="font-mono text-slate-400">
          {centerCoords[1].toFixed(4)}°N, {centerCoords[0].toFixed(4)}°E
        </span>
        {activeAoiBounds && (
          <span className="font-mono text-amber-300 border-l border-slate-700 pl-2">
            Analyzed AOI: {activeAoiBounds[1].toFixed(3)}°–{activeAoiBounds[3].toFixed(3)}°N,{" "}
            {activeAoiBounds[0].toFixed(3)}°–{activeAoiBounds[2].toFixed(3)}°E
          </span>
        )}
      </div>
    </div>
  );
}
