export interface GpsBreadcrumb {
  id?: number;
  session_id: string;
  lat: number;
  lon: number;
  altitude_m: number | null;
  accuracy_m: number | null;
  timestamp: string;
}

const DB_NAME = "alpine_explorer_gps";
const STORE_NAME = "breadcrumbs";
const DB_VERSION = 1;

let memoryFallback: GpsBreadcrumb[] = [];

function openGpsDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof window === "undefined" || !("indexedDB" in window)) {
      reject(new Error("IndexedDB unavailable"));
      return;
    }
    const req = window.indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, {
          keyPath: "id",
          autoIncrement: true,
        });
        store.createIndex("session_id", "session_id", { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error("IndexedDB open failed"));
  });
}

export async function saveBreadcrumb(point: GpsBreadcrumb): Promise<GpsBreadcrumb> {
  try {
    const db = await openGpsDb();
    return await new Promise<GpsBreadcrumb>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const store = tx.objectStore(STORE_NAME);
      const req = store.add(point);
      req.onsuccess = () => {
        resolve({ ...point, id: Number(req.result) });
      };
      req.onerror = () => reject(req.error);
      tx.oncomplete = () => db.close();
    });
  } catch {
    const saved = { ...point, id: memoryFallback.length + 1 };
    memoryFallback.push(saved);
    return saved;
  }
}

export async function loadBreadcrumbs(): Promise<GpsBreadcrumb[]> {
  try {
    const db = await openGpsDb();
    return await new Promise<GpsBreadcrumb[]>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const store = tx.objectStore(STORE_NAME);
      const req = store.getAll();
      req.onsuccess = () => resolve((req.result as GpsBreadcrumb[]) || []);
      req.onerror = () => reject(req.error);
      tx.oncomplete = () => db.close();
    });
  } catch {
    return [...memoryFallback];
  }
}

export async function clearBreadcrumbs(): Promise<void> {
  memoryFallback = [];
  try {
    const db = await openGpsDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const req = tx.objectStore(STORE_NAME).clear();
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
      tx.oncomplete = () => db.close();
    });
  } catch {
    // memoryFallback already cleared
  }
}

export function toGeoJsonLineString(points: GpsBreadcrumb[]): GeoJSON.FeatureCollection {
  if (points.length < 2) {
    return {
      type: "FeatureCollection",
      features: points.map((p) => ({
        type: "Feature",
        properties: { timestamp: p.timestamp, session_id: p.session_id },
        geometry: { type: "Point", coordinates: [p.lon, p.lat] },
      })),
    };
  }

  return {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: {
          name: "Recorded Track",
          point_count: points.length,
        },
        geometry: {
          type: "LineString",
          coordinates: points.map((p) => [p.lon, p.lat]),
        },
      },
    ],
  };
}

function escapeXml(raw: string): string {
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

export function serializeGpx11(
  points: GpsBreadcrumb[],
  trackName = "Alpine Explorer Track"
): string {
  const safeName = escapeXml(trackName);
  const trkpts = points
    .map((p) => {
      const eleTag =
        p.altitude_m !== null && Number.isFinite(p.altitude_m)
          ? `<ele>${p.altitude_m.toFixed(1)}</ele>`
          : "";
      return `      <trkpt lat="${p.lat.toFixed(6)}" lon="${p.lon.toFixed(6)}">${eleTag}<time>${escapeXml(p.timestamp)}</time></trkpt>`;
    })
    .join("\n");

  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<gpx version="1.1" creator="Alpine Explorer 2.0" xmlns="http://www.topografix.com/GPX/1/1">',
    "  <trk>",
    `    <name>${safeName}</name>`,
    "    <trkseg>",
    trkpts,
    "    </trkseg>",
    "  </trk>",
    "</gpx>",
  ].join("\n");
}
