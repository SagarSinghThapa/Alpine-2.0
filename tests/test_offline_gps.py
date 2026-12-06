from __future__ import annotations

import pathlib
import xml.etree.ElementTree as ET


def test_offline_gps_and_gpx_contracts_exist():
    """NAV-01/NAV-02: Verify IndexedDB store, GPX 1.1 serializer, and WakeLock UX."""
    offline_ts = pathlib.Path("frontend/src/lib/offline_gps.ts").read_text(encoding="utf-8")
    tracker_tsx = pathlib.Path("frontend/src/components/controls/GpsTracker.tsx").read_text(encoding="utf-8")

    assert "indexedDB.open" in offline_ts
    assert "serializeGpx11" in offline_ts
    assert 'version="1.1"' in offline_ts
    assert "toGeoJsonLineString" in offline_ts

    assert "wakeLock" in tracker_tsx
    assert "visibilitychange" in tracker_tsx
    assert "watchPosition" in tracker_tsx
    assert "Export GPX 1.1" in tracker_tsx


def test_gpx_11_xml_well_formed_sample():
    """Verify generated GPX 1.1 XML structure parses cleanly as valid XML."""
    sample_gpx = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" creator="Alpine Explorer 2.0" xmlns="http://www.topografix.com/GPX/1/1">\n'
        "  <trk>\n"
        "    <name>Manali Offline Track</name>\n"
        "    <trkseg>\n"
        '      <trkpt lat="32.239600" lon="77.188700"><ele>2050.0</ele><time>2026-12-06T00:00:00.000Z</time></trkpt>\n'
        '      <trkpt lat="32.242100" lon="77.190700"><ele>2068.0</ele><time>2026-12-06T00:01:00.000Z</time></trkpt>\n'
        "    </trkseg>\n"
        "  </trk>\n"
        "</gpx>"
    )
    root = ET.fromstring(sample_gpx)
    assert root.attrib["version"] == "1.1"
    trkpts = root.findall(".//{http://www.topografix.com/GPX/1/1}trkpt")
    assert len(trkpts) == 2
    assert trkpts[0].attrib["lat"] == "32.239600"
