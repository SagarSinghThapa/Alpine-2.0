"""
Model Failure Analysis — Diagnoses where the Swin-T classifier breaks
======================================================================

Runs your existing model on all available .tif files, compares Swin-T output
against pixel-level analysis and baseline expectations, then generates a
structured failure report showing exactly which classes, months, and stations
the model struggles with.

Usage:
    python failure_analysis.py                    # Analyze all available data
    python failure_analysis.py --station Manali   # Single station
    python failure_analysis.py --html             # Generate HTML report
"""

import os
import sys
import json
import argparse
import numpy as np
from datetime import datetime
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (HILL_STATIONS, TERRAIN_CLASSES, NUM_CLASSES,
                    SEASONAL_SNOW_PRIOR,
                    ELEVATION_THRESHOLD, WINTER_MONTHS, SUMMER_MONTHS)
from core.pipeline_logger import PipelineLogger
from core.terrain_classifier import TerrainClassifier, compute_sobel_edges_numpy
from core.satellite_data import SatelliteDataPipeline

# ══════════════════════════════════════════════════════════════════════
# Failure Detection Thresholds
# ══════════════════════════════════════════════════════════════════════
# If model output deviates from baseline by more than this, it's a failure
DEVIATION_THRESHOLD = 0.15   # 15% absolute deviation = failure
# If model output deviates from pixel analysis by more than this
PIXEL_DEVIATION_THRESHOLD = 0.20
# Confidence: if top class probability < this, model is uncertain
CONFIDENCE_THRESHOLD = 0.30


def scan_available_data(satellite_dir="satellite_data"):
    """Find all .tif files and extract (station, month) pairs."""
    available = []
    if not os.path.isdir(satellite_dir):
        return available
    month_abbrs = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    for root, _, files in os.walk(satellite_dir):
        for f in files:
            if not f.endswith('.tif') or f.endswith('_dem.tif') or f.endswith('_udm2.tif'):
                continue
            full_path = os.path.join(root, f)
            # Try flat naming e.g. manali_1.tif
            parts = f.replace('.tif', '').split('_')
            matched = False
            if len(parts) >= 2:
                station = parts[0].capitalize()
                try:
                    month = int(parts[1])
                    if station in HILL_STATIONS and 1 <= month <= 12:
                        available.append((station, month, full_path))
                        matched = True
                except ValueError:
                    pass
            # Try structured naming e.g. manali_jan26_composite.tif or darjeeling_aug26_composite.tif
            if not matched:
                for station_name in HILL_STATIONS:
                    if f.lower().startswith(station_name.lower()):
                        for m_idx, abbr in enumerate(month_abbrs, 1):
                            if f"_{abbr}" in f.lower():
                                available.append((station_name, m_idx, full_path))
                                matched = True
                                break
                    if matched:
                        break
    # Remove duplicates and sort
    unique_items = {}
    for st, m, p in available:
        if (st, m) not in unique_items:
            unique_items[(st, m)] = p
    return sorted([(st, m, p) for (st, m), p in unique_items.items()], key=lambda x: (x[0], x[1]))


def run_pixel_analysis(image, elevation, month):
    """Quick pixel-level terrain ratios (mirrors terrain_classifier logic)."""
    import numpy as np
    from PIL import Image as PILImage

    w, h = image.size
    total = w * h
    arr = np.array(image, dtype=np.int32)

    snow_prior = SEASONAL_SNOW_PRIOR.get(month, 0.15)
    is_summer = month in SUMMER_MONTHS
    deep_winter = (snow_prior >= 0.6 and elevation >= ELEVATION_THRESHOLD)

    snow, cloud, forest, water, urban, barren = 0, 0, 0, 0, 0, 0

    for y in range(h):
        for x in range(w):
            r, g, b = arr[y, x]
            if r > 75 and g > 75 and b > 75 and abs(r-g) < 30 and abs(g-b) < 30:
                if deep_winter:
                    snow += 1
                elif is_summer:
                    cloud += 1
                else:
                    snow += 1
            elif b > 50 and b > (r+15) and b > (g+10):
                water += 1
            elif g > 40 and g > (r+10) and g > (b+10):
                forest += 1
            elif abs(r-g) < 25 and abs(g-b) < 25 and 40 < r <= 75:
                urban += 1
            elif r > 50 and r > g and g > b:
                barren += 1

    return {
        "forest": forest/total, "snow_ice": snow/total, "water": water/total,
        "urban": urban/total, "barren": barren/total, "cloud": cloud/total
    }


def analyze_single(station, month, classifier, logger):
    """Run full analysis on a single (station, month) and return diagnostics."""
    info = HILL_STATIONS[station]
    elevation = info['elevation']
    baseline = info['baselines'].get(month, info['baselines'].get(
        list(info['baselines'].keys())[0]))

    # Load data
    sdp = SatelliteDataPipeline(logger)
    img, snow_score_map, brightness_map, ndvi_map, cloud_mask, metadata = sdp.fetch_image(station, month, baseline)
    if img is None:
        return None

    # Run model
    model_probs = classifier.classify(img, station, month)

    # Run pixel analysis
    pixel_probs = run_pixel_analysis(img, elevation, month)

    # Sobel stats
    sobel_mag, sobel_mean = compute_sobel_edges_numpy(np.array(img, dtype=np.uint8))

    # Detect failures
    failures = []
    for cls in TERRAIN_CLASSES:
        model_v = model_probs.get(cls, 0)
        base_v = baseline.get(cls, 0)
        pixel_v = pixel_probs.get(cls, 0)

        # Failure 1: Model vs Baseline deviation
        dev = abs(model_v - base_v)
        if dev > DEVIATION_THRESHOLD:
            failures.append({
                "type": "BASELINE_DEVIATION",
                "class": cls,
                "model": model_v, "expected": base_v,
                "deviation": dev,
                "severity": "HIGH" if dev > 0.25 else "MEDIUM"
            })

        # Failure 2: Model vs Pixel analysis disagreement
        pdev = abs(model_v - pixel_v)
        if pdev > PIXEL_DEVIATION_THRESHOLD:
            failures.append({
                "type": "PIXEL_DISAGREEMENT",
                "class": cls,
                "model": model_v, "pixel": pixel_v,
                "deviation": pdev,
                "severity": "HIGH" if pdev > 0.30 else "MEDIUM"
            })

    # Failure 3: Snow-Cloud confusion
    snow_m = model_probs.get("snow_ice", 0)
    cloud_m = model_probs.get("cloud", 0)
    snow_prior = SEASONAL_SNOW_PRIOR.get(month, 0.15)
    if snow_prior < 0.1 and snow_m > 0.15:
        failures.append({
            "type": "SUMMER_SNOW_LEAK",
            "class": "snow_ice",
            "model_snow": snow_m, "snow_prior": snow_prior,
            "severity": "CRITICAL"
        })
    if snow_prior > 0.5 and cloud_m > 0.30 and snow_m < 0.15:
        failures.append({
            "type": "WINTER_CLOUD_OVERRIDE",
            "class": "snow_ice",
            "model_snow": snow_m, "model_cloud": cloud_m,
            "snow_prior": snow_prior,
            "severity": "CRITICAL"
        })

    # Failure 4: Low confidence
    top_class = max(model_probs, key=model_probs.get)
    top_conf = model_probs[top_class]
    if top_conf < CONFIDENCE_THRESHOLD:
        failures.append({
            "type": "LOW_CONFIDENCE",
            "top_class": top_class, "confidence": top_conf,
            "severity": "MEDIUM"
        })

    return {
        "station": station,
        "month": month,
        "elevation": elevation,
        "snow_prior": snow_prior,
        "model_probs": model_probs,
        "baseline": baseline,
        "pixel_probs": pixel_probs,
        "sobel_mean": sobel_mean,
        "failures": failures,
        "failure_count": len(failures),
        "has_critical": any(f["severity"] == "CRITICAL" for f in failures)
    }


def generate_text_report(results):
    """Print a structured text report of all failures."""
    print(f"\n{'═'*70}")
    print(f"  ALPINE EXPLORER — MODEL FAILURE ANALYSIS REPORT")
    print(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'═'*70}")

    total_failures = sum(r['failure_count'] for r in results)
    critical = sum(1 for r in results if r['has_critical'])

    print(f"\n  📊 Summary: {len(results)} scenes analyzed, "
          f"{total_failures} failures detected, {critical} critical\n")

    # Sort by failure severity
    results.sort(key=lambda r: (-r['has_critical'], -r['failure_count']))

    for r in results:
        status = "🔴 CRITICAL" if r['has_critical'] else (
            "🟡 ISSUES" if r['failure_count'] > 0 else "🟢 PASS")
        print(f"{'─'*70}")
        print(f"  📍 {r['station']} | Month {r['month']} | "
              f"Elev: {r['elevation']}m | Snow Prior: {r['snow_prior']:.2f} | {status}")

        # Model vs Baseline comparison table
        print(f"\n  {'Class':<12} {'Model':>8} {'Baseline':>10} {'Pixel':>8} {'Δ Base':>8} {'Δ Pixel':>8}")
        print(f"  {'─'*56}")
        for cls in TERRAIN_CLASSES:
            mv = r['model_probs'].get(cls, 0) * 100
            bv = r['baseline'].get(cls, 0) * 100
            pv = r['pixel_probs'].get(cls, 0) * 100
            db = mv - bv
            dp = mv - pv
            flag = " ⚠️" if abs(db) > DEVIATION_THRESHOLD * 100 else ""
            print(f"  {cls:<12} {mv:>7.1f}% {bv:>9.1f}% {pv:>7.1f}% {db:>+7.1f}% {dp:>+7.1f}%{flag}")
        
        print(f"  Sobel mean: {r['sobel_mean']:.3f}")

        # Failures
        if r['failures']:
            print(f"\n  Failures:")
            for f in r['failures']:
                sev_icon = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡"}.get(
                    f['severity'], "⚪")
                if f['type'] == 'BASELINE_DEVIATION':
                    print(f"    {sev_icon} {f['type']}: {f['class']} "
                          f"model={f['model']*100:.1f}% vs expected={f['expected']*100:.1f}% "
                          f"(Δ={f['deviation']*100:.1f}%)")
                elif f['type'] == 'PIXEL_DISAGREEMENT':
                    print(f"    {sev_icon} {f['type']}: {f['class']} "
                          f"model={f['model']*100:.1f}% vs pixel={f['pixel']*100:.1f}% "
                          f"(Δ={f['deviation']*100:.1f}%)")
                elif f['type'] == 'SUMMER_SNOW_LEAK':
                    print(f"    {sev_icon} {f['type']}: model predicts {f['model_snow']*100:.1f}% "
                          f"snow in month with prior={f['snow_prior']:.2f}")
                elif f['type'] == 'WINTER_CLOUD_OVERRIDE':
                    print(f"    {sev_icon} {f['type']}: snow={f['model_snow']*100:.1f}% "
                          f"cloud={f['model_cloud']*100:.1f}% "
                          f"but prior={f['snow_prior']:.2f} expects snow")
                elif f['type'] == 'LOW_CONFIDENCE':
                    print(f"    {sev_icon} {f['type']}: top={f['top_class']} "
                          f"at only {f['confidence']*100:.1f}%")
        else:
            print(f"\n  ✅ No failures detected.")

    # Aggregate failure patterns
    print(f"\n{'═'*70}")
    print(f"  FAILURE PATTERN ANALYSIS")
    print(f"{'═'*70}")

    # By class
    class_failures = defaultdict(int)
    type_failures = defaultdict(int)
    for r in results:
        for f in r['failures']:
            cls = f.get('class', 'unknown')
            class_failures[cls] += 1
            type_failures[f['type']] += 1

    if class_failures:
        print(f"\n  By Class (most problematic first):")
        for cls, cnt in sorted(class_failures.items(), key=lambda x: -x[1]):
            print(f"    {cls:<15} {cnt} failure(s)")

        print(f"\n  By Failure Type:")
        for typ, cnt in sorted(type_failures.items(), key=lambda x: -x[1]):
            print(f"    {typ:<25} {cnt} occurrence(s)")

    # Recommendations
    print(f"\n{'═'*70}")
    print(f"  RECOMMENDATIONS — Where to spend PlanetLabs downloads")
    print(f"{'═'*70}")

    # Find worst-performing (station, month) combos
    worst = [r for r in results if r['has_critical']]
    if worst:
        print(f"\n  🎯 CRITICAL: Download PlanetLabs imagery for these scenes:")
        for r in worst:
            print(f"     → {r['station']} Month {r['month']} "
                  f"({r['failure_count']} failures)")
    else:
        uncertain = [r for r in results if r['failure_count'] > 0]
        if uncertain:
            print(f"\n  🎯 PRIORITY: These scenes have issues worth investigating:")
            for r in sorted(uncertain, key=lambda x: -x['failure_count'])[:5]:
                print(f"     → {r['station']} Month {r['month']} "
                      f"({r['failure_count']} failures)")
        else:
            print(f"\n  ✅ Model performing well on all tested scenes!")


def generate_html_report(results, output_path="failure_report.html"):
    """Generate an interactive HTML failure report."""
    total_failures = sum(r['failure_count'] for r in results)
    critical = sum(1 for r in results if r['has_critical'])
    passed = sum(1 for r in results if r['failure_count'] == 0)

    rows = ""
    for r in results:
        status_cls = "critical" if r['has_critical'] else (
            "warning" if r['failure_count'] > 0 else "pass")
        status_txt = "CRITICAL" if r['has_critical'] else (
            f"{r['failure_count']} ISSUES" if r['failure_count'] > 0 else "PASS")

        failure_details = ""
        for f in r['failures']:
            failure_details += f"<div class='failure-item {f['severity'].lower()}'>"
            failure_details += f"<b>{f['type']}</b>: {f.get('class','')}"
            if 'deviation' in f:
                failure_details += f" (Δ={f['deviation']*100:.1f}%)"
            failure_details += "</div>"

        class_bars = ""
        for cls in TERRAIN_CLASSES:
            mv = r['model_probs'].get(cls, 0) * 100
            bv = r['baseline'].get(cls, 0) * 100
            class_bars += f"""
            <div class="bar-row">
                <span class="bar-label">{cls}</span>
                <div class="bar-container">
                    <div class="bar model" style="width:{mv}%"></div>
                    <div class="bar baseline" style="width:{bv}%"></div>
                </div>
                <span class="bar-val">{mv:.0f}% / {bv:.0f}%</span>
            </div>"""

        rows += f"""
        <div class="card {status_cls}">
            <div class="card-header">
                <h3>{r['station']} — Month {r['month']}</h3>
                <span class="badge {status_cls}">{status_txt}</span>
            </div>
            <div class="card-body">
                <div class="meta">Elev: {r['elevation']}m | Prior: {r['snow_prior']:.2f} | Sobel: {r['sobel_mean']:.3f}</div>
                {class_bars}
                {failure_details if failure_details else '<div class="pass-msg">✅ No failures</div>'}
            </div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>Alpine Explorer — Failure Analysis</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&family=Orbitron:wght@700&display=swap');
*{{margin:0;padding:0;box-sizing:border-box}}
body{{background:#0a0e27;color:#f0f4f8;font-family:'Inter',sans-serif;padding:20px}}
h1{{font-family:'Orbitron',sans-serif;text-align:center;margin:20px 0;color:#7f5af0}}
.summary{{display:flex;gap:20px;justify-content:center;margin:20px 0}}
.stat{{background:rgba(255,255,255,0.05);border-radius:12px;padding:20px 30px;text-align:center;
       border:1px solid rgba(255,255,255,0.1)}}
.stat h2{{font-family:'Orbitron',sans-serif;font-size:2em}}
.stat.critical h2{{color:#e76f51}} .stat.warning h2{{color:#e9c46a}} .stat.pass h2{{color:#2a9d8f}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(450px,1fr));gap:20px;margin:20px 0}}
.card{{background:rgba(255,255,255,0.05);border-radius:12px;border:1px solid rgba(255,255,255,0.1);
       overflow:hidden;transition:transform 0.3s}}
.card:hover{{transform:translateY(-3px)}}
.card.critical{{border-left:4px solid #e76f51}}
.card.warning{{border-left:4px solid #e9c46a}}
.card.pass{{border-left:4px solid #2a9d8f}}
.card-header{{display:flex;justify-content:space-between;align-items:center;padding:15px 20px;
              background:rgba(0,0,0,0.2)}}
.card-header h3{{font-size:1em}}
.badge{{padding:4px 12px;border-radius:20px;font-size:0.75em;font-weight:700;color:white}}
.badge.critical{{background:#e76f51}}.badge.warning{{background:#e9c46a;color:#333}}
.badge.pass{{background:#2a9d8f}}
.card-body{{padding:15px 20px}}
.meta{{font-size:0.8em;opacity:0.6;margin-bottom:10px}}
.bar-row{{display:flex;align-items:center;margin:3px 0;font-size:0.8em}}
.bar-label{{width:70px;text-align:right;margin-right:8px}}
.bar-container{{flex:1;height:12px;background:rgba(255,255,255,0.05);border-radius:4px;position:relative}}
.bar{{position:absolute;height:100%;border-radius:4px}}
.bar.model{{background:#7f5af0;opacity:0.8;z-index:2}}
.bar.baseline{{background:#2a9d8f;opacity:0.4;z-index:1}}
.bar-val{{width:80px;margin-left:8px;font-size:0.7em;opacity:0.5}}
.failure-item{{padding:6px 10px;margin:4px 0;border-radius:6px;font-size:0.8em}}
.failure-item.critical{{background:rgba(231,111,81,0.2)}}
.failure-item.high{{background:rgba(233,196,106,0.2)}}
.failure-item.medium{{background:rgba(127,90,240,0.1)}}
.pass-msg{{text-align:center;padding:10px;opacity:0.6}}
.legend{{text-align:center;margin:10px;font-size:0.8em;opacity:0.5}}
</style></head><body>
<h1>🏔️ Model Failure Analysis</h1>
<p class="legend">Purple bars = Model output | Green bars = Expected baseline</p>
<div class="summary">
    <div class="stat"><p>Scenes</p><h2>{len(results)}</h2></div>
    <div class="stat critical"><p>Critical</p><h2>{critical}</h2></div>
    <div class="stat warning"><p>Total Failures</p><h2>{total_failures}</h2></div>
    <div class="stat pass"><p>Passed</p><h2>{passed}</h2></div>
</div>
<div class="grid">{rows}</div>
<p style="text-align:center;margin:30px;opacity:0.3">Alpine Explorer Failure Analysis — {datetime.now().strftime('%Y-%m-%d')}</p>
</body></html>"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"\n  📄 HTML report saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze model failures")
    parser.add_argument('--station', type=str, default=None)
    parser.add_argument('--html', action='store_true', help='Generate HTML report')
    parser.add_argument('--json', type=str, default=None, help='Save JSON results')
    parser.add_argument('--data-dir', type=str, default='satellite_data')
    args = parser.parse_args()

    print("🔬 Alpine Explorer — Model Failure Analysis")
    print(f"   Scanning {args.data_dir}/ for available imagery...\n")

    available = scan_available_data(args.data_dir)
    if args.station:
        available = [(s, m, p) for s, m, p in available if s == args.station]

    if not available:
        print("❌ No .tif files found. Place imagery in satellite_data/ first.")
        sys.exit(1)

    print(f"   Found {len(available)} scene(s):")
    for s, m, p in available:
        print(f"     • {s} Month {m}")

    # Initialize model once
    logger = PipelineLogger()
    classifier = TerrainClassifier(logger)

    results = []
    for i, (station, month, path) in enumerate(available):
        print(f"\n{'─'*50}")
        print(f"  [{i+1}/{len(available)}] Analyzing {station} Month {month}...")
        result = analyze_single(station, month, classifier, logger)
        if result:
            results.append(result)

    if not results:
        print("❌ No results generated. Check data files.")
        sys.exit(1)

    generate_text_report(results)

    if args.html:
        generate_html_report(results)

    if args.json:
        # Make JSON-serializable
        serializable = []
        for r in results:
            sr = {k: v for k, v in r.items()}
            serializable.append(sr)
        with open(args.json, 'w') as f:
            json.dump(serializable, f, indent=2, default=str)
        print(f"  📄 JSON results saved: {args.json}")


if __name__ == "__main__":
    main()
