# Streamlit Application for Alpine Explorer — Hill Station Suitability Predictor v1.1
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from PIL import Image
from streamlit_folium import st_folium

# Enforce strict determinism globally
np.random.seed(42)
try:
    import torch
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
except ImportError:
    pass

# Local imports
from config import HILL_STATIONS, TERRAIN_COLORS, TERRAIN_CLASSES, SCORE_THRESHOLDS
from core.pipeline_logger import PipelineLogger
from core.terrain_classifier import TerrainClassifier
from core.ahp_engine import AHPEngine
from core.satellite_data import SatelliteDataPipeline
from core.historical_engine import HistoricalEngine
from core.map_renderer import MapRenderer

st.set_page_config(page_title="Hill Station Explorer 🏔️", layout="wide", initial_sidebar_state="expanded")

def inject_css(is_dark):
    bg_color = "#0a0e27" if is_dark else "#f7f9fc"
    card_bg = "rgba(255, 255, 255, 0.05)" if is_dark else "#ffffff"
    text_color = "#f0f4f8" if is_dark else "#1a202c"
    accent = "#7f5af0" if is_dark else "#5b3cc4"
    border = "rgba(255,255,255,0.1)" if is_dark else "rgba(0,0,0,0.1)"

    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&family=Orbitron:wght@400;700;900&display=swap');
    
    .stApp {{
        background-color: {bg_color};
        color: {text_color};
        font-family: 'Inter', sans-serif;
    }}
    
    header {{ visibility: hidden; }}
    footer {{ visibility: hidden; }}
    
    /* ── Force sidebar always expanded ── */
    [data-testid="stSidebar"] {{
        min-width: 310px !important;
        max-width: 310px !important;
        transform: none !important;
        position: relative !important;
        transition: none !important;
    }}
    [data-testid="collapsedControl"] {{
        display: none !important;
    }}
    
    .stTabs [data-baseweb="tab-list"] {{ gap: 24px; }}
    .stTabs [data-baseweb="tab"] {{
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        color: {text_color};
    }}
    .stTabs [aria-selected="true"] {{ background-color: {accent} !important; color: white !important; font-weight: bold; }}
    
    .glass-card {{
        background: {card_bg};
        backdrop-filter: blur(12px);
        border: 1px solid {border};
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }}
    .glass-card:hover {{
        transform: translateY(-4px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.2);
    }}
    
    .subscore-card {{ border-left: 6px solid {accent}; }}
    
    h1, h2, h3, .orbitron {{ font-family: 'Orbitron', sans-serif !important; }}
    
    ::-webkit-scrollbar {{ width: 8px; }}
    ::-webkit-scrollbar-thumb {{ background: {accent}; border-radius: 4px; }}
    
    .hero-banner {{
        background: linear-gradient(135deg, #1a2a6c, #2d5f8a, #2d6a4f);
        padding: 40px 20px;
        border-radius: 16px;
        color: white;
        text-align: center;
        position: relative;
        overflow: hidden;
        margin-bottom: 30px;
    }}
    .hero-watermark {{
        position: absolute;
        right: -20px;
        top: -60px;
        font-size: 240px;
        opacity: 0.08;
        pointer-events: none;
    }}
    .hero-banner::after {{
        content: '';
        display: block;
        width: 100%;
        height: 20px;
        background: url('data:image/svg+xml;utf8,<svg viewBox="0 0 100 20" xmlns="http://www.w3.org/2000/svg"><path d="M0,20 L10,5 L20,20 L30,10 L40,20 L55,2 L65,20 L80,12 L100,20 Z" fill="rgba(255,255,255,0.1)"/></svg>') bottom repeat-x;
        position: absolute;
        bottom: 0;
        left: 0;
    }}
    
    .trace-table {{ width: 100%; border-collapse: collapse; }}
    .trace-table th, .trace-table td {{ padding: 12px; border-bottom: 1px solid {border}; text-align: left; }}
    .trace-badge {{ padding: 4px 8px; border-radius: 12px; font-size: 0.8em; font-weight: bold; color: white; }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

def render_altimeter(score, verdict, color):
    offset = 377 * (1 - score / 100)
    rotation = -90 + (score / 100) * 180
    
    ticks_html = ""
    for v in range(0, 101, 10):
        tick_rot = -180 + (v / 100) * 180
        length = 15 if v % 20 == 0 else 8
        weight = 3 if v % 20 == 0 else 1
        ticks_html += f'<line x1="150" y1="50" x2="150" y2="{50+length}" stroke="#888" stroke-width="{weight}" transform="rotate({tick_rot} 150 170)" />'
        if v % 20 == 0:
            angle_rad = (tick_rot + 90) * 3.14159 / 180
            tx = 150 + 95 * np.cos(angle_rad)
            ty = 170 + 95 * np.sin(angle_rad)
            ticks_html += f'<text x="{tx}" y="{ty}" font-family="Orbitron, sans-serif" font-size="10" fill="#bbb" text-anchor="middle" dominant-baseline="middle">{v}</text>'
    
    svg = f"""
    <div style="display:flex; justify-content:center; align-items:center; flex-direction:column; padding:20px;">
        <svg viewBox="0 0 300 200" width="420" height="280" style="filter: drop-shadow(0px 0px 15px {color}88);">
            <defs>
                <linearGradient id="arcGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                    <stop offset="0%" stop-color="#e76f51" />
                    <stop offset="40%" stop-color="#e9c46a" />
                    <stop offset="70%" stop-color="#2a9d8f" />
                </linearGradient>
            </defs>
            
            <path d="M 30 170 A 120 120 0 0 1 270 170" fill="none" stroke="#333" stroke-width="20" stroke-linecap="round"/>
            <path d="M 30 170 A 120 120 0 0 1 270 170" fill="none" stroke="url(#arcGrad)" stroke-width="20" stroke-linecap="round" 
                  stroke-dasharray="377" stroke-dashoffset="{377}" style="animation: fillArc 1.5s forwards ease-out;" />
            {ticks_html}
            <g transform="translate(150, 170) rotate(-90)">
                <g style="animation: rotateNeedle 1.5s forwards ease-out;">
                    <polygon points="-5,-10 5,-10 0,-110" fill="{color}" />
                    <circle cx="0" cy="0" r="12" fill="{color}" stroke="#fff" stroke-width="3"/>
                </g>
            </g>
            
            <text x="150" y="110" font-family="Orbitron, sans-serif" font-size="42" fill="{color}" font-weight="bold" text-anchor="middle">{score:.1f}</text>
            <text x="150" y="140" font-family="Inter, sans-serif" font-size="14" fill="#888" text-anchor="middle">SUITABILITY</text>
            <text x="150" y="200" font-family="Orbitron, sans-serif" font-size="20" fill="{color}" font-weight="bold" text-anchor="middle" style="animation: pulse 2s infinite;">{verdict}</text>
            
            <style>
                @keyframes fillArc {{ to {{ stroke-dashoffset: {offset}; }} }}
                @keyframes rotateNeedle {{ to {{ transform: rotate({rotation+90}deg); }} }}
                @keyframes pulse {{ 0% {{ opacity: 0.8; }} 50% {{ opacity: 1; filter: drop-shadow(0px 0px 8px {color}); }} 100% {{ opacity: 0.8; }} }}
            </style>
        </svg>
    </div>
    """
    st.components.v1.html(svg, height=350)

def main():
    if "results" not in st.session_state:
        st.session_state.results = None
    if "analysis_run" not in st.session_state:
        st.session_state.analysis_run = False

    with st.sidebar:
        try:
            st.image("assets/logo.jpg", width='stretch')
        except Exception:
            st.title("🏔️ Hill Station")
        st.markdown("<h2 class='orbitron' style='text-align:center;'>HILL STATION EXPLORER</h2>", unsafe_allow_html=True)
        
        city = st.selectbox("Select Hill Station", list(HILL_STATIONS.keys()), format_func=lambda x: f"{HILL_STATIONS[x]['emoji']} {x}, {HILL_STATIONS[x]['state']}")
        month_names = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
        selected_month_idx = st.selectbox("Select Travel Month", range(1, 13), format_func=lambda x: month_names[x-1])
        
        show_cloud = st.checkbox("Show cloud mask overlay", value=False)
        debug_mode = st.checkbox("Debug / Validation Mode", value=False)

        if debug_mode:
            import os, json
            report_path = "outputs/evaluation_report.json"
            if os.path.exists(report_path):
                try:
                    with open(report_path, "r") as f:
                        eval_rep = json.load(f)
                    st.markdown("#### 📐 Model Evaluation")
                    st.metric("Overall Accuracy", f"{eval_rep.get('overall_accuracy', 0)*100:.1f}%")
                    st.metric("Macro F1", f"{eval_rep.get('macro_f1', 0):.3f}")
                    st.metric("Cohen's Kappa", f"{eval_rep.get('cohens_kappa', 0):.3f}")
                    with st.expander("Per-Class Metrics"):
                        st.json(eval_rep.get("per_class", {}))
                except Exception as e:
                    st.warning(f"Could not parse evaluation report: {e}")
            else:
                st.caption("No `outputs/evaluation_report.json` found. Run `evaluator.py` to generate metrics.")

        is_dark = st.toggle("Dark Mode", value=True)
        
        run_btn = st.button("🚀 RUN ANALYSIS", width='stretch', type="primary")
        
        st.markdown("---")
        with st.expander("ℹ️ About the Architecture"):
            st.markdown("""
            Uses **Swin Transformer v2** with:
            - **Early Fusion** (RGB + NDSI 4-channel input)
            - **Spectral Gate** (NDSI-based snow↔cloud disambiguation)
            - **Elevation-Aware Gate** (Sobel ridge-line override — sharp gradients at high altitude override cloud flags)
            - **Temporal Embedding** (month-aware seasonal priors)
            - **6-class output**: forest, snow/ice, water, urban, barren, cloud
            - **Dynamic Focal Loss** (γ=2.0, edge-weighted, elevation-scaled — replaces static 5× penalty)
            
            The **Elevation Gate** uses Sobel operators to detect sharp linear gradients (ridge lines). 
            Above 1800m, if bright features align with sharp edges, they're classified as Snow/Ice 
            even if the Spectral Gate triggers a cloud flag. Snow-Cloud confusion penalty is 
            reduced by 60% above the elevation threshold.
            
            Coupled with **AHP (Analytic Hierarchy Process)** for travel suitability scoring.
            """)


    if run_btn:
        st.session_state.analysis_run = True
        st.session_state.results = None  # Clear previous results so it recalculates

    inject_css(is_dark)
    
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-watermark">🏔️</div>
        <h1 class="orbitron" style="font-size: 3em; margin-bottom:0;">Hill Station Explorer</h1>
        <p style="font-size: 1.2em; opacity: 0.9;">Travel Suitability Predictor via Satellite Intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.analysis_run:
        st.info("👈 Configure your travel parameters and click **RUN ANALYSIS** to begin.")
        st.markdown("""
        ### How it works:
        Place your `.tif` imagery inside the `satellite_data/` folder (e.g., `Manali_June_2025.tif` or `manali_1.tif`). 
        
        Hill Station Explorer reads 8-band GeoTIFFs via `rasterio`, extracts **Snow Score** (`FINAL_SNOW_SCORE`) using B3, B7, and B8, and feeds a 4-channel (RGB+SnowScore) input to the **Swin Transformer**.
        
        The **Spectral Gate** uses Snow Score to suppress Snow misclassifications — if score < 0.15, bright-white textures are reclassified as Cloud, not Snow. A **Temporal Embedding** injects seasonal context (travel month) into every transformer block.
        
        A **Geographic Validation Layer** post-processes classifications against pixel-level thresholds for final accuracy.
        """)
        return

    # If button was just clicked or hasn't cached results yet, compute results
    if st.session_state.results is None:
        logger = PipelineLogger()
        progress = st.progress(0, text="Initializing Pipelines...")

        progress.progress(20, text="🛰️ Ingesting Satellite Data + Computing Snow Score + NDVI...")
        sdp = SatelliteDataPipeline(logger)
        expected_dist = HILL_STATIONS[city]["baselines"][selected_month_idx]
        img, snow_score_map, brightness_map, ndvi_map, cloud_mask, metadata, dem_map = sdp.fetch_image(city, selected_month_idx, expected_dist)

        if img is None:
            st.error(f"❌ Strict mode enforcement: Missing `.tif` file for {city} in Month {selected_month_idx}. Please drop it into `satellite_data/` and try again.")
            st.stop()

        progress.progress(50, text="🧠 Classifying Terrain with Swin-T v2 (Snow Score + NDVI + Cloud Mask + DEM Fusion)...")
        classifier = TerrainClassifier(logger)
        terrain_probs = classifier.classify(img, city, selected_month_idx, snow_score_map=snow_score_map, brightness_map=brightness_map, ndvi_map=ndvi_map, cloud_mask=cloud_mask, dem_map=dem_map)

        progress.progress(70, text="🧮 Computing AHP Suitability Scores...")
        ahp = AHPEngine(logger)
        ahp_results = ahp.compute_score(terrain_probs, cloud_mask=cloud_mask)

        progress.progress(85, text="📚 Validating Historical Baselines...")
        history = HistoricalEngine(logger)
        history_results = history.validate(city, selected_month_idx, terrain_probs)

        progress.progress(90, text="🗺️ Rendering Interactive Map...")
        map_renderer = MapRenderer(logger)
        folium_map = map_renderer.build_map(city, terrain_probs, cloud_mask=cloud_mask, show_cloud_overlay=show_cloud)

        progress.progress(95, text="🛡️ Generating Safety Heatmap...")
        safety_map = map_renderer.build_safety_map(city, terrain_probs, ahp_results)

        progress.progress(100, text="✅ Analysis Complete!")
        
        # Store all results
        st.session_state.results = {
            "city": city,
            "month_idx": selected_month_idx,
            "month_name": month_names[selected_month_idx-1],
            "img": img,
            "metadata": metadata,
            "terrain_probs": terrain_probs,
            "ahp_results": ahp_results,
            "history_results": history_results,
            "folium_map": folium_map,
            "safety_map": safety_map,
            "cloud_mask": cloud_mask,
            "logger_logs": logger.logs
        }
        
    # Extract results from session state
    res = st.session_state.results
    city = res["city"]
    month_name = res["month_name"]
    img = res["img"]
    metadata = res["metadata"]
    terrain_probs = res["terrain_probs"]
    ahp_results = res["ahp_results"]
    history_results = res["history_results"]
    folium_map = res["folium_map"]
    safety_map = res["safety_map"]
    logs = res["logger_logs"]

    # Re-render folium map with current show_cloud toggle
    map_renderer = MapRenderer(PipelineLogger())
    folium_map = map_renderer.build_map(city, terrain_probs, cloud_mask=res.get("cloud_mask"), show_cloud_overlay=show_cloud)

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(f"<div class='glass-card'><h4>📍 Station</h4><h3 class='orbitron'>{city}</h3></div>", unsafe_allow_html=True)
    with c2: st.markdown(f"<div class='glass-card'><h4>📅 Month</h4><h3 class='orbitron'>{month_name}</h3></div>", unsafe_allow_html=True)
    with c3: st.markdown(f"<div class='glass-card'><h4>⛰️ Elevation</h4><h3 class='orbitron'>{HILL_STATIONS[city]['elevation']}m</h3></div>", unsafe_allow_html=True)
    with c4: st.markdown(f"<div class='glass-card'><h4>🧭 Coordinates</h4><h3 class='orbitron'>{HILL_STATIONS[city]['lat']:.2f}, {HILL_STATIONS[city]['lon']:.2f}</h3></div>", unsafe_allow_html=True)

    # Re-instantiate history engine for the chart method
    history = HistoricalEngine(PipelineLogger())

    verdict = ahp_results["verdict"]
    if verdict == "DATA_INSUFFICIENT":
        verdict_color = "#9d4edd"
        verdict_emoji = "☁️"
    else:
        verdict_color = "#2a9d8f" if verdict == "SAFE" else ("#e9c46a" if verdict == "CAUTION" else "#e76f51")
        verdict_emoji = SCORE_THRESHOLDS.get(verdict, (None, None, "⚠️"))[2]


    st.markdown("---")
    mainA, mainB = st.columns([1.5, 2.5])
    
    with mainA:
        st.markdown("<h3 class='orbitron'>Current Assessment</h3>", unsafe_allow_html=True)
        render_altimeter(ahp_results["final_score"], f"{ahp_results['verdict']} {verdict_emoji}", verdict_color)
    
    with mainB:
        st.markdown("<h3 class='orbitron'>AHP Criteria Dimensions</h3>", unsafe_allow_html=True)
        score_cols = st.columns([1,1])
        icons = ["🦺", "🌤️", "🛣️", "📸"]
        keys = list(ahp_results["sub_scores"].keys())
        
        for i in range(4):
            k = keys[i]
            v = ahp_results["sub_scores"][k]
            w = ahp_results["weights"][i]
            b_col = score_cols[i%2]
            with b_col:
                st.markdown(f"""
                <div class='glass-card subscore-card'>
                    <h4 style="margin:0;">{icons[i]} {k}</h4>
                    <h2 class='orbitron' style="margin:10px 0;">{v:.1f}</h2>
                    <small>Weighting priority: {w*100:.1f}%</small>
                </div>
                """, unsafe_allow_html=True)

    color_theme = "#1a202c" if not is_dark else "#f0f4f8"
    grid_color = "rgba(0,0,0,0.05)" if not is_dark else "rgba(255,255,255,0.05)"

    st.markdown("<br>", unsafe_allow_html=True)
    tab1, tab2, tab3, tab_safety, tab4, tab5 = st.tabs(["📊 Terrain Analysis", "⚖️ AHP Breakdown", "🗺️ Satellite Map", "🛡️ Safety Map", "📜 Historical Validation", "🔍 Pipeline Trace"])

    with tab1:
        st.markdown("### 🗺️ Terrain Mix (Final Validated Output)")
        t1_l, t1_r = st.columns([1, 1])
        with t1_l:
            fig1 = go.Figure(data=[go.Pie(labels=list(terrain_probs.keys()), values=list(terrain_probs.values()), 
                                          hole=.55, marker_colors=[TERRAIN_COLORS[k] for k in terrain_probs.keys()])])
            fig1.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", 
                               font=dict(color=color_theme), title=dict(text="TERRAIN MIX", font=dict(family="Orbitron", size=20)), height=350, margin=dict(t=50,b=20,l=20,r=20))
            st.plotly_chart(fig1, width='stretch')
            
            dominant = max(terrain_probs, key=terrain_probs.get)
            st.info(f"Dominant Feature: **{dominant.capitalize()}** ({terrain_probs[dominant]*100:.1f}%)")
            
        with t1_r:
            st.markdown("### Feature Distribution")
            for k, v in terrain_probs.items():
                st.markdown(f"<p style='margin-bottom:5px;'>{k.capitalize()} <b style='float:right;'>{v*100:.1f}%</b></p>", unsafe_allow_html=True)
                st.markdown(f"<div style='width:100%;background-color:{grid_color};border-radius:4px;margin-bottom:15px;'><div style='width:{v*100}%;background-color:{TERRAIN_COLORS[k]};height:12px;border-radius:4px;'></div></div>", unsafe_allow_html=True)
            st.image(img, caption=f"Satellite Imagery Tile ({metadata['source']})", width='stretch')

        st.markdown("---")
        with st.expander("📡 Deterministic Spectral Evidence (Base Truth)", expanded=False):
            if hasattr(terrain_probs, 'spectral_evidence') and terrain_probs.spectral_evidence is not None:
                spec = terrain_probs.spectral_evidence
                st.info("ℹ️ **Authoritative Baseline:** These ratios are strictly calculated from NDSI, brightness, NDVI, and empirical masks. The **Final Validated Output** heavily relies on these to ground and correct neural hallucinations.")
                s_l, s_r = st.columns([1, 1])
                with s_l:
                    # Convert to percentages for better display
                    vals = [v*100 for v in spec.values()]
                    fig_spec = go.Figure(data=[go.Bar(x=vals, y=list(spec.keys()), orientation='h', marker_color=[TERRAIN_COLORS.get(k, '#888') for k in spec.keys()])])
                    fig_spec.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=color_theme), title=dict(text="SPECTRAL PIXEL RATIOS (%)", font=dict(family="Orbitron", size=20)), height=300, margin=dict(t=50,b=20,l=20,r=20))
                    st.plotly_chart(fig_spec, width='stretch')
                with s_r:
                    st.markdown("### Measured Pixels")
                    for k, v in spec.items():
                        st.markdown(f"<p style='margin-bottom:5px;'>{k.capitalize()} <b style='float:right;'>{v*100:.1f}%</b></p>", unsafe_allow_html=True)
                        st.markdown(f"<div style='width:100%;background-color:{grid_color};border-radius:4px;margin-bottom:15px;'><div style='width:{v*100}%;background-color:{TERRAIN_COLORS.get(k, '#888')};height:12px;border-radius:4px;'></div></div>", unsafe_allow_html=True)
            else:
                st.info("Spectral evidence not available.")

        with st.expander("🔬 Experimental Neural Prediction (Swin-T)", expanded=False):
            if hasattr(terrain_probs, 'raw_probs') and terrain_probs.raw_probs is not None:
                st.warning("⚠️ **Disclaimer:** The raw neural prediction is highly experimental and prone to cloud/snow confusion. The **Final Validated Output** above has overridden these values using deterministic geographic and spectral safety rules.")
                raw = terrain_probs.raw_probs
                
                # Render raw probs
                r_l, r_r = st.columns([1, 1])
                with r_l:
                    fig_raw = go.Figure(data=[go.Pie(labels=list(raw.keys()), values=list(raw.values()), 
                                                  hole=.55, marker_colors=[TERRAIN_COLORS[k] for k in raw.keys()])])
                    fig_raw.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", 
                                       font=dict(color=color_theme), title=dict(text="RAW SWIN-T OUTPUT", font=dict(family="Orbitron", size=20)), height=300, margin=dict(t=50,b=20,l=20,r=20))
                    st.plotly_chart(fig_raw, width='stretch')
                with r_r:
                    st.markdown("### Raw Feature Distribution")
                    for k, v in raw.items():
                        st.markdown(f"<p style='margin-bottom:5px;'>{k.capitalize()} <b style='float:right;'>{v*100:.1f}%</b></p>", unsafe_allow_html=True)
                        st.markdown(f"<div style='width:100%;background-color:{grid_color};border-radius:4px;margin-bottom:15px;'><div style='width:{v*100}%;background-color:{TERRAIN_COLORS[k]};height:12px;border-radius:4px;'></div></div>", unsafe_allow_html=True)
            else:
                st.info("ℹ️ Neural predictions disabled (Checkpoint missing). Falling back entirely to deterministic spectral/geographic pipeline.")

    with tab2:
        t2_l, t2_r = st.columns([1, 1])
        with t2_l:
            fig2 = go.Figure()
            categories = list(ahp_results["sub_scores"].keys())
            scores = list(ahp_results["sub_scores"].values())
            weights = [w*100 for w in ahp_results["weights"]]
            
            fig2.add_trace(go.Scatterpolar(r=scores, theta=categories, fill='toself', name='Score', fillcolor="rgba(127, 90, 240, 0.4)", line_color="#7f5af0"))
            fig2.add_trace(go.Scatterpolar(r=weights, theta=categories, fill='none', name='Weighting (x100)', line=dict(color="#2a9d8f", dash="dot")))
            fig2.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100], gridcolor=grid_color)), 
                               paper_bgcolor="rgba(0,0,0,0)", font=dict(color=color_theme), height=400)
            st.plotly_chart(fig2, width='stretch')
        
        with t2_r:
            st.markdown(f"**Consistency Ratio**: `{ahp_results['consistency_ratio']:.3f}`  *({ 'Valid (<0.1)' if ahp_results['consistency_ratio'] < 0.1 else 'Invalid (>0.1)' })*")
            for crit, reasons in ahp_results["sub_reasons"].items():
                with st.expander(f"Decision Weights: {crit}", expanded=True):
                    for r in reasons:
                        st.markdown(f"• {r}")

    with tab3:
        st_folium(folium_map, width=1200, height=550, returned_objects=[])
        st.caption("Satellite Map rendering via Folium + Google Satellite Hybrid with generated bounding box overlays.")

    with tab_safety:
        st.markdown("<h3 class='orbitron'>Safety Heatmap</h3>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class='glass-card' style='margin-bottom:16px;'>
            <p style='margin:0;'>Color-coded safety grid around <b>{city}</b> based on terrain classification.
            Each cell is scored from the underlying terrain mix — click any cell for detailed breakdown.</p>
            <p style='margin:8px 0 0 0; font-size:0.9em; opacity:0.8;'>
                🟢 Safe &nbsp; 🟡 Caution &nbsp; 🟠 Moderate Risk &nbsp; 🔴 Hazardous
            </p>
        </div>
        """, unsafe_allow_html=True)
        st_folium(safety_map, width=1200, height=600, returned_objects=[])
        st.caption("Safety heatmap — 8×8 grid with spatially-varied terrain probabilities projected over satellite imagery.")

    with tab4:
        st.write(f"*{history_results['narrative']}*")
        t4_l, t4_r = st.columns(2)
        with t4_l:
            variances = history_results['variances']
            colors = ["#2a9d8f" if v >=0 else "#e76f51" for v in variances.values()]
            fig3 = go.Figure(go.Bar(x=[v*100 for v in variances.values()], y=list(variances.keys()), orientation='h', marker_color=colors))
            fig3.update_layout(title="Baseline Variance (%)", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", 
                               font=dict(color=color_theme), height=350)
            fig3.update_xaxes(gridcolor=grid_color, zerolinecolor=color_theme)
            fig3.update_yaxes(gridcolor=grid_color)
            st.plotly_chart(fig3, width='stretch')
            
            for anom in history_results["anomalies"]:
                st.error(f"⚠️ {anom}")
            if not history_results["anomalies"]:
                st.success("✅ No significant anomalies detected.")

        with t4_r:
            trends = history.get_monthly_trend(city)
            fig4 = go.Figure()
            for cls in TERRAIN_CLASSES:
                y = [trends[m].get(cls, 0)*100 for m in range(1, 13)]
                fig4.add_trace(go.Scatter(x=month_names, y=y, mode='lines+markers', name=cls, line=dict(color=TERRAIN_COLORS[cls])))
            fig4.update_layout(title="10-Year Historical Trend", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", 
                               font=dict(color=color_theme), height=350)
            fig4.update_xaxes(gridcolor=grid_color)
            fig4.update_yaxes(gridcolor=grid_color)
            st.plotly_chart(fig4, width='stretch')

    with tab5:
        stage_colors = {"INGESTION": "#457b9d", "VISION": "#7f5af0", "AHP": "#e9c46a", "VALIDATION": "#2a9d8f", "MAP": "#e76f51"}
        table_html = "<div style='overflow-x:auto;'><table class='trace-table'><tr><th>Timestamp</th><th>Stage</th><th>Event Action</th><th>Detail Context</th></tr>"
        for log in logs:
            bg = stage_colors.get(log.stage, "#333")
            table_html += f"<tr><td><code style='color:{color_theme}'>{log.timestamp}</code></td><td><span class='trace-badge' style='background-color:{bg}'>{log.stage}</span></td><td>{log.icon} <b>{log.event}</b></td><td>{log.detail}</td></tr>"
        table_html += "</table></div>"
        st.markdown(table_html, unsafe_allow_html=True)

    st.markdown("<br><hr><center><small style='color:grey; font-weight:bold;'>Hill Station Explorer 🏔️ · Built with PyTorch, Streamlit, and Folium</small></center>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
