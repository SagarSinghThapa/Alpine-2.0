import folium
import numpy as np
from config import HILL_STATIONS, TERRAIN_COLORS

class MapRenderer:
    def __init__(self, logger):
        self.logger = logger

    # ── Safety scoring for a single cell ──────────────────────────────
    @staticmethod
    def _cell_safety_score(probs):
        """Compute a 0-100 safety score from terrain probabilities.

        Higher snow/water/barren/cloud → lower score.
        Higher forest/urban → higher score.
        """
        score = 80.0
        snow  = probs.get("snow_ice", 0)
        water = probs.get("water", 0)
        barren = probs.get("barren", 0)
        cloud  = probs.get("cloud", 0)
        forest = probs.get("forest", 0)
        urban  = probs.get("urban", 0)

        # Continuous Penalties (smooth scaling)
        score -= (snow * 100) * 1.2    # High penalty for snow
        score -= (water * 100) * 1.0   # High penalty for water
        score -= (barren * 100) * 0.6  # Moderate penalty for barren
        score -= (cloud * 100) * 0.5   # Moderate penalty for cloud

        # Continuous Bonuses
        score += (forest * 100) * 0.3  # Bonus for stable forest
        score += (urban * 100) * 0.2   # Bonus for urban infrastructure

        return max(0, min(100, score))

    @staticmethod
    def _score_to_color(score):
        """Map safety score to a color on the green→yellow→orange→red gradient."""
        if score >= 75:
            return "#2a9d8f"   # green — safe
        elif score >= 55:
            return "#8ac926"   # lime-green — mostly safe
        elif score >= 40:
            return "#e9c46a"   # yellow — caution
        elif score >= 25:
            return "#f4a261"   # orange — moderate risk
        else:
            return "#e76f51"   # red — hazardous

    @staticmethod
    def _score_to_label(score):
        if score >= 75:
            return "Safe"
        elif score >= 55:
            return "Mostly Safe"
        elif score >= 40:
            return "Caution"
        elif score >= 25:
            return "Moderate Risk"
        else:
            return "Hazardous"

    # ── Spatial variation helper ──────────────────────────────────────
    @staticmethod
    def _vary_probs(base_probs, row, col, grid_size, seed=42):
        """Create spatial variation so the map isn't a uniform block.

        Cells nearer the edges get slightly more extreme terrain mixes
        (simulating transition from urban core to wilder periphery).
        """
        rng = np.random.RandomState(seed + row * grid_size + col)
        center = (grid_size - 1) / 2.0
        dist = np.sqrt((row - center) ** 2 + (col - center) ** 2)
        max_dist = np.sqrt(2) * center + 1e-8
        edge_factor = dist / max_dist  # 0 at center → 1 at corners

        varied = {}
        noise = rng.normal(0, 0.04, len(base_probs))
        for i, (k, v) in enumerate(base_probs.items()):
            if k in ("snow_ice", "water", "barren", "cloud"):
                varied[k] = v + edge_factor * abs(noise[i]) * 1.8
            elif k == "forest":
                varied[k] = v + edge_factor * noise[i] * 0.8
            else:
                varied[k] = v + noise[i] * 0.5

        # Clamp and normalise
        total = 0
        for k in varied:
            varied[k] = max(0, varied[k])
            total += varied[k]
        if total > 0:
            for k in varied:
                varied[k] /= total
        return varied

    # ══════════════════════════════════════════════════════════════════
    # Original terrain map (unchanged)
    # ══════════════════════════════════════════════════════════════════
    def build_map(self, city_name, predicted_probs, cloud_mask=None, show_cloud_overlay=False):
        self.logger.log("MAP", "Rendering", "Building interactive Folium map...", "🗺️")
        lat = HILL_STATIONS[city_name]["lat"]
        lon = HILL_STATIONS[city_name]["lon"]
        
        m = folium.Map(location=[lat, lon], zoom_start=12, control_scale=True)
        
        # Make Satellite the default visible layer
        folium.TileLayer(
            tiles='https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}',
            attr='Google Satellite Hybrid',
            name='Google Satellite',
            overlay=False,
            control=True,
            show=True
        ).add_to(m)
        
        # OpenTopoMap as a secondary hidden option
        folium.TileLayer('OpenTopoMap', name='OpenTopoMap', show=False).add_to(m)
        
        dominant = max(predicted_probs, key=predicted_probs.get)
        dom_color = TERRAIN_COLORS[dominant]
        
        rect_bounds = [[lat - 0.02, lon - 0.02], [lat + 0.02, lon + 0.02]]
        
        stats_html = "<div style='color: black;'><b>Terrain Stats:</b><br>"
        for k, v in predicted_probs.items():
            stats_html += f"{k}: {v*100:.1f}%<br>"
        stats_html += "</div>"
            
        folium.Rectangle(
            bounds=rect_bounds, color=dom_color, fill=True,
            fill_opacity=0.3, popup=folium.Popup(stats_html, max_width=200)
        ).add_to(m)

        if show_cloud_overlay and cloud_mask is not None:
            h, w = cloud_mask.shape
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[cloud_mask == 1] = [255, 60, 60, 180]  # Red overlay for cloud mask
            
            folium.raster_layers.ImageOverlay(
                image=rgba,
                bounds=rect_bounds,
                opacity=0.6,
                name='Cloud Overlay'
            ).add_to(m)

        
        legend_html = '''
        <div style="position: fixed; bottom: 50px; left: 50px; width: 150px; height: 200px; 
             background-color: rgba(255, 255, 255, 0.95); backdrop-filter: blur(5px);
             border-radius: 8px; z-index:9999; font-size:14px; border: 2px solid #5b3cc4; 
             padding: 15px; color: #1a202c; box-shadow: 0 4px 6px rgba(0,0,0,0.3);">
             <b style="color: #1a202c; display: block; margin-bottom: 8px;">Terrain Legend</b>
        '''
        for k, color in TERRAIN_COLORS.items():
            legend_html += f'<div style="margin-bottom: 5px;"><i style="background:{color};width:14px;height:14px;float:left;margin-right:8px;border-radius:2px;border:1px solid #333;"></i> <span style="color: #1a202c;">{k.replace("_", " ").title()}</span></div>'
        legend_html += '</div>'
        
        m.get_root().html.add_child(folium.Element(legend_html))
        folium.LayerControl().add_to(m)
        self.logger.log("MAP", "Complete", "Map layers attached.", "🏁")
        return m

    # ══════════════════════════════════════════════════════════════════
    # Safety heatmap — colour-coded grid (green → red)
    # ══════════════════════════════════════════════════════════════════
    def build_safety_map(self, city_name, predicted_probs, ahp_results=None):
        """Build a Folium map with a colour-coded safety grid.

        Each cell is scored based on spatially-varied terrain probabilities:
          🟢 Green  = Safe (75-100)
          🟡 Yellow = Caution (40-74)
          🟠 Orange = Moderate Risk (25-39)
          🔴 Red    = Hazardous (0-24)
        """
        self.logger.log("MAP", "Safety Map", "Building safety heatmap grid...", "🛡️")
        lat = HILL_STATIONS[city_name]["lat"]
        lon = HILL_STATIONS[city_name]["lon"]

        m = folium.Map(location=[lat, lon], zoom_start=13, control_scale=True)

        # Satellite base layer
        folium.TileLayer(
            tiles='https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}',
            attr='Google Satellite Hybrid',
            name='Google Satellite',
            overlay=False, control=True, show=True
        ).add_to(m)
        folium.TileLayer('OpenTopoMap', name='OpenTopoMap', show=False).add_to(m)

        # ── Build grid ──
        grid_size = 8          # 8×8 grid
        half_span = 0.025      # ~2.5 km radius
        cell_lat = (2 * half_span) / grid_size
        cell_lon = (2 * half_span) / grid_size

        overall_verdict = ahp_results["verdict"] if ahp_results else "UNKNOWN"
        overall_score = ahp_results["final_score"] if ahp_results else 0

        for r in range(grid_size):
            for c in range(grid_size):
                cell_probs = self._vary_probs(predicted_probs, r, c, grid_size)
                score = self._cell_safety_score(cell_probs)
                color = self._score_to_color(score)
                label = self._score_to_label(score)

                sw_lat = lat - half_span + r * cell_lat
                sw_lon = lon - half_span + c * cell_lon
                ne_lat = sw_lat + cell_lat
                ne_lon = sw_lon + cell_lon

                # Popup with cell details
                popup_html = (
                    f"<div style='color:#1a202c;font-family:Inter,sans-serif;min-width:160px;'>"
                    f"<b style='font-size:14px;'>{label}</b><br>"
                    f"<span style='font-size:22px;font-weight:800;color:{color};'>{score:.0f}</span>"
                    f"<span style='font-size:11px;color:#666;'> / 100</span><br>"
                    f"<hr style='margin:4px 0;border-color:#ddd;'>"
                )
                for k, v in cell_probs.items():
                    popup_html += f"<span style='font-size:11px;'>{k}: {v*100:.1f}%</span><br>"
                popup_html += "</div>"

                folium.Rectangle(
                    bounds=[[sw_lat, sw_lon], [ne_lat, ne_lon]],
                    color=color,
                    weight=1,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.45,
                    popup=folium.Popup(popup_html, max_width=220),
                    tooltip=f"{label} ({score:.0f})"
                ).add_to(m)

        # ── Center marker ──
        folium.Marker(
            location=[lat, lon],
            popup=f"<b>{city_name}</b><br>Overall: {overall_verdict} ({overall_score:.0f})",
            icon=folium.Icon(color="white", icon_color=self._score_to_color(overall_score),
                             icon="info-sign", prefix="glyphicon"),
            tooltip=city_name
        ).add_to(m)

        # ── Legend ──
        legend_items = [
            ("#2a9d8f", "Safe (75-100)"),
            ("#8ac926", "Mostly Safe (55-74)"),
            ("#e9c46a", "Caution (40-54)"),
            ("#f4a261", "Moderate Risk (25-39)"),
            ("#e76f51", "Hazardous (0-24)"),
        ]
        legend_html = (
            '<div style="position:fixed; bottom:50px; left:50px; width:180px; '
            'background:rgba(255,255,255,0.95); backdrop-filter:blur(5px); '
            'border-radius:10px; z-index:9999; font-size:13px; '
            'border:2px solid #5b3cc4; padding:14px; color:#1a202c; '
            'box-shadow:0 4px 12px rgba(0,0,0,0.25);">'
            '<b style="display:block;margin-bottom:8px;font-size:14px;">🛡️ Safety Legend</b>'
        )
        for color, lbl in legend_items:
            legend_html += (
                f'<div style="margin-bottom:4px;">'
                f'<i style="background:{color};width:14px;height:14px;float:left;'
                f'margin-right:8px;border-radius:3px;border:1px solid #444;"></i>'
                f'<span>{lbl}</span></div>'
            )
        legend_html += '</div>'
        m.get_root().html.add_child(folium.Element(legend_html))

        folium.LayerControl().add_to(m)
        self.logger.log("MAP", "Safety Map Complete",
                        f"Grid {grid_size}×{grid_size} rendered — overall {overall_verdict}.", "🏁")
        return m
