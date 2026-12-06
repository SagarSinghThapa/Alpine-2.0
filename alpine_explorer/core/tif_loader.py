import os
import rasterio
from rasterio.windows import Window
from rasterio.enums import Resampling
import numpy as np
from PIL import Image
from config import (BAND_BLUE, BAND_GREEN, BAND_RED, BAND_RED_EDGE, BAND_NIR,
                    CLOUD_BRIGHTNESS_THRESH, CLOUD_FLATNESS_THRESH, CLOUD_SNOW_SCORE_UPPER, CLOUD_NDVI_UPPER)

def to_reflectance(band_raw, cap=10000.0, logger=None):
    """Safely convert raw uint16 band to float32 reflectance in [0, 1]."""
    band = band_raw.astype(np.float32)
    band = np.clip(band, 0.0, cap) / float(cap)
    if band.max() > 1.001 or band.min() < -0.001:
        if logger:
            logger.log("INGESTION", "Reflectance Warning",
                       f"Reflectance scaling outside [0,1]: max={band.max():.3f} min={band.min():.3f}", "⚠️")
    return band

def compute_cloud_mask(bands, bright_thresh=CLOUD_BRIGHTNESS_THRESH, flatness_thresh=CLOUD_FLATNESS_THRESH, ndvi_thresh=CLOUD_NDVI_UPPER, snow_score_upper=CLOUD_SNOW_SCORE_UPPER):
    """
    bands keys: 'B','G','R','NIR', optional 'RE' (float32 reflectance in [0,1])
    Returns uint8 mask: 1 = cloud, 0 = clear
    """
    stack = np.stack([bands['B'], bands['G'], bands['R'], bands['NIR']], axis=0)
    mean_brightness = np.mean(stack, axis=0)
    spectral_std = np.std(stack, axis=0)

    ndvi = (bands['NIR'] - bands['R']) / (bands['NIR'] + bands['R'] + 1e-6)

    # Compute snow score for spectral disambiguation (clouds are flat, snow has higher Green)
    g = bands['G']
    nir = bands['NIR']
    snow_index = (g - nir) / (g + nir + 1e-6)
    if 'RE' in bands:
        re = bands['RE']
        snow_index_re = (g - re) / (g + re + 1e-6)
        snow_score = 0.6 * snow_index + 0.4 * snow_index_re
    else:
        snow_score = snow_index

    # Clouds are bright, spectrally flat, have low NDVI, and low snow score
    cloud_mask = (
        (mean_brightness > bright_thresh) &
        (spectral_std < flatness_thresh) &
        (ndvi < ndvi_thresh) &
        (snow_score < snow_score_upper)
    )

    try:
        from scipy.ndimage import binary_closing, binary_opening
        cloud_mask = binary_closing(cloud_mask, structure=np.ones((3, 3)))
        cloud_mask = binary_opening(cloud_mask, structure=np.ones((2, 2)))
    except Exception:
        pass

    return cloud_mask.astype(np.uint8)


class TifLoader:
    # Himalayan elevation ceiling for DEM normalization (metres)
    DEM_MAX_ELEV = 6000.0

    def __init__(self, logger, satellite_dir="satellite_data"):
        self.logger = logger
        self.satellite_dir = satellite_dir

    def load_dem_tile(self, city_name, out_shape=(224, 224)):
        """Load a DEM GeoTIFF for the given city and return a normalized (H, W) float32 array.

        Looks for: satellite_data/{city_name.lower()}_dem.tif
        Falls back to a flat scalar plane derived from HILL_STATIONS elevation.

        Returns: (H, W) float32 in [0.0, 1.0]
        """
        from config import HILL_STATIONS
        dem_path = os.path.join(
            self.satellite_dir, f"{city_name.lower()}_dem.tif"
        )

        if os.path.exists(dem_path):
            try:
                with rasterio.open(dem_path) as src:
                    from rasterio.enums import Resampling
                    dem = src.read(
                        1,
                        out_shape=out_shape,
                        resampling=Resampling.bilinear,
                    ).astype(np.float32)
                dem = np.clip(dem, 0.0, self.DEM_MAX_ELEV) / self.DEM_MAX_ELEV
                self.logger.log("INGESTION", "DEM Loaded",
                                f"Tile: {os.path.basename(dem_path)}  "
                                f"range=[{dem.min():.3f}, {dem.max():.3f}]", "🏔️")
                return dem
            except Exception as e:
                self.logger.log("INGESTION", "DEM Error",
                                f"Failed to load {dem_path}: {e} — using scalar fallback", "⚠️")

        # Fallback: flat tile at station elevation
        station_elev = HILL_STATIONS.get(city_name, {}).get("elevation", 2000)
        scalar = min(station_elev / self.DEM_MAX_ELEV, 1.0)
        self.logger.log("INGESTION", "DEM Fallback",
                        f"No DEM tile found for {city_name}. "
                        f"Using station elevation scalar={scalar:.3f} ({station_elev}m)", "⚠️")
        return np.full(out_shape, scalar, dtype=np.float32)

    def load_tif(self, city_name, month):
        """Load a GeoTIFF and return (PIL RGB, snow_score_map, brightness_map, ndvi_map, cloud_mask, metadata)."""
        month_names = ["January", "February", "March", "April", "May", "June",
                       "July", "August", "September", "October", "November", "December"]
        month_abbrs = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
        month_idx = int(month) - 1
        month_abbr = month_abbrs[month_idx]
        month_str_name = month_names[month_idx]
        month_num = int(month)
        
        possible_filenames = [
            os.path.join(city_name.lower(), "2026", f"{month_num:02d}_{month_abbr}", f"{city_name.lower()}_{month_abbr}26_composite.tif"),
            os.path.join(city_name.lower(), "2025", f"{month_num:02d}_{month_abbr}", f"{city_name.lower()}_{month_abbr}25_composite.tif"),
            f"{city_name.lower()}_{month}.tif",
            os.path.join(city_name.lower(), f"{city_name.lower()}_{month}.tif"),
            f"{city_name}_{month_str_name}_2026.tif",
            f"{city_name}_{month_str_name}_2025.tif",
        ]
        
        filepath = None
        loaded_filename = None
        for fn in possible_filenames:
            check_path = os.path.join(self.satellite_dir, fn)
            if os.path.exists(check_path):
                filepath = check_path
                loaded_filename = fn
                break

        if not filepath:
            self.logger.log("INGESTION", "Missing File",
                            f"Could not find any .tif for {city_name} Month {month}. Falling back to Demo Mode.", "⚠️")
            return None, None, None, None, None, {"source": "Fallback Generator", "resolution": "Simulated"}

        self.logger.log("INGESTION", "File Found", f"Loading real imagery: {loaded_filename}...", "🌍")
        
        try:
            with rasterio.open(filepath) as src:
                out_shape = (224, 224)
                num_bands = src.count
                self.logger.log("INGESTION", "Band Info",
                                f"GeoTIFF contains {num_bands} bands (need >={max(BAND_BLUE, BAND_GREEN, BAND_RED, BAND_RED_EDGE, BAND_NIR)} for SNOW_SCORE+NDVI).", "📡")
                
                # ── Read bands (using windowed extraction for large rasters to avoid gigabyte IO) ──
                if src.width > 2000 and src.height > 2000:
                    win_size = min(src.width, src.height, 4000)
                    off_x = (src.width - win_size) // 2
                    off_y = (src.height - win_size) // 2
                    window = Window(off_x, off_y, win_size, win_size)
                    raw_bands = src.read(window=window, out_shape=(num_bands, out_shape[0], out_shape[1]), resampling=Resampling.bilinear)
                else:
                    raw_bands = src.read(out_shape=(num_bands, out_shape[0], out_shape[1]), resampling=Resampling.bilinear)
                
                # ── Read RGB correctly based on band count ──
                if num_bands == 8:
                    b_idx, g_idx, r_idx = 1, 3, 5  # 0-indexed for bands 2, 4, 6
                elif num_bands >= 3:
                    b_idx, g_idx, r_idx = 0, 1, 2  # 0-indexed for bands 1, 2, 3
                else:
                    b_idx = g_idx = r_idx = 0
                
                b = raw_bands[b_idx]
                g = raw_bands[g_idx]
                r = raw_bands[r_idx]
                
                img_array = np.dstack((r, g, b))
                if img_array.max() > 255:
                    img_array = np.clip(img_array, 0, 10000)
                    img_array = (img_array / 10000.0 * 255).astype(np.uint8)
                else:
                    img_array = img_array.astype(np.uint8)
                
                img = Image.fromarray(img_array, mode='RGB')
                
                # ── Read spectral bands for index computation ──
                has_full_bands = (num_bands >= max(BAND_BLUE, BAND_GREEN, BAND_RED, BAND_RED_EDGE, BAND_NIR))

                snow_score_map = None
                brightness_map = None
                ndvi_map = None
                cloud_mask = None

                if has_full_bands:
                    b_raw   = raw_bands[BAND_BLUE - 1]
                    g_raw   = raw_bands[BAND_GREEN - 1]
                    r_raw   = raw_bands[BAND_RED - 1]
                    re_raw  = raw_bands[BAND_RED_EDGE - 1]
                    nir_raw = raw_bands[BAND_NIR - 1]

                    blue_band  = to_reflectance(b_raw, logger=self.logger)
                    green_band = to_reflectance(g_raw, logger=self.logger)
                    red_band   = to_reflectance(r_raw, logger=self.logger)
                    re_band    = to_reflectance(re_raw, logger=self.logger)
                    nir_band   = to_reflectance(nir_raw, logger=self.logger)

                    # ── NDVI: (B8 - B6) / (B8 + B6 + 1e-6) ──
                    ndvi_map = (nir_band - red_band) / (nir_band + red_band + 1e-6)
                    self.logger.log("INGESTION", "NDVI Computed",
                                    f"NDVI range: [{ndvi_map.min():.3f}, {ndvi_map.max():.3f}], mean={ndvi_map.mean():.3f}", "🌿")

                    # ── SNOW_INDEX: (B3 - B8) / (B3 + B8 + 1e-6) ──
                    snow_index = (green_band - nir_band) / (green_band + nir_band + 1e-6)
                    snow_index_re = (green_band - re_band) / (green_band + re_band + 1e-6)

                    snow_score_map = 0.6 * snow_index + 0.4 * snow_index_re
                    self.logger.log("INGESTION", "Snow Score Computed",
                                    f"Score range: [{snow_score_map.min():.3f}, {snow_score_map.max():.3f}], mean={snow_score_map.mean():.3f}", "🧊")

                    # ── BRIGHTNESS: (B2 + B3 + B6) / 3 ──
                    brightness_map = (blue_band + green_band + red_band) / 3.0
                    self.logger.log("INGESTION", "Brightness Computed",
                                    f"Brightness mean={brightness_map.mean():.3f}", "☀️")

                    # ── Robust Cloud Masking ──
                    bands_dict = {
                        'B': blue_band,
                        'G': green_band,
                        'R': red_band,
                        'RE': re_band,
                        'NIR': nir_band
                    }
                    cloud_mask = compute_cloud_mask(bands_dict)

                    cloud_pct = cloud_mask.sum() / float(cloud_mask.size) * 100.0
                    self.logger.log("INGESTION", "Cloud Mask",
                                    f"Flagged {cloud_pct:.1f}% pixels as cloud/noise", "☁️")


                else:
                    self.logger.log("INGESTION", "Spectral Fallback",
                                    f"Only {num_bands} bands available — using pseudo indices from RGB.", "⚠️")
                    gray = np.mean(img_array.astype(np.float32), axis=2) / 255.0
                    brightness_map = gray
                    snow_score_map = ((gray) * 2.0 - 1.0).astype(np.float32)
                    
                    g_f = img_array[:, :, 1].astype(np.float32) / 255.0
                    r_f = img_array[:, :, 0].astype(np.float32) / 255.0
                    ndvi_map = (g_f - r_f) / (g_f + r_f + 1e-6)
                    
                    diff_rg = np.abs(img_array[:, :, 0].astype(np.float32) - img_array[:, :, 1].astype(np.float32)) / 255.0
                    diff_gb = np.abs(img_array[:, :, 1].astype(np.float32) - img_array[:, :, 2].astype(np.float32)) / 255.0
                    cloud_mask = ((brightness_map > 0.70) & (diff_rg < 0.08) & (diff_gb < 0.08)).astype(np.uint8)
                
                metadata = {
                    "source": "Local GeoTIFF",
                    "width": src.width,
                    "height": src.height,
                    "crs": str(src.crs),
                    "num_bands": num_bands,
                    "snow_bands": "B3/B8, B3/B7" if has_full_bands else "Pseudo-RGB",
                    "ndvi_bands": "B8/B6" if has_full_bands else "Pseudo-RGB",
                    "cloud_masked": True
                }
                
                self.logger.log("INGESTION", "Load Complete",
                                "Successfully decoded GeoTIFF, computed indices, generated cloud mask.", "✅")
                return img, snow_score_map, brightness_map, ndvi_map, cloud_mask, metadata
                
        except Exception as e:
            self.logger.log("INGESTION", "Load Error", f"Failed to ingest {loaded_filename}: {e}", "❌")
            return None, None, None, None, None, {"source": "Fallback Generator", "resolution": "Simulated"}

