import numpy as np
from PIL import Image
from config import TERRAIN_COLORS

class SatelliteDataPipeline:
    def __init__(self, logger):
        self.logger = logger

    def fetch_image(self, city_name, month, expected_distribution):
        """Fetch satellite imagery, spectral indices, and DEM tile.

        Returns: (PIL Image, snow_score_map, brightness_map, ndvi_map,
                  cloud_mask, metadata dict, dem_map)

        dem_map: (224, 224) float32 in [0, 1], normalized DEM.
                 Falls back to a flat scalar if no DEM GeoTIFF exists.
        """
        self.logger.log("INGESTION", "File Request",
                        f"Loading satellite data for {city_name} (Month {month})...", "🛰️")

        from core.tif_loader import TifLoader
        loader = TifLoader(self.logger)
        img, snow_score_map, brightness_map, ndvi_map, cloud_mask, metadata = loader.load_tif(city_name, month)

        if img is None:
            self.logger.log("INGESTION", "Fetch Failed",
                            "No valid TIF file found. Analysis aborted.", "🛑")
            return None, None, None, None, None, None, None

        # ── Load DEM tile (always succeeds — falls back to scalar) ──
        dem_map = loader.load_dem_tile(city_name)

        self.logger.log("INGESTION", "Fetch Complete",
                        f"Imagery loaded (Snow Score {'✓' if snow_score_map is not None else '✗'}, "
                        f"Brightness {'✓' if brightness_map is not None else '✗'}, "
                        f"NDVI {'✓' if ndvi_map is not None else '✗'}, "
                        f"Cloud Mask {'✓' if cloud_mask is not None else '✗'}, "
                        f"DEM {'✓' if dem_map is not None else '✗'}).", "🖼️")
        return img, snow_score_map, brightness_map, ndvi_map, cloud_mask, metadata, dem_map


