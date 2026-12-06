import sys
from core.pipeline_logger import PipelineLogger
from core.tif_loader import TifLoader

logger = PipelineLogger()
loader = TifLoader(logger)

stations_to_test = [
    ("Manali", 9),
    ("Darjeeling", 1),
    ("Darjeeling", 8),
    ("Ooty", 1),
    ("Ooty", 8),
    ("Munsyari", 9),
]

for city, month in stations_to_test:
    print(f"\n--- Loading {city} (Month {month}) ---", flush=True)
    img, snow_map, brightness_map, ndvi_map, cloud_mask, meta = loader.load_tif(city, month)
    if img is None:
        print(f"[FAIL] Failed to load {city} month {month}!", flush=True)
        for log in logger.logs[-3:]:
            print(f"  {log.stage} | {log.event}: {log.detail}", flush=True)
    else:
        print(f"[SUCCESS] Successfully loaded {city} month {month}! Size: {img.size}, Bands: {meta.get('num_bands')}", flush=True)

