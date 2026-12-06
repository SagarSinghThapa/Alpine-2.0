import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from PIL import Image
from core.tif_loader import TifLoader
from core.terrain_classifier import TerrainClassifier

class DummyLogger:
    def log(self, *args):
        # Drop the last arg which is the emoji
        print("LOG:", args[:-1])

loader = TifLoader(DummyLogger(), satellite_dir="satellite_data")
classifier = TerrainClassifier(DummyLogger())

def test_month(m):
    img, snow_score_map, brightness_map, ndvi_map, cloud_mask, meta = loader.load_tif("Manali", m)
    if not img: return
    probs = classifier.classify(img, "Manali", m, snow_score_map=snow_score_map, brightness_map=brightness_map, ndvi_map=ndvi_map, cloud_mask=cloud_mask)
    print(f"Month {m}: {probs}")

test_month(2)
test_month(6)
