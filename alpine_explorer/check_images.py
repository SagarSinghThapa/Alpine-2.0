import os
import rasterio
import numpy as np
import hashlib

def get_hash(path):
    if not os.path.exists(path):
        return "File not found"
    with open(path, "rb") as f:
        return hashlib.md5(f.read(1000000)).hexdigest()

p1 = "satellite_data/manali/2026/01_jan/manali_jan26_composite.tif"
p6 = "satellite_data/manali/2026/06_jun/manali_jun26_composite.tif"

print("manali_1 composite hash:", get_hash(p1))
print("manali_6 composite hash:", get_hash(p6))

if os.path.exists(p1):
    with rasterio.open(p1) as s1:
        m1 = s1.read(1).mean()
    print(f"Manali 1 R-Mean: {m1:.2f}")

if os.path.exists(p6):
    with rasterio.open(p6) as s2:
        m2 = s2.read(1).mean()
    print(f"Manali 6 R-Mean: {m2:.2f}")
