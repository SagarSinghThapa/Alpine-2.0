import numpy as np

# ── Band Configuration (Planet 8-band SuperDove) ──
# 1-indexed mapping for PlanetScope SuperDove
BAND_BLUE      = 2   # Blue (~490nm)      — used for BRIGHTNESS
BAND_GREEN     = 3   # Green I (~531nm)   — used for SNOW_INDEX numerator, BRIGHTNESS
BAND_RED       = 6   # Red (~665nm)       — used for NDVI, BRIGHTNESS
BAND_RED_EDGE  = 7   # Red Edge (~705nm)  — used for SNOW_INDEX_RE denominator
BAND_NIR       = 8   # NIR (~865nm)       — used for NDVI, SNOW_INDEX denominator

SNOW_INDEX_WEIGHT = 0.6
SNOW_INDEX_RE_WEIGHT = 0.4
# Lowered thresholds: Green-NIR drop for snow is much smaller than Green-SWIR
FINAL_SNOW_THRESHOLD = -0.05  # More permissive for snow
BRIGHTNESS_THRESHOLD = 0.35   # Restore to 0.35 to catch more features
NDVI_THRESHOLD = 0.3
ELEVATION_PRIOR_WEIGHT = 0.3

# ── Cloud Masking & Gating Thresholds (pre-processing) ──
CLOUD_BRIGHTNESS_THRESH = 0.30  # Brightness threshold for cloud candidate pixels in PlanetScope reflectance
CLOUD_FLATNESS_THRESH = 0.08    # Spectral flatness (std across bands) threshold
CLOUD_NDVI_UPPER = 0.22         # NDVI upper bound for clouds
CLOUD_SNOW_SCORE_UPPER = 0.02   # Snow score threshold bound for clouds (keeps snow separate)
MAX_CLOUD_FRACTION = 0.70       # AHP threshold: return DATA_INSUFFICIENT if >70% cloud coverage

# ── Elevation-Aware Gate (Ridge-Line Override) ──
ELEVATION_THRESHOLD = 1800        # metres: above this, reduce snow-cloud penalty
ELEVATION_PENALTY_REDUCTION = 0.60  # 60% reduction in confusion penalty above threshold
RIDGE_SOBEL_THRESHOLD = 0.15      # Sobel gradient magnitude for sharp-edge detection
RIDGE_ELEVATION_CONTOUR = 2050    # metres: elevation contour for ridge-line override
WINTER_MONTHS = [1, 2, 12]        # months with strong seasonal snow priors
SUMMER_MONTHS = [5, 6, 7, 8, 9]   # months where snow is near-zero at ≤3000m

# Seasonal snow prior strength per month [0.0 = no snow expected, 1.0 = peak snow]
# Used to scale the Elevation-Aware Gate and pixel-level Sobel overrides
SEASONAL_SNOW_PRIOR = {
    1: 1.0,   # January — peak snow
    2: 0.9,   # February — heavy snow
    3: 0.6,   # March — moderate snow
    4: 0.3,   # April — melting
    5: 0.05,  # May — rare at ≤3000m
    6: 0.0,   # June — monsoon, no snow
    7: 0.0,   # July — monsoon
    8: 0.0,   # August — monsoon
    9: 0.0,   # September — monsoon ending
    10: 0.1,  # October — early accumulation possible
    11: 0.4,  # November — pre-winter
    12: 0.8,  # December — winter onset
}

# ── Hill Station Database ──
HILL_STATIONS = {
    "Manali": {
        "lat": 32.2396, "lon": 77.1887, "elevation": 2050, "state": "Himachal Pradesh", "emoji": "🏔️", "can_snow": True,
        "snow_susceptibility": 1.0,  # Western Himalayas — heavy snowfall region
        "baselines": {
            1:  {"forest": 0.18, "snow_ice": 0.50, "water": 0.08, "urban": 0.07, "barren": 0.10, "cloud": 0.07},
            6:  {"forest": 0.45, "snow_ice": 0.05, "water": 0.10, "urban": 0.10, "barren": 0.10, "cloud": 0.20},
            8:  {"forest": 0.35, "snow_ice": 0.02, "water": 0.18, "urban": 0.08, "barren": 0.12, "cloud": 0.25},
            "default": {"forest": 0.35, "snow_ice": 0.15, "water": 0.12, "urban": 0.10, "barren": 0.13, "cloud": 0.15}
        }
    },
    "Shimla": {
        "lat": 31.1048, "lon": 77.1734, "elevation": 2276, "state": "Himachal Pradesh", "emoji": "🌲", "can_snow": True,
        "snow_susceptibility": 0.7,   # Western Himalayas — moderate snowfall
        "baselines": {
            6:  {"forest": 0.50, "snow_ice": 0.00, "water": 0.08, "urban": 0.17, "barren": 0.08, "cloud": 0.17},
            "default": {"forest": 0.42, "snow_ice": 0.08, "water": 0.12, "urban": 0.13, "barren": 0.10, "cloud": 0.15}
        }
    },
    "Munsyari": {
        "lat": 30.0668, "lon": 80.2381, "elevation": 2200, "state": "Uttarakhand", "emoji": "⛰️", "can_snow": True,
        "snow_susceptibility": 1.0,   # Western Himalayas — heavy snowfall region
        "baselines": {
            1:  {"forest": 0.18, "snow_ice": 0.53, "water": 0.05, "urban": 0.06, "barren": 0.10, "cloud": 0.08},
            8:  {"forest": 0.32, "snow_ice": 0.03, "water": 0.25, "urban": 0.06, "barren": 0.09, "cloud": 0.25},
            "default": {"forest": 0.35, "snow_ice": 0.18, "water": 0.12, "urban": 0.07, "barren": 0.10, "cloud": 0.18}
        }
    },
    "Darjeeling": {
        "lat": 27.0360, "lon": 88.2627, "elevation": 2042, "state": "West Bengal", "emoji": "🍵", "can_snow": True,
        "snow_susceptibility": 0.05,  # Eastern Himalayas — snow extremely rare at town elevation
        "baselines": {
            1:  {"forest": 0.40, "snow_ice": 0.01, "water": 0.10, "urban": 0.14, "barren": 0.10, "cloud": 0.25},
            8:  {"forest": 0.35, "snow_ice": 0.00, "water": 0.18, "urban": 0.12, "barren": 0.08, "cloud": 0.27},
            "default": {"forest": 0.42, "snow_ice": 0.01, "water": 0.12, "urban": 0.15, "barren": 0.10, "cloud": 0.20}
        }
    },
    "Ooty": {
        "lat": 11.4102, "lon": 76.6950, "elevation": 2240, "state": "Tamil Nadu", "emoji": "🌿", "can_snow": False,
        "snow_susceptibility": 0.0,   # Tropical — snow physically impossible
        "baselines": {
            "default": {"forest": 0.48, "snow_ice": 0.00, "water": 0.17, "urban": 0.13, "barren": 0.08, "cloud": 0.14}
        }
    }
}

for city in HILL_STATIONS.values():
    b = city["baselines"]
    default = b.pop("default")
    for m in range(1, 13):
        if m not in b:
            b[m] = default

TERRAIN_CLASSES = ["forest", "snow_ice", "water", "urban", "barren", "cloud"]
NUM_CLASSES = len(TERRAIN_CLASSES)

TERRAIN_COLORS = {
    "forest":   "#2d6a4f",
    "snow_ice": "#a8dadc",
    "water":    "#457b9d",
    "urban":    "#e9c46a",
    "barren":   "#6c584c",
    "cloud":    "#b0bec5"
}

AHP_MATRIX = np.array([
    [1.0, 2.0, 3.0, 4.0],
    [0.5, 1.0, 2.0, 3.0],
    [0.333, 0.5, 1.0, 2.0],
    [0.25, 0.333, 0.5, 1.0]
])

SCORE_THRESHOLDS = {
    "SAFE": (70, 100, "🟢"),
    "CAUTION": (40, 69, "🟡"),
    "HAZARDOUS": (0, 39, "🔴")
}

VERDICT_MAP = {
    "SAFE": "#2a9d8f",
    "CAUTION": "#e9c46a",
    "HAZARDOUS": "#e76f51"
}

SWIN_MODEL_NAME = "microsoft/swin-tiny-patch4-window7-224"

# ── Loss weights for Weighted Cross-Entropy ──
# Base weight for snow_ice (DynamicFocalLoss adjusts this contextually)
CLASS_WEIGHTS = [1.0, 2.0, 1.0, 1.0, 1.0, 1.0]
