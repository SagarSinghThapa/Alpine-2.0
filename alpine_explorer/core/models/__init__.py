"""
Alpine Explorer 2.0 Neural Models Package.

Modular components for the unified multispectral Swin Transformer architecture:
- MultispectralInputAdapter: Identity-preserving 1x1 Conv2d adapter (ARCH-01)
- SobelEdgeDetector: Replicate-padded spatial frequency filter (ARCH-02)
- MorphologicalRidgeOverride: Post-head ridge line snow-cloud override (ARCH-02)
- DEMPatchEncoder: 3-layer convolutional elevation projection (ARCH-02)
- TemporalEmbedding: Learned month embedding for seasonal context (ARCH-02)
- ElevationAwareGate: Soft elevation-season prior (ARCH-02)
- DeterministicMockSwinModel: Deterministic offline mock fallback
- MultispectralSwinTerrainClassifier: Unified model with strict raw logits (ARCH-01, ARCH-02, ARCH-03)
"""

from alpine_explorer.core.models.spectral_adapters import (
    MultispectralInputAdapter,
    reorder_superdove_to_canonical,
    SUPERDOVE_TO_CANONICAL_INDICES,
)
from alpine_explorer.core.models.ridge_detector import (
    SobelEdgeDetector,
    MorphologicalRidgeOverride,
)
from alpine_explorer.core.models.swin_multispectral import (
    MultispectralSwinTerrainClassifier,
    DEMPatchEncoder,
    TemporalEmbedding,
    ElevationAwareGate,
    DeterministicMockSwinModel,
    CLASS_NAMES,
    NUM_CLASSES,
    SNOW_IDX,
    CLOUD_IDX,
)

__all__ = [
    "MultispectralInputAdapter",
    "reorder_superdove_to_canonical",
    "SUPERDOVE_TO_CANONICAL_INDICES",
    "SobelEdgeDetector",
    "MorphologicalRidgeOverride",
    "MultispectralSwinTerrainClassifier",
    "DEMPatchEncoder",
    "TemporalEmbedding",
    "ElevationAwareGate",
    "DeterministicMockSwinModel",
    "CLASS_NAMES",
    "NUM_CLASSES",
    "SNOW_IDX",
    "CLOUD_IDX",
]
