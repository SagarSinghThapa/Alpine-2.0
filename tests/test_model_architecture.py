"""
Comprehensive 11-Test Architectural Verification Suite for Alpine Explorer 2.0.

Validates requirements ARCH-01, ARCH-02, ARCH-03 and decisions D-01 through D-16
defined in Plan 06-02 and 06-VALIDATION.md:
- TEST-01: Multi-Band Ingestion (3, 4, 8 channels -> strictly shape (B, 6))
- TEST-02: Identity at Step 0 (x_adapted == x[:, :3])
- TEST-03: Trainable Parameter Gradient Flow (non-null finite gradients)
- TEST-04: Backbone Freezing Verification (stages 0 & 1 receive zero / None gradients)
- TEST-05: DEM Bypass Degradation (dem=None sets dem_used=False, dem_gate=0.0)
- TEST-06: Temporal Bypass Degradation (month=None executes neutral prior)
- TEST-07: Morphological Ridge Override (sharp ridge boosts snow and penalizes cloud)
- TEST-08: Gradient Checkpointing (backward completes and forward matches within 1e-5)
- TEST-09: Strict Raw Logit Contract (unnormalized logits, valid predict_proba & predict)
- TEST-10: Offline Mock Fallback (graceful fallback to DeterministicMockSwinModel)
- TEST-11: Brownfield Asset Preservation (human_review_v2_frozen.csv and best_model.pt)
"""

import hashlib
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F

from alpine_explorer.core.ground_truth_manager import CanonicalClass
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
from alpine_explorer.core.terrain_classifier import SwinTerrainHead


@pytest.fixture(scope="module")
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


# ─────────────────────────────────────────────────────────────────────────────
# TEST-01: Multi-Band Ingestion (ARCH-01, D-01, D-03)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("channels", [3, 4, 8])
def test_multiband_ingestion_shapes(channels: int):
    """Verifies that 3, 4, and 8-channel inputs produce strictly (B, 6) logit tensors."""
    model = MultispectralSwinTerrainClassifier(in_channels=channels)
    x = torch.randn(2, channels, 224, 224)
    logits, diag = model(x)

    assert logits.shape == (2, 6), f"Expected shape (2, 6), got {logits.shape}"
    assert isinstance(diag, dict), "Diagnostics must be a dictionary"
    assert "spectral_gate" in diag
    assert "dem_used" in diag
    assert "is_ridge" in diag
    assert "elevation_prior" in diag


# ─────────────────────────────────────────────────────────────────────────────
# TEST-02: Identity at Step 0 (ARCH-01, D-02, D-04)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("channels", [3, 4, 8])
def test_identity_at_step_zero(channels: int):
    """Verifies that at initialization (step 0), x_adapted == x[:, :3] with exact equality."""
    model = MultispectralSwinTerrainClassifier(in_channels=channels)
    x = torch.randn(2, channels, 224, 224)

    x_adapted, diag = model.spectral_adapter(x)
    assert torch.equal(x_adapted, x[:, :3, :, :]), (
        f"Step 0 identity violated for {channels} channels: "
        f"max diff = {(x_adapted - x[:, :3, :, :]).abs().max()}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# TEST-03: Trainable Parameter Gradient Flow (D-09, D-12)
# ─────────────────────────────────────────────────────────────────────────────

def test_trainable_parameter_gradient_flow():
    """
    Verifies that backward pass generates non-null, finite gradients across all
    trainable parameters (adapter, DEM encoder, Swin stages 2-3, LayerNorm, head).
    """
    model = MultispectralSwinTerrainClassifier(
        in_channels=4, frozen_stages=2, gradient_checkpointing=False
    )
    x = torch.randn(2, 4, 224, 224, requires_grad=True)
    dem = torch.randn(2, 1, 224, 224, requires_grad=True)
    month = 1

    logits, _ = model(x, dem=dem, month=month)
    loss = logits.sum()
    loss.backward()

    # 1. Adapter weights
    assert model.spectral_adapter.adapter_conv.weight.grad is not None, "adapter conv grad is None"
    assert torch.isfinite(model.spectral_adapter.adapter_conv.weight.grad).all(), "adapter conv grad is not finite"
    assert model.spectral_adapter.spectral_gate.grad is not None, "spectral gate grad is None"
    assert torch.isfinite(model.spectral_adapter.spectral_gate.grad).all(), "spectral gate grad is not finite"

    # 2. DEM encoder and gate
    for name, p in model.dem_encoder.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"DEM encoder {name} grad is None"
            assert torch.isfinite(p.grad).all(), f"DEM encoder {name} grad is not finite"
    assert model.dem_gate.grad is not None, "dem_gate grad is None"
    assert torch.isfinite(model.dem_gate.grad).all(), "dem_gate grad is not finite"

    # 3. Temporal embedding
    assert model.temporal_embedding.embedding.weight.grad is not None, "temporal embedding grad is None"
    assert torch.isfinite(model.temporal_embedding.embedding.weight.grad).all()

    # 4. Swin stages 2 & 3
    if hasattr(model.backbone, "encoder") and hasattr(model.backbone.encoder, "layers"):
        for stage_idx in [2, 3]:
            for name, p in model.backbone.encoder.layers[stage_idx].named_parameters():
                assert p.requires_grad is True, f"Stage {stage_idx} parameter {name} should be trainable"
                assert p.grad is not None, f"Stage {stage_idx} parameter {name} grad is None"
                assert torch.isfinite(p.grad).all(), f"Stage {stage_idx} parameter {name} grad is not finite"

    # 5. LayerNorm
    if hasattr(model.backbone, "layernorm"):
        for name, p in model.backbone.layernorm.named_parameters():
            assert p.requires_grad is True
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()

    # 6. Classification MLP head
    for name, p in model.norm.named_parameters():
        assert p.grad is not None, f"norm {name} grad is None"
        assert torch.isfinite(p.grad).all()
    for name, p in model.fc1.named_parameters():
        assert p.grad is not None, f"fc1 {name} grad is None"
        assert torch.isfinite(p.grad).all()
    for name, p in model.fc2.named_parameters():
        assert p.grad is not None, f"fc2 {name} grad is None"
        assert torch.isfinite(p.grad).all()


# ─────────────────────────────────────────────────────────────────────────────
# TEST-04: Backbone Freezing Verification (ARCH-01, D-09)
# ─────────────────────────────────────────────────────────────────────────────

def test_backbone_freezing():
    """
    Verifies that Swin patch embeddings, Stage 0, and Stage 1 parameters have
    requires_grad == False and strictly receive no gradients.
    """
    model = MultispectralSwinTerrainClassifier(in_channels=3, frozen_stages=2)
    x = torch.randn(2, 3, 224, 224)
    logits, _ = model(x)
    loss = logits.sum()
    loss.backward()

    # Embeddings
    if hasattr(model.backbone, "embeddings"):
        for name, p in model.backbone.embeddings.named_parameters():
            assert p.requires_grad is False, f"Embedding parameter {name} should have requires_grad=False"
            assert p.grad is None, f"Embedding parameter {name} received non-None gradient"

    # Stage 0 and Stage 1
    if hasattr(model.backbone, "encoder") and hasattr(model.backbone.encoder, "layers"):
        for stage_idx in [0, 1]:
            for name, p in model.backbone.encoder.layers[stage_idx].named_parameters():
                assert p.requires_grad is False, f"Stage {stage_idx} parameter {name} should have requires_grad=False"
                assert p.grad is None, f"Stage {stage_idx} parameter {name} received non-None gradient"


# ─────────────────────────────────────────────────────────────────────────────
# TEST-05: DEM Bypass Degradation (ARCH-02, D-06)
# ─────────────────────────────────────────────────────────────────────────────

def test_dem_bypass_degradation():
    """
    Verifies that passing dem=None bypasses the DEM encoder (0 added tokens),
    records dem_used=False, dem_gate=0.0, and executes without exception.
    """
    model = MultispectralSwinTerrainClassifier()
    x = torch.randn(2, 3, 224, 224)

    # Bypass mode
    logits_no_dem, diag_no_dem = model(x, dem=None)
    assert logits_no_dem.shape == (2, 6)
    assert diag_no_dem["dem_used"] is False
    assert diag_no_dem["dem_gate"] == 0.0

    # Active mode
    dem = torch.randn(2, 1, 224, 224)
    logits_dem, diag_dem = model(x, dem=dem)
    assert logits_dem.shape == (2, 6)
    assert diag_dem["dem_used"] is True
    assert diag_dem["dem_gate"] > 0.0


# ─────────────────────────────────────────────────────────────────────────────
# TEST-06: Temporal Bypass Degradation (ARCH-02, D-08)
# ─────────────────────────────────────────────────────────────────────────────

def test_temporal_bypass_degradation():
    """
    Verifies that month=None executes neutral prior without exception,
    and valid months apply appropriate seasonal elevation priors.
    """
    model = MultispectralSwinTerrainClassifier()
    x = torch.randn(2, 3, 224, 224)

    # Neutral bypass
    logits_no_month, diag_no_month = model(x, month=None)
    assert logits_no_month.shape == (2, 6)
    assert diag_no_month["elevation_prior"]["season"] == "unknown"
    assert diag_no_month["elevation_prior"]["prior_effect"] == 0.0
    assert diag_no_month["elevation_prior"]["elev_boost"] == 0.0

    # Winter month (January = 1)
    logits_jan, diag_jan = model(x, month=1)
    assert diag_jan["elevation_prior"]["season"] == "winter"
    assert diag_jan["elevation_prior"]["prior_effect"] > 0.0
    assert diag_jan["elevation_prior"]["elev_boost"] > 0.0

    # Summer month (July = 7)
    logits_jul, diag_jul = model(x, month=7)
    assert diag_jul["elevation_prior"]["season"] == "summer"
    assert diag_jul["elevation_prior"]["prior_effect"] < 0.0
    assert diag_jul["elevation_prior"]["elev_boost"] < 0.0


# ─────────────────────────────────────────────────────────────────────────────
# TEST-07: Morphological Ridge Override (ARCH-02, D-05)
# ─────────────────────────────────────────────────────────────────────────────

def test_morphological_ridge_override():
    """
    Verifies that a sharp geological ridge fracture patch triggers snow boost
    and cloud penalty, while a diffuse cloud patch receives zero adjustment.
    """
    model = MultispectralSwinTerrainClassifier()
    snow_idx = SNOW_IDX
    cloud_idx = CLOUD_IDX

    # 1. Diffuse bright cloud deck (high brightness 0.85, flat/diffuse gradient energy ~0.0001)
    diffuse_cloud = torch.full((1, 3, 224, 224), 0.85)

    # 2. Sharp bright snow ridge (high brightness 0.80, sharp high-frequency edges >= 0.15)
    sharp_ridge = torch.full((1, 3, 224, 224), 0.20)
    for i in range(0, 224, 16):
        sharp_ridge[:, :, i:i + 8, :] = 0.90

    images = torch.cat([diffuse_cloud, sharp_ridge], dim=0)
    initial_logits = torch.zeros((2, 6))

    adjusted_logits, diag = model.ridge_override(initial_logits, images)

    # Sample 0 (Diffuse cloud): must NOT be detected as ridge
    assert not diag["is_ridge"][0].item(), "Diffuse cloud must not trigger ridge override"
    assert diag["ridge_boost"][0].item() == 0.0, "Diffuse cloud must receive 0 ridge boost"
    assert torch.equal(adjusted_logits[0], initial_logits[0]), "Diffuse cloud logits must remain untouched"

    # Sample 1 (Sharp ridge): MUST trigger ridge override
    assert diag["is_ridge"][1].item(), "Sharp ridge must trigger ridge override"
    assert diag["ridge_boost"][1].item() > 0.0, "Sharp ridge must receive positive boost"
    assert adjusted_logits[1, snow_idx].item() > initial_logits[1, snow_idx].item(), "Snow logit must be boosted"
    assert adjusted_logits[1, cloud_idx].item() < initial_logits[1, cloud_idx].item(), "Cloud logit must be penalized"

    # Other classes (0, 2, 3, 4) must remain strictly unchanged
    for c in [0, 2, 3, 4]:
        assert adjusted_logits[1, c].item() == initial_logits[1, c].item()


# ─────────────────────────────────────────────────────────────────────────────
# TEST-08: Gradient Checkpointing (D-10)
# ─────────────────────────────────────────────────────────────────────────────

def test_gradient_checkpointing():
    """
    Verifies that gradient checkpointing forward output matches non-checkpointed
    output within 1e-5, and backward pass executes without error.
    """
    model = MultispectralSwinTerrainClassifier(gradient_checkpointing=False)
    x = torch.randn(2, 3, 224, 224)

    # Forward consistency in eval mode
    model.eval()
    with torch.no_grad():
        logits_no_cp, _ = model(x)

    model.set_gradient_checkpointing(True)
    with torch.no_grad():
        logits_cp, _ = model(x)

    assert torch.allclose(logits_no_cp, logits_cp, atol=1e-5), (
        f"Checkpointing output mismatch: max diff = {(logits_no_cp - logits_cp).abs().max()}"
    )

    # Backward pass in train mode
    model.train()
    x_train = torch.randn(2, 3, 224, 224, requires_grad=True)
    logits_train, _ = model(x_train)
    loss = logits_train.sum()
    loss.backward()

    assert model.fc2.weight.grad is not None, "fc2.weight.grad is None after checkpointed backward"
    assert torch.isfinite(model.fc2.weight.grad).all(), "fc2.weight.grad is not finite"


# ─────────────────────────────────────────────────────────────────────────────
# TEST-09: Strict Raw Logit Contract (ARCH-03, D-13, D-14, D-16)
# ─────────────────────────────────────────────────────────────────────────────

def test_strict_raw_logit_contract():
    """
    Verifies:
    1. forward() outputs raw unnormalized logits (sum != 1.0, ZERO embedded softmax)
    2. predict_proba() returns softmax probabilities summing strictly to 1.0
    3. predict() returns canonical class string labels from CanonicalClass
    """
    model = MultispectralSwinTerrainClassifier()
    x = torch.randn(4, 3, 224, 224)

    # 1. Raw logits
    logits, diag = model(x)
    assert logits.shape == (4, 6)
    sums = logits.sum(dim=1)
    assert not torch.allclose(sums, torch.ones(4), atol=1e-2), (
        "forward() appears to return probabilities; sum is near 1.0 violating ARCH-03!"
    )

    # 2. predict_proba()
    probs = model.predict_proba(x)
    assert probs.shape == (4, 6)
    assert torch.allclose(probs.sum(dim=1), torch.ones(4), atol=1e-5), "predict_proba() does not sum to 1.0"
    assert (probs >= 0.0).all() and (probs <= 1.0).all(), "predict_proba() contains values outside [0, 1]"

    # 3. predict()
    preds = model.predict(x)
    assert len(preds) == 4
    canonical_values = {c.value for c in CanonicalClass}
    for p in preds:
        assert p in canonical_values, f"Prediction '{p}' is not a valid CanonicalClass string"


# ─────────────────────────────────────────────────────────────────────────────
# TEST-10: Offline Mock Fallback (D-11)
# ─────────────────────────────────────────────────────────────────────────────

def test_offline_mock_fallback(monkeypatch):
    """
    Verifies that initializing with an invalid or unreachable backbone name
    falls back cleanly to DeterministicMockSwinModel, allowing forward passes.
    """
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    model_mock = MultispectralSwinTerrainClassifier(
        backbone_name="nonexistent/fake-backbone-offline-mock-test"
    )
    assert isinstance(model_mock.backbone, DeterministicMockSwinModel), (
        f"Expected DeterministicMockSwinModel, got {type(model_mock.backbone)}"
    )

    x = torch.randn(2, 3, 224, 224)
    logits, diag = model_mock(x)
    assert logits.shape == (2, 6)
    assert isinstance(diag, dict)

    probs = model_mock.predict_proba(x)
    assert probs.shape == (2, 6)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5)

    preds = model_mock.predict(x)
    assert len(preds) == 2


# ─────────────────────────────────────────────────────────────────────────────
# TEST-11: Brownfield Asset Preservation
# ─────────────────────────────────────────────────────────────────────────────

def test_brownfield_asset_preservation(repo_root: Path):
    """
    Verifies cryptographic immutability of brownfield assets:
    1. human_review_v2_frozen.csv SHA256 checksum matches f63e0bcb...
    2. Phase 6.4 baseline checkpoint B file size equals 113,121,306 bytes.
    """
    # 1. Frozen CSV checksum
    frozen_csv = (
        repo_root
        / "alpine_explorer"
        / "scratch"
        / "phase7"
        / "human_review_v2_frozen.csv"
    )
    assert frozen_csv.exists(), f"Frozen review CSV missing at {frozen_csv}"

    hasher = hashlib.sha256()
    with open(frozen_csv, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    actual_sha256 = hasher.hexdigest().lower()
    expected_sha256 = "f63e0bcb028d291b690a5d2b5cb8001312ecc4233c0f9298fbaff899bcca65bf"

    assert actual_sha256 == expected_sha256, (
        f"SHA256 mismatch for human_review_v2_frozen.csv: {actual_sha256} != {expected_sha256}"
    )

    # 2. Baseline Checkpoint B byte size
    checkpoint_b = (
        repo_root
        / "alpine_explorer"
        / "scratch"
        / "phase6_4"
        / "checkpoints_b"
        / "best_model.pt"
    )
    assert checkpoint_b.exists(), f"Phase 6.4 checkpoint B missing at {checkpoint_b}"
    actual_size = checkpoint_b.stat().st_size
    expected_size = 113_121_306

    assert actual_size == expected_size, (
        f"Phase 6.4 checkpoint B size mismatch: {actual_size} != {expected_size} bytes"
    )
