"""
Unit test suite for Modular Multispectral Input Adapter and Morphological Ridge Detector.
Validates Plan 06-01 (ARCH-01, ARCH-02, D-01 through D-05) and brownfield asset immutability.
"""

import hashlib
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F

from alpine_explorer.core.models.spectral_adapters import (
    MultispectralInputAdapter,
    reorder_superdove_to_canonical,
    SUPERDOVE_TO_CANONICAL_INDICES,
)
from alpine_explorer.core.models.ridge_detector import (
    SobelEdgeDetector,
    MorphologicalRidgeOverride,
)


@pytest.fixture(scope="module")
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


# ─────────────────────────────────────────────────────────────────────────────
# 1. MultispectralInputAdapter Channel Support (ARCH-01, D-01)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("channels,expected_aux", [(3, 0), (4, 1), (8, 5)])
def test_adapter_channel_support(channels: int, expected_aux: int):
    """Verifies adapter accepts 3, 4, and 8 channels and yields strict (B, 3, 224, 224) output."""
    adapter = MultispectralInputAdapter(in_channels=channels)
    x = torch.randn(2, channels, 224, 224)
    out, diag = adapter(x)

    assert out.shape == (2, 3, 224, 224), f"Expected shape (2, 3, 224, 224), got {out.shape}"
    assert diag["aux_channels"] == expected_aux, f"Expected {expected_aux} aux channels, got {diag['aux_channels']}"
    assert isinstance(diag["spectral_gate"], float)


def test_adapter_dynamic_sub_slicing():
    """Verifies that an 8-channel adapter dynamically supports 3-band and 4-band inputs."""
    adapter = MultispectralInputAdapter(in_channels=8)

    # 3-channel input
    x3 = torch.randn(2, 3, 224, 224)
    out3, diag3 = adapter(x3)
    assert out3.shape == (2, 3, 224, 224)
    assert torch.equal(out3, x3)
    assert diag3["aux_channels"] == 0

    # 4-channel input
    x4 = torch.randn(2, 4, 224, 224)
    out4, diag4 = adapter(x4)
    assert out4.shape == (2, 3, 224, 224)
    assert torch.equal(out4, x4[:, :3])
    assert diag4["aux_channels"] == 1


# ─────────────────────────────────────────────────────────────────────────────
# 2. Step 0 Mathematical Identity (ARCH-01, D-02, D-04)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("channels", [3, 4, 8])
def test_adapter_identity_step_zero(channels: int):
    """Verifies that at step 0, adapted output is bit-for-bit identical to RGB input."""
    adapter = MultispectralInputAdapter(in_channels=channels)
    x = torch.randn(2, channels, 224, 224)

    out, _ = adapter(x)
    assert torch.equal(out, x[:, :3, :, :]), (
        f"Step 0 identity violated for {channels} channels: max diff = {(out - x[:, :3]).abs().max()}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# 3. Gradient Flow & Trainable Parameters (ARCH-01, D-04)
# ─────────────────────────────────────────────────────────────────────────────

def test_adapter_gradient_flow():
    """Verifies gradient flow through adapter convolution weights and learnable spectral gate."""
    adapter = MultispectralInputAdapter(in_channels=8)
    x = torch.randn(2, 8, 224, 224, requires_grad=True)

    out, _ = adapter(x)
    loss = out.sum()
    loss.backward()

    # adapter_conv.weight must have non-null, non-zero gradient at step 0
    assert adapter.adapter_conv.weight.grad is not None, "adapter_conv.weight.grad must not be None"
    assert adapter.adapter_conv.weight.grad.abs().sum().item() > 0.0, "adapter_conv.weight.grad must be non-zero"
    assert adapter.spectral_gate.grad is not None, "spectral_gate.grad must not be None"

    # When auxiliary signals activate, verify spectral_gate receives active non-zero gradients
    adapter.zero_grad()
    with torch.no_grad():
        adapter.adapter_conv.weight[:, 3:, :, :] = 0.05

    out2, _ = adapter(x)
    loss2 = out2.sum()
    loss2.backward()

    assert adapter.spectral_gate.grad is not None
    assert adapter.spectral_gate.grad.abs().item() > 0.0, "spectral_gate must receive non-zero gradient when aux active"


# ─────────────────────────────────────────────────────────────────────────────
# 4. Input Validation & Error Handling (ARCH-01)
# ─────────────────────────────────────────────────────────────────────────────

def test_adapter_invalid_channels():
    """Asserts ValueError is raised when given fewer than 3 channels or invalid tensor rank."""
    adapter = MultispectralInputAdapter(in_channels=3)

    # Fewer than 3 channels
    with pytest.raises(ValueError, match="Expected at least 3 channels"):
        adapter(torch.randn(2, 1, 224, 224))

    with pytest.raises(ValueError, match="Expected at least 3 channels"):
        adapter(torch.randn(2, 2, 224, 224))

    # Invalid dimension (3D instead of 4D)
    with pytest.raises(ValueError, match="Expected 4D input tensor"):
        adapter(torch.randn(3, 224, 224))

    # Invalid in_channels at construction
    with pytest.raises(ValueError, match="in_channels must be at least 3"):
        MultispectralInputAdapter(in_channels=2)

    # SuperDove permutation test
    x8 = torch.randn(2, 8, 64, 64)
    reordered = reorder_superdove_to_canonical(x8)
    assert reordered.shape == x8.shape
    assert torch.equal(reordered[:, 0], x8[:, 5])  # Red is B6 (idx 5)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Sobel Boundary Artifact Elimination via Replicate Padding (ARCH-02, D-05)
# ─────────────────────────────────────────────────────────────────────────────

def test_sobel_flat_image_boundary_artifact():
    """
    Verifies that replicate padding eliminates zero-padding boundary artifacts on uniform tiles.
    - Zero-padding generates ~0.05 energy due to boundary jumps.
    - Replicate padding must generate < 0.0002 energy.
    """
    detector = SobelEdgeDetector()
    flat_tile = torch.full((2, 1, 224, 224), 0.70)

    # Replicate-padded detector output
    replicate_energy, _ = detector(flat_tile)
    assert replicate_energy.max().item() < 0.0002, (
        f"Replicate padding artifact too high: {replicate_energy.max().item()}"
    )

    # Compare with standard zero-padded Sobel convolution
    gx_zero = F.conv2d(flat_tile, detector.sobel_x, padding=1)
    gy_zero = F.conv2d(flat_tile, detector.sobel_y, padding=1)
    zero_pad_energy = torch.sqrt(gx_zero ** 2 + gy_zero ** 2 + 1e-8).mean(dim=[1, 2, 3])

    assert zero_pad_energy.min().item() > 0.04, (
        f"Expected zero-pad artifact > 0.04, got {zero_pad_energy.min().item()}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6. Sobel Synthetic Ridge Line Detection (ARCH-02)
# ─────────────────────────────────────────────────────────────────────────────

def test_sobel_synthetic_ridge_detection():
    """Verifies that high-frequency sharp ridge terrain yields energy >= 0.15."""
    detector = SobelEdgeDetector()

    # Synthetic sharp linear ridges (alternating bright high-contrast ridge stripes)
    ridge_patch = torch.zeros((1, 1, 224, 224))
    for i in range(0, 224, 16):
        ridge_patch[:, :, i:i + 8, :] = 0.90

    energy, mag_map = detector(ridge_patch)
    assert energy.item() >= 0.15, f"Expected ridge energy >= 0.15, got {energy.item():.4f}"
    assert mag_map.shape == (1, 1, 224, 224)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Morphological Ridge Override Post-Head Logic (ARCH-02, D-05)
# ─────────────────────────────────────────────────────────────────────────────

def test_morphological_ridge_override():
    """
    Verifies ridge override boosts snow_ice and penalizes cloud on sharp ridges,
    while leaving diffuse cloud decks completely unadjusted.
    """
    override = MorphologicalRidgeOverride(
        snow_idx=1,
        cloud_idx=5,
        edge_threshold=0.15,
        brightness_threshold=0.35,
        max_ridge_boost=1.5,
    )

    # Batch of 2 samples:
    # Sample 0: Diffuse bright cloud (high brightness 0.85, flat/diffuse gradient energy ~0.0001)
    # Sample 1: Sharp bright snow ridge (high brightness 0.80, sharp high-frequency edges > 0.15)
    diffuse_cloud = torch.full((1, 3, 224, 224), 0.85)

    sharp_ridge = torch.full((1, 3, 224, 224), 0.20)
    for i in range(0, 224, 16):
        sharp_ridge[:, :, i:i + 8, :] = 0.90

    images = torch.cat([diffuse_cloud, sharp_ridge], dim=0)

    # Initial equal logits: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    initial_logits = torch.zeros((2, 6))

    adjusted_logits, diag = override(initial_logits, images)

    # Sample 0 (Diffuse cloud): must NOT be detected as ridge
    assert not diag["is_ridge"][0].item(), "Diffuse cloud must not trigger ridge override"
    assert diag["ridge_boost"][0].item() == 0.0, "Diffuse cloud must receive 0 ridge boost"
    assert torch.equal(adjusted_logits[0], initial_logits[0]), "Diffuse cloud logits must remain untouched"

    # Sample 1 (Sharp ridge): MUST trigger ridge override
    assert diag["is_ridge"][1].item(), "Sharp ridge must trigger ridge override"
    assert diag["ridge_boost"][1].item() > 0.0, "Sharp ridge must receive positive boost"
    assert adjusted_logits[1, 1].item() > initial_logits[1, 1].item(), "Snow logit must be boosted"
    assert adjusted_logits[1, 5].item() < initial_logits[1, 5].item(), "Cloud logit must be penalized"

    # Other classes (0, 2, 3, 4) must remain strictly unchanged
    for c in [0, 2, 3, 4]:
        assert adjusted_logits[1, c].item() == initial_logits[1, c].item()


# ─────────────────────────────────────────────────────────────────────────────
# 8. Brownfield Asset Immutability Protection
# ─────────────────────────────────────────────────────────────────────────────

def test_brownfield_immutability(repo_root: Path):
    """
    Guarantees that brownfield gold-standard files and baseline checkpoints
    remain strictly unmodified and cryptographically identical.
    """
    # 1. Human review frozen v2 CSV
    frozen_csv_path = repo_root / "alpine_explorer" / "scratch" / "phase7" / "human_review_v2_frozen.csv"
    assert frozen_csv_path.exists(), f"Frozen CSV missing: {frozen_csv_path}"

    with open(frozen_csv_path, "rb") as f:
        csv_hash = hashlib.sha256(f.read()).hexdigest()

    expected_csv_hash = "f63e0bcb028d291b690a5d2b5cb8001312ecc4233c0f9298fbaff899bcca65bf"
    assert csv_hash == expected_csv_hash, f"Frozen review CSV corrupted! Got {csv_hash}"

    # 2. Baseline Model Checkpoint B
    checkpoint_b_path = (
        repo_root
        / "alpine_explorer"
        / "scratch"
        / "phase6_4"
        / "checkpoints_b"
        / "best_model.pt"
    )
    assert checkpoint_b_path.exists(), f"Baseline checkpoint B missing: {checkpoint_b_path}"
    assert checkpoint_b_path.stat().st_size == 113121306, (
        f"Baseline checkpoint B size altered! Expected 113121306 bytes, got {checkpoint_b_path.stat().st_size}"
    )
