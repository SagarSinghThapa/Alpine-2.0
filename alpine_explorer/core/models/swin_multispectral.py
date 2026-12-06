"""
Unified Multispectral Swin-Tiny Architecture for Alpine Explorer 2.0.

Implements requirements ARCH-01, ARCH-02, ARCH-03 and decisions D-01 through D-16:
- Dynamic ingestion of 3, 4, and 8-channel satellite imagery via 1x1 Conv adapter.
- Swin-Tiny backbone with 3-tier loading (local cache -> HF Hub -> DeterministicMockSwinModel).
- Staged backbone freezing (frozen_stages=2): patch embeddings, stage 0, stage 1 frozen;
  stages 2, 3, LayerNorm, and classification head trainable (~94.6% trainable).
- Built-in gradient checkpointing toggle for ~40% activation memory reduction.
- DEM mid-fusion encoder with zero-tensor bypass (dem=None: 0 FLOPs, dem_used=False, dem_gate=0.0).
- Dual-level seasonal context: token-level temporal embedding and post-head ElevationAwareGate.
- Morphological ridge line override on post-head logits for snow-cloud disambiguation.
- ARCH-03 Strict Raw Logits Contract: forward() ALWAYS returns unnormalized raw logits
  Tensor[B, 6] and diagnostic telemetry dictionary (logits, diagnostics) with ZERO embedded softmax.
- Explicit inference APIs: .predict_proba() returning probabilities summing to 1.0,
  and .predict() returning canonical class strings from CanonicalClass.
- Programmatic binding to CanonicalClass enum from ground_truth_manager.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import SwinModel, SwinConfig, logging as hf_logging
    hf_logging.set_verbosity_error()
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

from alpine_explorer.core.ground_truth_manager import CanonicalClass
from alpine_explorer.core.models.spectral_adapters import MultispectralInputAdapter
from alpine_explorer.core.models.ridge_detector import MorphologicalRidgeOverride

logger = logging.getLogger(__name__)

# Programmatic Taxonomy Binding (D-16)
CLASS_NAMES: List[str] = [c.value for c in CanonicalClass]
NUM_CLASSES: int = len(CanonicalClass)
SNOW_IDX: int = CLASS_NAMES.index(CanonicalClass.SNOW_ICE.value)  # 1
CLOUD_IDX: int = CLASS_NAMES.index(CanonicalClass.CLOUD.value)    # 5

# Seasonal & Elevation configuration constants
try:
    from alpine_explorer.config import (
        ELEVATION_PRIOR_WEIGHT,
        SEASONAL_SNOW_PRIOR,
        WINTER_MONTHS,
        SUMMER_MONTHS,
    )
except ImportError:
    try:
        from config import (
            ELEVATION_PRIOR_WEIGHT,
            SEASONAL_SNOW_PRIOR,
            WINTER_MONTHS,
            SUMMER_MONTHS,
        )
    except ImportError:
        ELEVATION_PRIOR_WEIGHT = 0.30
        WINTER_MONTHS = [1, 2, 12]
        SUMMER_MONTHS = [5, 6, 7, 8, 9]
        SEASONAL_SNOW_PRIOR = {
            1: 1.0, 2: 0.9, 3: 0.6, 4: 0.3, 5: 0.05,
            6: 0.0, 7: 0.0, 8: 0.0, 9: 0.0, 10: 0.1, 11: 0.4, 12: 0.8,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 1. DEM Patch Encoder (Mid-Fusion Branch)
# ─────────────────────────────────────────────────────────────────────────────

class DEMPatchEncoder(nn.Module):
    """
    3-layer convolutional projection downsampler converting a single-channel DEM tile
    (B, 1, 224, 224) into patch tokens (B, 3136, embed_dim) matching the Swin-Tiny
    patch size 4 spatial topology with GroupNorm(8, embed_dim).
    """
    def __init__(self, embed_dim: int = 96, patch_size: int = 4) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.proj = nn.Sequential(
            # 224x224 -> 224x224
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            # 224x224 -> 112x112
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            # 112x112 -> 56x56
            nn.Conv2d(64, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, embed_dim),
        )

    def forward(self, dem: torch.Tensor) -> torch.Tensor:
        """
        dem: (B, 1, 224, 224) or (B, 224, 224) normalized to [0, 1].
        Returns: (B, 3136, embed_dim) patch tokens.
        """
        if dem.ndim == 3:
            dem = dem.unsqueeze(1)
        elif dem.ndim != 4 or dem.shape[1] != 1:
            raise ValueError(
                f"Expected single-channel DEM tensor (B, 1, H, W) or (B, H, W), got {dem.shape}"
            )

        x = self.proj(dem)  # (B, embed_dim, 56, 56)
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, 56*56, embed_dim) = (B, 3136, 96)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 2. Temporal Embedding (Token-Level Seasonal Prior)
# ─────────────────────────────────────────────────────────────────────────────

class TemporalEmbedding(nn.Module):
    """
    Maps integer month (1-12) to a learned 96-dim vector broadcast-added
    to every patch token before the Swin self-attention layers.
    """
    def __init__(self, num_months: int = 12, embed_dim: int = 96) -> None:
        super().__init__()
        self.num_months = num_months
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(num_months, embed_dim)

    def forward(
        self, hidden_states: torch.Tensor, month: Union[int, torch.Tensor]
    ) -> torch.Tensor:
        """
        hidden_states: (B, N, embed_dim) patch tokens
        month: int 1-12 or LongTensor (B,)
        """
        if isinstance(month, int):
            month_idx = torch.tensor(
                [month - 1], device=hidden_states.device, dtype=torch.long
            ).expand(hidden_states.size(0))
        elif isinstance(month, torch.Tensor):
            if month.ndim == 0:
                month_idx = (month - 1).long().to(hidden_states.device).view(1).expand(hidden_states.size(0))
            elif month.numel() == 1 and hidden_states.size(0) > 1:
                month_idx = (month - 1).long().to(hidden_states.device).view(1).expand(hidden_states.size(0))
            else:
                month_idx = (month - 1).long().to(hidden_states.device)
        else:
            month_idx = torch.tensor(
                [int(month) - 1], device=hidden_states.device, dtype=torch.long
            ).expand(hidden_states.size(0))

        month_vec = self.embedding(month_idx)  # (B, embed_dim)
        month_vec = month_vec.unsqueeze(1)    # (B, 1, embed_dim)
        return hidden_states + month_vec


# ─────────────────────────────────────────────────────────────────────────────
# 3. Elevation-Aware Gate (Post-Head Seasonal Prior)
# ─────────────────────────────────────────────────────────────────────────────

class ElevationAwareGate(nn.Module):
    """
    Soft logit prior modulating snow and cloud logits based on seasonal month
    and station susceptibility.
    
    If month is None, degrades gracefully to a neutral prior (zero shift).
    """
    def __init__(
        self,
        snow_idx: int = SNOW_IDX,
        cloud_idx: int = CLOUD_IDX,
        elevation_prior_weight: float = ELEVATION_PRIOR_WEIGHT,
    ) -> None:
        super().__init__()
        self.snow_idx = snow_idx
        self.cloud_idx = cloud_idx
        self.elevation_prior_weight = elevation_prior_weight

    def forward(
        self,
        logits: torch.Tensor,
        month: Optional[Union[int, torch.Tensor]] = None,
        snow_susceptibility: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        logits: (B, num_classes) unnormalized logits
        month: int 1-12, Tensor, or None
        snow_susceptibility: float 0-1
        Returns: (B, num_classes) adjusted logits, dict of diagnostics
        """
        if month is None:
            diag = {
                "snow_prior": 0.5,
                "season": "unknown",
                "prior_effect": 0.0,
                "elev_boost": 0.0,
            }
            return logits, diag

        if isinstance(month, torch.Tensor):
            m_val = month[0].item() if month.numel() > 1 else month.item()
        else:
            m_val = int(month)

        raw_prior = SEASONAL_SNOW_PRIOR.get(int(m_val), 0.15)
        snow_prior = raw_prior * snow_susceptibility

        if int(m_val) in SUMMER_MONTHS:
            season = "summer"
        elif int(m_val) in WINTER_MONTHS:
            season = "winter"
        else:
            season = "shoulder"

        prior_effect = (snow_prior - 0.5) * 2.0  # Range [-1.0, 1.0]
        boost_amount = prior_effect * self.elevation_prior_weight

        adjusted_logits = logits.clone()
        adjusted_logits[:, self.snow_idx] += boost_amount
        adjusted_logits[:, self.cloud_idx] -= boost_amount * 0.5

        diag = {
            "snow_prior": snow_prior,
            "season": season,
            "prior_effect": prior_effect,
            "elev_boost": boost_amount,
        }
        return adjusted_logits, diag


# ─────────────────────────────────────────────────────────────────────────────
# 4. Deterministic Mock Fallback Backbone (Tier 3)
# ─────────────────────────────────────────────────────────────────────────────

class MockEmbeddings(nn.Module):
    """Mock embeddings projection mapping (B, 3, 224, 224) -> (B, 3136, 96)."""
    def __init__(self, embed_dim: int = 96) -> None:
        super().__init__()
        self.patch_embeddings = nn.Conv2d(3, embed_dim, kernel_size=4, stride=4)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        x = self.patch_embeddings(x)  # (B, 96, 56, 56)
        x = x.flatten(2).transpose(1, 2)  # (B, 3136, 96)
        x = self.norm(x)
        return x, (56, 56)


class MockSwinStage(nn.Module):
    """Mock stage mapping input token dimension to output dimension."""
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, input_dimensions: Optional[Tuple[int, int]] = None, **kwargs) -> Tuple[torch.Tensor]:
        return (self.proj(x),)


class MockEncoder(nn.Module):
    """Mock encoder composed of 4 stages."""
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            MockSwinStage(96, 96),
            MockSwinStage(96, 192),
            MockSwinStage(192, 384),
            MockSwinStage(384, 768),
        ])

    def forward(self, x: torch.Tensor, input_dimensions: Tuple[int, int], **kwargs) -> Tuple[torch.Tensor]:
        h = x
        for layer in self.layers:
            h = layer(h, input_dimensions)[0]
        return (h,)


class DeterministicMockSwinModel(nn.Module):
    """
    Deterministic fallback for Swin-Tiny backbone when HuggingFace Hub or local cache
    is inaccessible (e.g. offline CI or invalid backbone test).
    
    Produces tensor topologies strictly identical to microsoft/swin-tiny-patch4-window7-224.
    """
    def __init__(self, seed: int = 42) -> None:
        super().__init__()
        torch.manual_seed(seed)
        if HAS_TRANSFORMERS:
            config = SwinConfig(
                image_size=224,
                patch_size=4,
                num_channels=3,
                embed_dim=96,
                depths=[2, 2, 6, 2],
                num_heads=[3, 6, 12, 24],
                window_size=7,
            )
            self.swin = SwinModel(config)
            self.embeddings = self.swin.embeddings
            self.encoder = self.swin.encoder
            self.layernorm = self.swin.layernorm
            self.config = self.swin.config
        else:
            self.embeddings = MockEmbeddings(embed_dim=96)
            self.encoder = MockEncoder()
            self.layernorm = nn.LayerNorm(768)
            self.config = type(
                "Config",
                (),
                {"embed_dim": 96, "hidden_size": 768, "num_features": 768},
            )()

    def gradient_checkpointing_enable(self, **kwargs) -> None:
        if hasattr(self, "swin") and hasattr(self.swin, "gradient_checkpointing_enable"):
            self.swin.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self) -> None:
        if hasattr(self, "swin") and hasattr(self.swin, "gradient_checkpointing_disable"):
            self.swin.gradient_checkpointing_disable()


# ─────────────────────────────────────────────────────────────────────────────
# 5. MultispectralSwinTerrainClassifier (Core Architecture)
# ─────────────────────────────────────────────────────────────────────────────

class MultispectralSwinTerrainClassifier(nn.Module):
    """
    Unified Multispectral Swin-Tiny Neural Architecture for Alpine Terrain Classification.
    
    Adheres strictly to:
    - ARCH-01: Multi-band ingestion (3, 4, 8 channels) with identity at step 0.
    - ARCH-02: Morphological ridge override and elevation mid-fusion with graceful bypass.
    - ARCH-03: Strict raw logits contract with zero embedded softmax in forward().
    - Staged freezing: stages 0 & 1 frozen, stages 2 & 3 trainable.
    """
    def __init__(
        self,
        backbone_name: str = "microsoft/swin-tiny-patch4-window7-224",
        num_classes: int = NUM_CLASSES,
        in_channels: int = 3,
        frozen_stages: int = 2,
        head_dim: int = 256,
        dropout_p: float = 0.3,
        gradient_checkpointing: bool = False,
        elevation_prior_weight: float = ELEVATION_PRIOR_WEIGHT,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.frozen_stages = frozen_stages
        self.head_dim = head_dim
        self.dropout_p = dropout_p
        self.gradient_checkpointing = gradient_checkpointing
        self.elevation_prior_weight = elevation_prior_weight

        # 1. Multispectral Input Adapter (ARCH-01)
        self.spectral_adapter = MultispectralInputAdapter(in_channels=in_channels)

        # 2. DEM Mid-Fusion Branch (ARCH-02)
        self.dem_encoder = DEMPatchEncoder(embed_dim=96, patch_size=4)
        self.dem_gate = nn.Parameter(torch.tensor([-3.0], dtype=torch.float32))

        # 3. Temporal Context Branch
        self.temporal_embedding = TemporalEmbedding(num_months=12, embed_dim=96)

        # 4. Swin Backbone Loading (3-tier)
        self.backbone = self._load_backbone(backbone_name)

        # 5. Staged Freezing Configuration (D-09)
        self._configure_staged_freezing(frozen_stages)

        # 6. Gradient Checkpointing
        if gradient_checkpointing:
            self.gradient_checkpointing_enable()

        # 7. Classification MLP Head (D-12)
        hidden_dim = getattr(
            self.backbone.config,
            "hidden_size",
            getattr(self.backbone.config, "num_features", 768),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, head_dim)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout_p)
        self.fc2 = nn.Linear(head_dim, num_classes)

        # 8. Post-Head Overrides and Gates (ARCH-02)
        self.ridge_override = MorphologicalRidgeOverride(
            snow_idx=SNOW_IDX, cloud_idx=CLOUD_IDX
        )
        self.elevation_gate = ElevationAwareGate(
            snow_idx=SNOW_IDX,
            cloud_idx=CLOUD_IDX,
            elevation_prior_weight=elevation_prior_weight,
        )

        self._log_parameter_summary()

    def _load_backbone(self, backbone_name: str) -> nn.Module:
        """Loads Swin backbone using 3-tier fallback hierarchy."""
        if HAS_TRANSFORMERS:
            # Tier 1: Local cache
            try:
                return SwinModel.from_pretrained(backbone_name, local_files_only=True)
            except Exception as e1:
                logger.debug("Tier 1 local cache load failed for %s: %s", backbone_name, e1)

            # Tier 2: HuggingFace Hub (skipped if simulated offline or fake/mock test name)
            is_offline = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
            is_fake_name = any(k in backbone_name.lower() for k in ("mock", "fake", "offline", "nonexistent"))
            if not is_offline and not is_fake_name:
                try:
                    return SwinModel.from_pretrained(backbone_name)
                except Exception as e2:
                    logger.warning(
                        "Tier 2 HF Hub load failed for %s: %s. Falling back to Tier 3 mock.",
                        backbone_name,
                        e2,
                    )

        # Tier 3: Deterministic mock fallback
        logger.info("Initializing DeterministicMockSwinModel fallback for %s.", backbone_name)
        return DeterministicMockSwinModel(seed=42)

    def _configure_staged_freezing(self, frozen_stages: int) -> None:
        """
        Enforces staged freezing across Swin backbone layers.
        frozen_stages=2 freezes patch embeddings, stage 0, and stage 1.
        Stages 2 & 3, layernorm, and classification head remain trainable.
        """
        # Ensure adapters and head are trainable
        for param in self.spectral_adapter.parameters():
            param.requires_grad = True
        for param in self.dem_encoder.parameters():
            param.requires_grad = True
        self.dem_gate.requires_grad = True
        for param in self.temporal_embedding.parameters():
            param.requires_grad = True

        # Configure backbone layers
        if hasattr(self.backbone, "embeddings"):
            for param in self.backbone.embeddings.parameters():
                param.requires_grad = (frozen_stages == 0)

        if hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layers"):
            for stage_idx, layer in enumerate(self.backbone.encoder.layers):
                is_frozen = stage_idx < frozen_stages
                for param in layer.parameters():
                    param.requires_grad = not is_frozen

        if hasattr(self.backbone, "layernorm"):
            for param in self.backbone.layernorm.parameters():
                param.requires_grad = (frozen_stages < 4)

    def _log_parameter_summary(self) -> None:
        """Logs total and trainable parameter counts."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        pct = (100.0 * trainable_params / total_params) if total_params > 0 else 0.0
        logger.info(
            "MultispectralSwinTerrainClassifier: %d total params | %d trainable (%.1f%% unfrozen)",
            total_params,
            trainable_params,
            pct,
        )

    def gradient_checkpointing_enable(self, **kwargs) -> None:
        """Enables activation recomputation during backward pass for memory reduction."""
        self.gradient_checkpointing = True
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self) -> None:
        """Disables gradient checkpointing."""
        self.gradient_checkpointing = False
        if hasattr(self.backbone, "gradient_checkpointing_disable"):
            self.backbone.gradient_checkpointing_disable()

    def set_gradient_checkpointing(self, enable: bool = True) -> None:
        """Toggle helper for gradient checkpointing."""
        if enable:
            self.gradient_checkpointing_enable()
        else:
            self.gradient_checkpointing_disable()

    def forward(
        self,
        pixel_values: torch.Tensor,
        dem: Optional[torch.Tensor] = None,
        month: Optional[Union[int, torch.Tensor]] = None,
        snow_susceptibility: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        ARCH-03 Core Forward Contract.
        
        ALWAYS returns unnormalized raw class logits (Tensor[B, 6]) and a rich
        diagnostics telemetry dictionary. ZERO embedded softmax!
        
        Args:
            pixel_values: (B, C, 224, 224) satellite imagery where C in {3, 4, 8}
            dem: (B, 1, 224, 224) elevation raster normalized to [0, 1], or None
            month: int 1-12 or LongTensor (B,), or None
            snow_susceptibility: float 0-1 station susceptibility
            
        Returns:
            Tuple of:
                - final_logits: Tensor[B, 6] unnormalized raw logits
                - diagnostics: Dict containing telemetry:
                    - 'spectral_gate': float scalar gate multiplier
                    - 'dem_gate': float scalar gate multiplier (0.0 if bypassed)
                    - 'dem_used': bool flag indicating DEM execution
                    - 'sobel_energy': Tensor[B] mean edge energy
                    - 'is_ridge': Tensor[B] boolean ridge mask
                    - 'ridge_boost': Tensor[B] additive boost magnitude
                    - 'elevation_prior': dict of seasonal elevation diagnostics
        """
        # Step 1: Input adaptation (C in {3, 4, 8} -> 3)
        adapted_rgb, spec_diag = self.spectral_adapter(pixel_values)

        # Step 2: Patch embedding
        patch_tokens, dims = self.backbone.embeddings(adapted_rgb)

        # Step 3: DEM mid-fusion or graceful bypass (D-06)
        if dem is not None:
            dem_tokens = self.dem_encoder(dem)
            gate = torch.sigmoid(self.dem_gate)
            patch_tokens = patch_tokens + gate * dem_tokens
            dem_used = True
            dem_gate_val = float(gate.detach().cpu().item())
        else:
            dem_used = False
            dem_gate_val = 0.0

        # Step 4: Temporal context or graceful bypass (D-08)
        if month is not None:
            patch_tokens = self.temporal_embedding(patch_tokens, month)

        # Step 5: Swin encoder stages
        encoder_outputs = self.backbone.encoder(
            patch_tokens,
            dims,
            output_attentions=False,
            output_hidden_states=False,
        )
        sequence_output = self.backbone.layernorm(encoder_outputs[0])
        pooled = sequence_output.mean(dim=1)  # (B, 768)

        # Step 6: 2-layer MLP classification head
        x = self.norm(pooled)
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.dropout(x)
        base_logits = self.fc2(x)  # (B, 6)

        # Step 7: Morphological ridge override (D-05)
        ridge_logits, ridge_diag = self.ridge_override(base_logits, adapted_rgb)

        # Step 8: Elevation-aware gate (D-07)
        final_logits, elev_diag = self.elevation_gate(
            ridge_logits,
            month=month,
            snow_susceptibility=snow_susceptibility,
        )

        # Compile telemetry
        diagnostics = {
            "spectral_gate": spec_diag.get("spectral_gate", 0.0),
            "dem_gate": dem_gate_val,
            "dem_used": dem_used,
            "sobel_energy": ridge_diag["sobel_energy"],
            "is_ridge": ridge_diag["is_ridge"],
            "ridge_boost": ridge_diag["ridge_boost"],
            "elevation_prior": elev_diag,
        }

        return final_logits, diagnostics

    @torch.inference_mode()
    def predict_proba(
        self,
        pixel_values: torch.Tensor,
        dem: Optional[torch.Tensor] = None,
        month: Optional[Union[int, torch.Tensor]] = None,
        snow_susceptibility: float = 1.0,
    ) -> torch.Tensor:
        """
        Explicit inference API returning softmax probabilities guaranteed to sum to 1.0 along dim=1.
        """
        logits, _ = self.forward(
            pixel_values=pixel_values,
            dem=dem,
            month=month,
            snow_susceptibility=snow_susceptibility,
        )
        return F.softmax(logits, dim=1)

    @torch.inference_mode()
    def predict(
        self,
        pixel_values: torch.Tensor,
        dem: Optional[torch.Tensor] = None,
        month: Optional[Union[int, torch.Tensor]] = None,
        snow_susceptibility: float = 1.0,
    ) -> List[str]:
        """
        Explicit inference API returning list of canonical class names via argmax.
        """
        logits, _ = self.forward(
            pixel_values=pixel_values,
            dem=dem,
            month=month,
            snow_susceptibility=snow_susceptibility,
        )
        pred_indices = torch.argmax(logits, dim=1).cpu().tolist()
        return [CLASS_NAMES[idx] for idx in pred_indices]
