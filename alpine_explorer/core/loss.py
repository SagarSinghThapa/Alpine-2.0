"""
Dynamic Focal Loss for Terrain Classification

Context-aware loss with four components:
  1. Focal Loss (γ=2.0)           — Focus on hard examples
  2. Sobel Edge Weight            — High-gradient pixels boost Snow class weight
  3. Temporal-Elevation Bias      — Winter + high altitude suppress Cloud bias
  4. Hard Negative Mining (HNM)   — Extra penalty for Type-B errors:
                                    topographic shadow (barren/urban ground truth)
                                    confidently mis-classified as cloud.

Type-A hard examples: model uncertain → focal loss handles these naturally.
Type-B hard examples: model confident BUT WRONG (topo shadow → cloud).
  Focal loss DOWN-WEIGHTS Type-B because p_t is already high.
  HNM applies an hnm_penalty multiplier specifically to these samples
  so the model learns to use Sobel edge sharpness + elevation as
  discriminating signals rather than brightness alone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from alpine_explorer.config import (
        TERRAIN_CLASSES, CLASS_WEIGHTS, FINAL_SNOW_THRESHOLD,
        ELEVATION_THRESHOLD, ELEVATION_PENALTY_REDUCTION,
        WINTER_MONTHS
    )
except ImportError:
    from config import (
        TERRAIN_CLASSES, CLASS_WEIGHTS, FINAL_SNOW_THRESHOLD,
        ELEVATION_THRESHOLD, ELEVATION_PENALTY_REDUCTION,
        WINTER_MONTHS
    )


class DynamicFocalLoss(nn.Module):
    """Combined focal loss for terrain classification with hard negative mining.

    Components
    ----------
    1. Focal Loss           — γ=2.0 down-weights easy examples
    2. Sobel Edge Weight    — Samples with high mean Sobel gradient get a
                              boosted Snow class weight (sharp edge = terrain)
    3. Temporal-Elevation   — Winter + high altitude → suppress Cloud alpha,
                              boost Snow alpha
    4. Hard Negative Mining — Type-B penalty: when true class is barren/urban
                              AND model confidently predicts cloud (p_cloud >
                              hnm_cloud_conf_threshold), multiply that sample's
                              loss weight by hnm_penalty. Optionally also
                              requires high Sobel gradient to confirm it's a
                              topographic shadow (not a genuine cloud patch).

    Parameters
    ----------
    alpha : list of float
        Per-class base weights. Default from CLASS_WEIGHTS in config.
    gamma : float
        Focal loss focusing parameter. Default 2.0.
    edge_boost : float
        Multiplier for Snow class weight when Sobel gradient is high. Default 1.5.
    sobel_threshold : float
        Mean Sobel magnitude above which edge_boost and HNM Sobel gate activate.
        Default 0.15.
    hnm_penalty : float
        Extra loss multiplier applied to Type-B hard negatives. Default 5.0.
    hnm_cloud_conf_threshold : float
        Minimum model confidence in cloud class to trigger Type-B detection.
        Default 0.5.
    hnm_require_sobel : bool
        If True, also require high Sobel gradient to qualify as Type-B
        (ensures we only penalise samples that are geometrically sharp, i.e.
        genuine terrain edges, not flat low-contrast patches). Default True.
    """

    def __init__(self, alpha=None, gamma=2.0, edge_boost=1.5,
                 sobel_threshold=0.15,
                 hnm_penalty=5.0,
                 hnm_cloud_conf_threshold=0.5,
                 hnm_require_sobel=True):
        super().__init__()

        if alpha is None:
            alpha = CLASS_WEIGHTS
        self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32))
        self.gamma                   = gamma
        self.edge_boost              = edge_boost
        self.sobel_threshold         = sobel_threshold
        self.hnm_penalty             = hnm_penalty
        self.hnm_cloud_conf_threshold = hnm_cloud_conf_threshold
        self.hnm_require_sobel       = hnm_require_sobel

        self.snow_idx  = TERRAIN_CLASSES.index("snow_ice")
        self.cloud_idx = TERRAIN_CLASSES.index("cloud")

        # Topographic shadow classes — these are the true classes for Type-B errors
        self.topo_shadow_indices = [
            TERRAIN_CLASSES.index("barren"),
            TERRAIN_CLASSES.index("urban"),
        ]

        # Sobel kernels (non-trainable, shared for both Sobel edge weight and HNM gate)
        sobel_x = torch.tensor([[-1, 0, 1],
                                 [-2, 0, 2],
                                 [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1],
                                 [ 0,  0,  0],
                                 [ 1,  2,  1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    # ──────────────────────────────────────────────────────────────────────
    def _compute_mean_sobel(self, pixel_values):
        """Compute mean Sobel gradient magnitude from RGB input.

        pixel_values: (B, 3, H, W)
        Returns: (B,) mean gradient magnitude per sample in [0, ∞)
        """
        with torch.no_grad():
            gray = pixel_values[:, :3].mean(dim=1, keepdim=True).to(self.sobel_x.dtype)  # (B, 1, H, W)
            gx   = F.conv2d(gray, self.sobel_x, padding=1)
            gy   = F.conv2d(gray, self.sobel_y, padding=1)
            mag  = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
            return mag.mean(dim=[1, 2, 3])  # (B,)

    # ──────────────────────────────────────────────────────────────────────
    def forward(self, logits, targets, pixel_values=None,
                elevation=None, month=None):
        """
        logits:          (B, C)      raw logits (pre-softmax)
        targets:         (B,)        ground-truth class indices
        pixel_values:    (B, 3, H, W) optional — used for Sobel edge weight + HNM gate
        elevation:       (B,) or float — station elevation in metres
        month:           (B,) or int   — month 1-12
        Returns:         (scalar loss, dict of diagnostics)
        """
        B, C = logits.shape
        probs     = F.softmax(logits, dim=1)   # (B, C)  — used for HNM gate
        log_probs = F.log_softmax(logits, dim=1)

        # ── Step 1: Build per-sample alpha ──────────────────────────────
        sample_alpha = self.alpha.unsqueeze(0).expand(B, C).clone()  # (B, C)

        # Compute Sobel once (reused by Sobel edge weight AND HNM)
        mean_sobel = None
        if pixel_values is not None:
            mean_sobel = self._compute_mean_sobel(pixel_values)  # (B,)

        # ── Sobel Edge Weight: boost Snow for sharp-edged samples ────────
        if mean_sobel is not None:
            high_edge_mask = (mean_sobel > self.sobel_threshold).float()
            snow_boost = 1.0 + high_edge_mask * self.edge_boost
            sample_alpha[:, self.snow_idx] *= snow_boost

        # ── Temporal-Elevation Bias ──────────────────────────────────────
        if month is not None and elevation is not None:
            if isinstance(month, int):
                month_t = torch.tensor([month], device=logits.device).expand(B)
            else:
                month_t = month

            if isinstance(elevation, (int, float)):
                elev_t = torch.tensor([elevation], device=logits.device,
                                      dtype=torch.float32).expand(B)
            else:
                elev_t = elevation.float()

            winter_mask = torch.zeros(B, device=logits.device)
            for wm in WINTER_MONTHS:
                winter_mask += (month_t == wm).float()
            winter_mask = winter_mask.clamp(max=1.0)

            high_elev_mask = (elev_t > 2000.0).float()
            bias_mask = winter_mask * high_elev_mask

            sample_alpha[:, self.cloud_idx] *= (1.0 - 0.4 * bias_mask)
            sample_alpha[:, self.snow_idx]  *= (1.0 + 0.3 * bias_mask)

        # ── Step 2: Hard Negative Mining — Type-B errors ─────────────────
        # Type-B definition:
        #   Ground truth ∈ {barren, urban}  (topographic shadow regions)
        #   AND model predicts cloud with high confidence (p_cloud > threshold)
        #   AND [optionally] Sobel gradient is high (confirms sharp terrain edge)
        #
        # Standard focal loss FAILS on Type-B because p_t is already high
        # (the model is confidently wrong), so (1-p_t)^γ ≈ 0 and the loss
        # contribution is near-zero. HNM re-amplifies these samples directly.
        n_type_b = 0
        cloud_confidence = probs[:, self.cloud_idx]  # (B,)

        is_topo_shadow = torch.zeros(B, dtype=torch.bool, device=logits.device)
        for cls_idx in self.topo_shadow_indices:
            is_topo_shadow |= (targets == cls_idx)

        is_high_cloud_conf = cloud_confidence > self.hnm_cloud_conf_threshold

        if self.hnm_require_sobel and mean_sobel is not None:
            is_high_edge = mean_sobel > self.sobel_threshold
            type_b_mask = is_topo_shadow & is_high_cloud_conf & is_high_edge
        else:
            type_b_mask = is_topo_shadow & is_high_cloud_conf

        if type_b_mask.any():
            n_type_b = int(type_b_mask.sum().item())
            # Multiply the target-class alpha for Type-B samples by hnm_penalty.
            # This is applied to the *target* class (barren/urban) so the model
            # is strongly penalised for its high cloud confidence.
            for i in range(B):
                if type_b_mask[i]:
                    sample_alpha[i, targets[i]] *= self.hnm_penalty

        # ── Step 3: Focal Loss ───────────────────────────────────────────
        target_probs    = probs.gather(1, targets.unsqueeze(1)).squeeze(1)      # (B,)
        target_log_p    = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)  # (B,)
        target_alpha    = sample_alpha.gather(1, targets.unsqueeze(1)).squeeze(1)

        focal_weight = (1.0 - target_probs) ** self.gamma
        focal_loss   = -target_alpha * focal_weight * target_log_p
        loss         = focal_loss.mean()

        diag = {"type_b_hard_negatives": n_type_b}
        return loss, diag


# ── Backward-compatible alias ──
WeightedTerrainLoss = DynamicFocalLoss
