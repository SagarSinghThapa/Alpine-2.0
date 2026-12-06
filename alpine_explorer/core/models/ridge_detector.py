"""
Morphological Ridge Line Edge Detector and Post-Head Snow-Cloud Override.

Implements ARCH-02 and decision D-05:
- Fixed 3x3 Sobel edge filter with replicate boundary padding, eliminating
  the ~0.057 zero-padding boundary artifact on constant/uniform tiles.
- Morphological ridge line override on post-head class logits:
  Identifies high spatial frequency geological fracture lines on bright surfaces
  (Sobel energy >= 0.15 and brightness >= 0.35), boosting snow_ice logits
  and penalizing cloud logits to resolve mountain ridge ambiguities.
"""

from typing import Any, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SobelEdgeDetector(nn.Module):
    """
    Computes spatial gradient magnitude using fixed 2D Sobel filters
    with replicate boundary padding.
    
    Replicate boundary padding eliminates border jump artifacts, guaranteeing
    that uniform/flat tiles yield < 0.0002 gradient energy rather than the
    ~0.057 artifact introduced by zero-padding.
    """
    def __init__(self) -> None:
        super().__init__()
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0],
             [-2.0, 0.0, 2.0],
             [-1.0, 0.0, 1.0]],
            dtype=torch.float32
        ).unsqueeze(0).unsqueeze(0)

        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0],
             [ 0.0,  0.0,  0.0],
             [ 1.0,  2.0,  1.0]],
            dtype=torch.float32
        ).unsqueeze(0).unsqueeze(0)

        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def forward(self, gray: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Calculates Sobel gradient energy and edge magnitude map.
        
        Args:
            gray: Tensor of shape (B, 1, H, W) or (B, H, W) normalized to [0, 1].
            
        Returns:
            Tuple of:
                - mean_energy: (B,) mean Sobel gradient energy per sample
                - mag: (B, 1, H, W) full spatial gradient magnitude map
        """
        if gray.ndim == 3:
            gray = gray.unsqueeze(1)
        elif gray.ndim != 4 or gray.shape[1] != 1:
            raise ValueError(
                f"Expected single-channel tensor (B, 1, H, W) or (B, H, W), got shape {tuple(gray.shape)}"
            )

        # Apply replicate padding to eliminate zero-boundary jump artifacts
        gray_padded = F.pad(gray, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(gray_padded, self.sobel_x, padding=0)
        gy = F.conv2d(gray_padded, self.sobel_y, padding=0)

        mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
        mean_energy = mag.mean(dim=[1, 2, 3])  # (B,)

        return mean_energy, mag


class MorphologicalRidgeOverride(nn.Module):
    """
    Detects sharp linear mountain ridge fractures and adjusts post-head logits
    to eliminate cloud vs. snow-ice confusion along high-altitude ridge lines.
    
    When a patch exhibits both:
      1. High spatial gradient energy (Sobel energy >= edge_threshold, default 0.15)
      2. High surface reflectance (bright pixel ratio >= brightness_threshold, default 0.35)
    the patch is classified as a sharp mountain ridge fracture. An additive logit
    boost is applied to snow_ice, and half the boost is subtracted from cloud.
    """
    def __init__(
        self,
        snow_idx: int = 1,
        cloud_idx: int = 5,
        edge_threshold: float = 0.15,
        brightness_threshold: float = 0.35,
        max_ridge_boost: float = 1.5,
    ) -> None:
        super().__init__()
        self.snow_idx = snow_idx
        self.cloud_idx = cloud_idx
        self.edge_threshold = edge_threshold
        self.brightness_threshold = brightness_threshold
        self.max_ridge_boost = max_ridge_boost

        self.edge_detector = SobelEdgeDetector()

    def forward(
        self, logits: torch.Tensor, images: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Applies morphological ridge override to raw class logits.
        
        Args:
            logits: (B, num_classes) unnormalized raw class logits
            images: (B, C, H, W) satellite imagery tensor (C >= 3, channels 0..2 are RGB in [0, 1])
            
        Returns:
            Tuple of:
                - adjusted_logits: (B, num_classes) updated logits
                - diagnostics: Dict containing telemetry:
                    - 'sobel_energy': Tensor[B] mean Sobel edge energy
                    - 'is_ridge': Tensor[B] boolean mask of detected ridge samples
                    - 'ridge_boost': Tensor[B] additive boost magnitude
        """
        if images.ndim != 4 or images.shape[1] < 3:
            raise ValueError(
                f"Expected satellite imagery tensor (B, C, H, W) with C >= 3, got shape {tuple(images.shape)}"
            )

        # Standard perceptual grayscale luminance: 0.299*R + 0.587*G + 0.114*B
        gray = (
            0.299 * images[:, 0:1, :, :]
            + 0.587 * images[:, 1:2, :, :]
            + 0.114 * images[:, 2:3, :, :]
        )

        mean_edge, _ = self.edge_detector(gray)  # (B,)

        # Fraction of pixels exceeding reflectance threshold
        bright_ratio = (gray > self.brightness_threshold).float().mean(dim=[1, 2, 3])  # (B,)

        # Ridge detection predicate
        is_ridge = (mean_edge >= self.edge_threshold) & (bright_ratio >= self.brightness_threshold)

        # Continuous boost scaling from edge excess
        edge_excess = torch.clamp(mean_edge - self.edge_threshold, min=0.0)
        denom = max(1.0 - self.edge_threshold, 1e-6)
        raw_boost = torch.clamp(
            (edge_excess / denom) * self.max_ridge_boost,
            0.0,
            self.max_ridge_boost,
        )
        boost = raw_boost * is_ridge.float()  # (B,)

        adjusted_logits = logits.clone()
        adjusted_logits[:, self.snow_idx] += boost
        adjusted_logits[:, self.cloud_idx] -= boost * 0.5

        diagnostics = {
            "sobel_energy": mean_edge,
            "is_ridge": is_ridge,
            "ridge_boost": boost,
        }

        return adjusted_logits, diagnostics
