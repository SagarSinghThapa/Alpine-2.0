"""
Modular Multispectral Input Adapter for Alpine Explorer 2.0.

Implements ARCH-01 and decisions D-01, D-02, D-03, D-04:
- Ingestion of heterogeneous spectral imagery (C in {3, 4, 8} channels)
- Bias-free 1x1 Conv2d projection mapping C -> 3
- Identity + Zero-Initialization: primary RGB channels (0, 1, 2) set to I_3,
  auxiliary channels (3..N) set to exact 0.0
- Learnable sigmoid residual gate initialized to -3.0 (sigmoid(-3.0) ≈ 0.0474)
- Step 0 mathematical identity: x_adapted == x[:, :3] with exact numerical equality
"""

from typing import Any, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

# Canonical SuperDove band permutation to Red, Green, Blue, Coastal, Green I, Yellow, RedEdge, NIR
# 0-indexed mapping from standard 8-band SuperDove wavelength order [B1..B8]:
# B1: Coastal Blue (idx 0) -> 3
# B2: Blue (idx 1)         -> 2
# B3: Green I (idx 2)      -> 4
# B4: Green II (idx 3)     -> 1
# B5: Yellow (idx 4)       -> 5
# B6: Red (idx 5)          -> 0
# B7: RedEdge (idx 6)      -> 6
# B8: NIR (idx 7)          -> 7
SUPERDOVE_TO_CANONICAL_INDICES = [5, 3, 1, 0, 2, 4, 6, 7]


def reorder_superdove_to_canonical(tensor: torch.Tensor) -> torch.Tensor:
    """
    Permutes an 8-band SuperDove tensor from native wavelength order [B1..B8]
    to canonical order: [Red, Green, Blue, Coastal, Green I, Yellow, RedEdge, NIR].
    
    Accepts 4D tensor (B, 8, H, W) or 3D tensor (8, H, W).
    """
    if tensor.shape[-3] != 8:
        raise ValueError(f"Expected 8 channels at channel dimension, got {tensor.shape[-3]}")
    if tensor.ndim == 4:
        return tensor[:, SUPERDOVE_TO_CANONICAL_INDICES, :, :]
    elif tensor.ndim == 3:
        return tensor[SUPERDOVE_TO_CANONICAL_INDICES, :, :]
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {tensor.ndim}D tensor")


class MultispectralInputAdapter(nn.Module):
    """
    Dynamically projects multispectral satellite imagery (3, 4, or 8 channels)
    into 3-channel RGB representation for standard Swin patch embedding.
    
    Features:
    - Zero bias 1x1 Conv2d adapter.
    - Identity initialization for RGB (channels 0, 1, 2) and zero-initialization
      for auxiliary channels (3..N).
    - Learnable scalar residual gate alpha initialized to -3.0 (sigmoid(-3.0) ≈ 0.0474).
    - Step 0 guarantee: x_adapted is mathematically identical to x[:, :3].
    - Dynamic channel adaptation supporting 3, 4, or 8 channels at inference.
    """
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        init_gate_val: float = -3.0,
    ) -> None:
        super().__init__()
        if in_channels < 3:
            raise ValueError(f"in_channels must be at least 3 (RGB), got {in_channels}")
        if out_channels != 3:
            raise ValueError(f"out_channels must be 3 (RGB target for Swin), got {out_channels}")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.init_gate_val = init_gate_val

        self.adapter_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.spectral_gate = nn.Parameter(torch.tensor([init_gate_val], dtype=torch.float32))

        self._init_weights()

    def _init_weights(self) -> None:
        """
        Initializes weights such that:
        - RGB channels (0, 1, 2) form exact 3x3 Identity matrix I_3.
        - Auxiliary channels (3..N) are strictly zero.
        """
        with torch.no_grad():
            self.adapter_conv.weight.data.zero_()
            self.adapter_conv.weight.data[:3, :3, 0, 0] = torch.eye(3)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Forward pass for multispectral adapter.
        
        Args:
            x: Tensor of shape (B, C, H, W) where C >= 3.
               Channels must strictly follow canonical ordering:
               0: Red, 1: Green, 2: Blue, 3..N: Auxiliary.
               
        Returns:
            Tuple of:
                - x_adapted: (B, 3, H, W) adapted RGB representation
                - diagnostics: Dict containing telemetry metadata:
                    - 'spectral_gate': float scalar value of sigmoid(spectral_gate)
                    - 'aux_channels': int count of auxiliary bands ingested
        """
        if x.ndim != 4:
            raise ValueError(
                f"Expected 4D input tensor (B, C, H, W), got {x.ndim}D tensor with shape {tuple(x.shape)}"
            )

        b, c, h, w = x.shape
        if c < 3:
            raise ValueError(
                f"Expected at least 3 channels (RGB), got {c} channels with shape {tuple(x.shape)}"
            )

        x_rgb = x[:, :3, :, :]

        # Pure RGB input bypasses adapter and requires zero gate contribution
        if c == 3:
            return x_rgb, {"spectral_gate": 0.0, "aux_channels": 0}

        # Multi-band input (C > 3)
        # Support dynamic adaptation if input C differs from module in_channels
        if c == self.in_channels:
            x_proj = self.adapter_conv(x)
        elif c < self.in_channels:
            # Sliced submatrix projection
            weight_slice = self.adapter_conv.weight[:, :c, :, :]
            x_proj = F.conv2d(x, weight_slice, stride=1, padding=0)
        else:
            # Sliced input tensor to configured in_channels
            weight = self.adapter_conv.weight
            x_proj = F.conv2d(x[:, :self.in_channels, :, :], weight, stride=1, padding=0)

        gamma = torch.sigmoid(self.spectral_gate)

        # Gated residual addition:
        # At step 0, since adapter_conv[:, :3] == I_3 and adapter_conv[:, 3:] == 0:
        # x_proj == x_rgb, so (x_proj - x_rgb) == 0.
        # Thus x_adapted == x_rgb with exact numerical equality.
        x_adapted = x_rgb + gamma * (x_proj - x_rgb)

        diagnostics = {
            "spectral_gate": float(gamma.detach().cpu().item()),
            "aux_channels": c - 3,
        }

        return x_adapted, diagnostics
