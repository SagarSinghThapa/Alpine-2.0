"""Quick smoke test for the refactored Swin-T architecture."""
import torch
from core.terrain_classifier import SwinTerrainHead

print("Loading Swin-T with Early Fusion (4-ch)...")
model = SwinTerrainHead()
model.eval()

x = torch.randn(1, 3, 224, 224)

print("Running forward pass (month=8)...")
with torch.no_grad():
    out, diag = model(x, month=8)

print(f"Output shape: {out.shape}")
print(f"Elevation diag: {diag}")
probs = out[0].tolist()
from config import TERRAIN_CLASSES
for cls, p in zip(TERRAIN_CLASSES, probs):
    print(f"  {cls:>10s}: {p:.4f}")
print(f"Sum: {out[0].sum().item():.4f}")
print("[PASS] Full model forward pass OK")
