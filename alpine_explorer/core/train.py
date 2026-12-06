"""
Training Scaffold for Swin Terrain Classifier

Fine-tunes the enhanced Swin-T model (4-ch Early Fusion + Temporal +
Spectral Gate) on labelled satellite terrain data using the Weighted
Cross-Entropy loss with 5× snow-cloud penalty.

Usage
-----
    python train.py --data_dir ./training_data --epochs 30 --lr 1e-4

Data Layout
-----------
    training_data/
        images/
            sample_001.tif   (≥ 8-band GeoTIFF)
            sample_002.tif
            ...
        labels.csv           (columns: filename, class, month)

The script creates checkpoints in ./checkpoints/ and logs to console.
"""

import os
import sys
import argparse
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image

# Ensure the alpine_explorer package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (TERRAIN_CLASSES, NUM_CLASSES, SWIN_MODEL_NAME)
from core.terrain_classifier import SwinTerrainHead
from core.loss import WeightedTerrainLoss
from core.pipeline_logger import PipelineLogger


# ═══════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════
class TerrainDataset(Dataset):
    """Loads 8-band GeoTIFFs + labels for terrain classification.

    Expected labels.csv columns: filename, class, month[, city]
    - city column is optional; if present, load_dem_tile() uses it.
      If absent, a flat scalar DEM fallback is used.

    Each sample returns:
        pixel_values: (3, 224, 224)  — RGB normalized by HF processor
        dem:          (1, 224, 224)  — elevation tile normalized to [0, 1]
        label:        int             — class index into TERRAIN_CLASSES
        month:        int             — 1…12
    """

    def __init__(self, data_dir, processor):
        self.data_dir = data_dir
        self.processor = processor
        self.image_dir = os.path.join(data_dir, "images")
        self.samples = []  # list of (filename, class_idx, month, city_or_None)

        labels_path = os.path.join(data_dir, "labels.csv")
        if not os.path.exists(labels_path):
            raise FileNotFoundError(
                f"Missing labels.csv at {labels_path}. "
                f"Expected columns: filename, class, month[, city]"
            )

        with open(labels_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cls_name = row["class"].strip().lower()
                if cls_name not in TERRAIN_CLASSES:
                    print(f"⚠️  Skipping unknown class '{cls_name}' in {row['filename']}")
                    continue
                cls_idx = TERRAIN_CLASSES.index(cls_name)
                month = int(row["month"])
                city = row.get("city", "").strip() or None
                self.samples.append((row["filename"].strip(), cls_idx, month, city))

        print(f"📦  Loaded {len(self.samples)} samples from {labels_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, label, month, city = self.samples[idx]
        filepath = os.path.join(self.image_dir, filename)

        import rasterio
        from rasterio.enums import Resampling
        from core.tif_loader import TifLoader

        with rasterio.open(filepath) as src:
            out_shape = (224, 224)
            num_bands = src.count

            # ── RGB ──
            if num_bands == 8:
                b = src.read(2, out_shape=out_shape, resampling=Resampling.bilinear)
                g = src.read(4, out_shape=out_shape, resampling=Resampling.bilinear)
                r = src.read(6, out_shape=out_shape, resampling=Resampling.bilinear)
            elif num_bands >= 3:
                b = src.read(1, out_shape=out_shape, resampling=Resampling.bilinear)
                g = src.read(2, out_shape=out_shape, resampling=Resampling.bilinear)
                r = src.read(3, out_shape=out_shape, resampling=Resampling.bilinear)
            else:
                b = g = r = src.read(1, out_shape=out_shape, resampling=Resampling.bilinear)

            img_array = np.dstack((r, g, b))
            if img_array.max() > 255:
                img_array = np.clip(img_array, 0, 10000)
                img_array = (img_array / 10000.0 * 255).astype(np.uint8)
            else:
                img_array = img_array.astype(np.uint8)

            pil_img = Image.fromarray(img_array, mode='RGB')
            inputs = self.processor(images=pil_img, return_tensors="pt")
            rgb_pixels = inputs.pixel_values.squeeze(0)  # (3, 224, 224)

        # ── DEM tile ──
        # TifLoader.load_dem_tile() always returns a valid array (scalar fallback)
        class _SilentLogger:
            """Suppress DEM log noise during dataset iteration."""
            def log(self, *args): pass

        loader = TifLoader(_SilentLogger(), satellite_dir=os.path.join(self.data_dir, "..", "satellite_data"))
        dem_arr = loader.load_dem_tile(city) if city else np.full((224, 224), 0.35, dtype=np.float32)
        dem_tensor = torch.tensor(dem_arr).unsqueeze(0)  # (1, 224, 224)
        
        from config import HILL_STATIONS
        station_elev = HILL_STATIONS.get(city, {}).get("elevation", 2000) if city else 2000

        return {
            "pixel_values": rgb_pixels,
            "dem":          dem_tensor,
            "elevation":    torch.tensor(station_elev, dtype=torch.float32),
            "label":        torch.tensor(label, dtype=torch.long),
            "month":        torch.tensor(month, dtype=torch.long),
        }


# ═══════════════════════════════════════════════════════════════════════
# Training Loop
# ═══════════════════════════════════════════════════════════════════════
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")

    # ── Processor ──
    from transformers import AutoImageProcessor
    processor = AutoImageProcessor.from_pretrained(SWIN_MODEL_NAME)

    # ── Dataset ──
    dataset = TerrainDataset(args.data_dir, processor)
    val_size = max(1, int(len(dataset) * 0.2))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size],
                                     generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                               shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=0, pin_memory=True)

    print(f"📊  Train: {len(train_ds)} | Val: {len(val_ds)}")

    # ── Model ──
    model = SwinTerrainHead(backbone_name=SWIN_MODEL_NAME).to(device)
    model.train()

    # Unfreeze classification head + temporal embedding (backbone stays frozen
    # except the 4th-channel projection which is already unfrozen)
    trainable = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable.append(name)
    print(f"🔓  Trainable parameters: {len(trainable)}")
    for name in trainable:
        print(f"     • {name}")

    # ── Loss + Optimiser (differential learning rates) ──
    # Backbone stages 2 & 3 use a 10× lower LR than the head/temporal layers.
    # This prevents catastrophic forgetting while allowing satellite adaptation.
    criterion = WeightedTerrainLoss().to(device)

    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name:
            backbone_params.append(param)   # stages 2,3 + layernorm
        else:
            head_params.append(param)       # head, temporal embedding

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.1, "weight_decay": 1e-4},
            {"params": head_params,     "lr": args.lr,       "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )


    # ── Checkpoint directory ──
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_val_loss = float("inf")

    # ── Training ──
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, correct, total, total_type_b = 0.0, 0, 0, 0

        for batch in train_loader:
            pv     = batch["pixel_values"].to(device)  # (B, 3, 224, 224)
            dem    = batch["dem"].to(device)            # (B, 1, 224, 224)
            elev   = batch["elevation"].to(device)      # (B,)
            labels = batch["label"].to(device)
            months = batch["month"].to(device)

            optimizer.zero_grad()

            # ── Forward pass: manual unroll to get raw logits for the loss ──
            emb, dims = model.backbone.embeddings(pv)

            # DEM mid-fusion (Fix 2)
            dem_tokens = model.dem_encoder(dem)
            gate       = torch.sigmoid(model.dem_gate)
            emb        = emb + gate * dem_tokens

            emb = model.temporal_embedding(emb, months)
            enc = model.backbone.encoder(emb, dims,
                                          output_attentions=False,
                                          output_hidden_states=False)
            seq    = model.backbone.layernorm(enc[0])
            pooled = seq.mean(dim=1)
            x      = model.norm(pooled)
            x      = model.fc1(x)
            x      = model.gelu(x)
            x      = model.dropout(x)
            logits = model.fc2(x)

            # Fix 3: pass pixel_values for Sobel edge weight + HNM gate
            loss, loss_diag = criterion(logits, labels, pixel_values=pv, elevation=elev, month=months)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss   += loss.item() * pv.size(0)
            total_type_b += loss_diag["type_b_hard_negatives"]
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += pv.size(0)

        train_loss = total_loss / total
        train_acc  = correct / total * 100
        scheduler.step()

        # ── Validation ──
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                pv     = batch["pixel_values"].to(device)
                dem    = batch["dem"].to(device)
                elev   = batch["elevation"].to(device)
                labels = batch["label"].to(device)
                months = batch["month"].to(device)

                emb, dims = model.backbone.embeddings(pv)

                # DEM mid-fusion (mirrors training)
                dem_tokens = model.dem_encoder(dem)
                gate       = torch.sigmoid(model.dem_gate)
                emb        = emb + gate * dem_tokens

                emb = model.temporal_embedding(emb, months)
                enc = model.backbone.encoder(emb, dims,
                                              output_attentions=False,
                                              output_hidden_states=False)
                seq    = model.backbone.layernorm(enc[0])
                pooled = seq.mean(dim=1)
                x      = model.norm(pooled)
                x      = model.fc1(x)
                x      = model.gelu(x)
                x      = model.dropout(x)
                logits = model.fc2(x)

                # Fix 3: pass pixel_values for Sobel weight (HNM skipped in val)
                loss, _ = criterion(logits, labels, pixel_values=pv, elevation=elev, month=months)
                val_loss += loss.item() * pv.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total   += pv.size(0)

        val_loss /= max(val_total, 1)
        val_acc   = val_correct / max(val_total, 1) * 100

        print(f"Epoch {epoch:03d}/{args.epochs} │ "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.1f}% │ "
              f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.1f}% │ "
              f"Type-B HN: {total_type_b} │ "
              f"LR: {scheduler.get_last_lr()[0]:.2e}")

        # ── Checkpoint best model ──
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(args.checkpoint_dir, "best_model.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
            }, ckpt_path)
            print(f"    💾  Saved best checkpoint → {ckpt_path}")

    # ── Save final model ──
    final_path = os.path.join(args.checkpoint_dir, "final_model.pt")
    torch.save(model.state_dict(), final_path)
    print(f"\n✅  Training complete.  Final model → {final_path}")


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Swin-T Terrain Classifier")
    parser.add_argument("--data_dir", type=str, default="./training_data",
                        help="Path to training data directory")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints",
                        help="Directory to save model checkpoints")
    args = parser.parse_args()
    train(args)
