"""
Phase 6 Resumable Training for Swin Terrain Classifier

Features:
- Fixed Data Split (train_data_dir vs val_data_dir)
- Atomic Checkpointing (last_model.pt after every epoch, best_model.pt)
- Automatic Resumability
- Mixed Precision (AMP) and Gradient Accumulation (steps=4)
- Early Stopping
- Persistent CSV logging
- Graceful KeyboardInterrupt and CUDA OOM handling
"""

import os
import sys
import argparse
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import f1_score
import random

# Ensure the alpine_explorer package is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (TERRAIN_CLASSES, NUM_CLASSES, SWIN_MODEL_NAME)
from core.terrain_classifier import SwinTerrainHead
from core.loss import WeightedTerrainLoss

# ═══════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════
class Phase4Dataset(Dataset):
    """Loads Phase 4 patches dynamically from large GeoTIFFs via Window extraction."""
    def __init__(self, csv_path, satellite_dir, split, processor):
        self.satellite_dir = satellite_dir
        self.processor = processor
        self.samples = []
        
        # Build a fast lookup for all TIFs in satellite_data
        self.scene_paths = {}
        for root, _, files in os.walk(satellite_dir):
            for f in files:
                if f.endswith(".tif"):
                    self.scene_paths[f] = os.path.join(root, f)

        if not os.path.exists(csv_path):
            print(f"⚠️  Missing CSV at {csv_path}. Dataset will be empty.")
            return

        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"].upper() != split:
                    continue
                
                # Validation uses human_label, Train uses pseudo_label
                label_str = row.get("human_label") if split in ["VALIDATION", "TEST"] else row.get("pseudo_label")
                if not label_str or label_str.strip().lower() == "skip" or label_str.strip().lower() not in TERRAIN_CLASSES:
                    continue
                
                cls_idx = TERRAIN_CLASSES.index(label_str.strip().lower())
                scene = row["scene"].strip()
                x = int(row["x"])
                y = int(row["y"])
                
                parts = scene.split('_')
                city = parts[0].capitalize()
                month_str = parts[1][:3]
                month_map = {"jan":1, "feb":2, "mar":3, "apr":4, "may":5, "jun":6,
                             "jul":7, "aug":8, "sep":9, "oct":10, "nov":11, "dec":12}
                month = month_map.get(month_str.lower(), 6)
                
                # Only add if the scene actually exists
                if scene in self.scene_paths:
                    self.samples.append((scene, x, y, cls_idx, month, city))
                
        print(f"📦  Loaded {len(self.samples)} {split} samples from {csv_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        scene, x, y, label, month, city = self.samples[idx]
        filepath = self.scene_paths[scene]

        import rasterio
        from rasterio.windows import Window
        from core.tif_loader import TifLoader

        with rasterio.open(filepath) as src:
            window = Window(x, y, 224, 224)
            num_bands = src.count

            if num_bands == 8:
                b = src.read(2, window=window)
                g = src.read(4, window=window)
                r = src.read(6, window=window)
            elif num_bands >= 3:
                b = src.read(1, window=window)
                g = src.read(2, window=window)
                r = src.read(3, window=window)
            else:
                b = g = r = src.read(1, window=window)

            img_array = np.dstack((r, g, b))
            if img_array.max() > 255:
                img_array = np.clip(img_array, 0, 10000)
                img_array = (img_array / 10000.0 * 255).astype(np.uint8)
            else:
                img_array = img_array.astype(np.uint8)

            pil_img = Image.fromarray(img_array, mode='RGB')
            inputs = self.processor(images=pil_img, return_tensors="pt")
            rgb_pixels = inputs.pixel_values.squeeze(0)

        class _SilentLogger:
            def log(self, *args): pass

        loader = TifLoader(_SilentLogger(), satellite_dir=self.satellite_dir)
        dem_arr = loader.load_dem_tile(city)
        dem_tensor = torch.tensor(dem_arr).unsqueeze(0)
        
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
# Checkpoint Helper
# ═══════════════════════════════════════════════════════════════════════
def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, val_loss, val_acc, args, seed=42):
    """Atomic saving of a resumable checkpoint."""
    tmp_path = path + ".tmp"
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "args": vars(args),
        "seed": seed
    }, tmp_path)
    os.replace(tmp_path, path)

# ═══════════════════════════════════════════════════════════════════════
# Training Loop
# ═══════════════════════════════════════════════════════════════════════
def train(args):
    # Set Global Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")

    from transformers import AutoImageProcessor
    processor = AutoImageProcessor.from_pretrained(SWIN_MODEL_NAME)

    # ── Dataset (Strict Split) ──
    train_ds = Phase4Dataset(args.train_csv, args.satellite_dir, "TRAIN", processor)
    val_ds = Phase4Dataset(args.val_csv, args.satellite_dir, "VALIDATION", processor)

    print(f"📊  Train Patches: {len(train_ds)} | Validation Patches: {len(val_ds)}")
    
    assert len(train_ds) == 16911, f"Expected exactly 16,911 train patches, found {len(train_ds)}"
    assert len(val_ds) == 55, f"Expected exactly 55 validation patches, found {len(val_ds)}"

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # ── Model ──
    model = SwinTerrainHead(backbone_name=SWIN_MODEL_NAME).to(device)
    
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    print(f"🔓  Trainable parameters: {len(trainable)}")
    
    if args.dry_run:
        print("✅ Dry run complete. Datasets and model instantiated successfully.")
        sys.exit(0)

    criterion = WeightedTerrainLoss().to(device)
    
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr * 0.1, "weight_decay": 1e-4},
        {"params": head_params,     "lr": args.lr,       "weight_decay": 1e-4},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # ── Initialize Log File ──
    log_exists = os.path.exists(args.log_file)
    with open(args.log_file, "a", newline="") as f:
        writer = csv.writer(f)
        if not log_exists:
            writer.writerow(["Epoch", "Train_Loss", "Train_Acc", "Val_Loss", "Val_Acc", "Val_Macro_F1"])

    start_epoch = 1
    best_val_loss = float("inf")
    patience_counter = 0

    # ── Auto-Resume ──
    last_ckpt_path = os.path.join(args.checkpoint_dir, "last_model.pt")
    if os.path.exists(last_ckpt_path):
        print(f"🔄 Found checkpoint at {last_ckpt_path}. Attempting to resume...")
        try:
            checkpoint = torch.load(last_ckpt_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            if checkpoint.get("scaler_state_dict"):
                scaler.load_state_dict(checkpoint["scaler_state_dict"])
            start_epoch = checkpoint["epoch"] + 1
            best_val_loss = checkpoint.get("val_loss", float("inf"))
            print(f"✅ Resumed from epoch {start_epoch - 1}")
        except Exception as e:
            print(f"❌ Failed to resume: {e}. Starting from scratch.")
    else:
        print("🌱 No complete checkpoint found. Starting from pretrained Swin-Tiny.")

    # ── Training ──
    epoch = start_epoch
    val_acc = 0.0
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            total_loss, correct, total, total_type_b = 0.0, 0, 0, 0

            optimizer.zero_grad()
            for i, batch in enumerate(train_loader):
                pv     = batch["pixel_values"].to(device)
                dem    = batch["dem"].to(device)
                elev   = batch["elevation"].to(device)
                labels = batch["label"].to(device)
                months = batch["month"].to(device)

                with torch.cuda.amp.autocast():
                    emb, dims = model.backbone.embeddings(pv)
                    dem_tokens = model.dem_encoder(dem)
                    gate       = torch.sigmoid(model.dem_gate)
                    emb        = emb + gate * dem_tokens

                    emb = model.temporal_embedding(emb, months)
                    enc = model.backbone.encoder(emb, dims, output_attentions=False, output_hidden_states=False)
                    seq    = model.backbone.layernorm(enc[0])
                    pooled = seq.mean(dim=1)
                    x      = model.norm(pooled)
                    x      = model.fc1(x)
                    x      = model.gelu(x)
                    x      = model.dropout(x)
                    logits = model.fc2(x)

                    loss, loss_diag = criterion(logits, labels, pixel_values=pv, elevation=elev, month=months)
                    loss = loss / args.accum_steps

                scaler.scale(loss).backward()

                if (i + 1) % args.accum_steps == 0 or (i + 1) == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                total_loss   += loss.item() * pv.size(0) * args.accum_steps
                total_type_b += loss_diag["type_b_hard_negatives"]
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total   += pv.size(0)

            train_loss = total_loss / max(total, 1)
            train_acc  = correct / max(total, 1) * 100
            scheduler.step()

            # ── Validation ──
            model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            all_preds, all_labels = [], []
            
            with torch.no_grad():
                for batch in val_loader:
                    pv     = batch["pixel_values"].to(device)
                    dem    = batch["dem"].to(device)
                    elev   = batch["elevation"].to(device)
                    labels = batch["label"].to(device)
                    months = batch["month"].to(device)

                    with torch.cuda.amp.autocast():
                        emb, dims = model.backbone.embeddings(pv)
                        dem_tokens = model.dem_encoder(dem)
                        gate       = torch.sigmoid(model.dem_gate)
                        emb        = emb + gate * dem_tokens

                        emb = model.temporal_embedding(emb, months)
                        enc = model.backbone.encoder(emb, dims, output_attentions=False, output_hidden_states=False)
                        seq    = model.backbone.layernorm(enc[0])
                        pooled = seq.mean(dim=1)
                        x      = model.norm(pooled)
                        x      = model.fc1(x)
                        x      = model.gelu(x)
                        x      = model.dropout(x)
                        logits = model.fc2(x)

                        loss, _ = criterion(logits, labels, pixel_values=pv, elevation=elev, month=months)
                        val_loss += loss.item() * pv.size(0)
                        
                    preds = logits.argmax(dim=1)
                    val_correct += (preds == labels).sum().item()
                    val_total   += pv.size(0)
                    
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

            val_loss /= max(val_total, 1)
            val_acc   = val_correct / max(val_total, 1) * 100
            val_macro_f1 = f1_score(all_labels, all_preds, average='macro') if val_total > 0 else 0.0

            print(f"Epoch {epoch:03d}/{args.epochs} │ "
                  f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.1f}% │ "
                  f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.1f}%  F1: {val_macro_f1:.4f} │ "
                  f"Type-B HN: {total_type_b} │ "
                  f"LR: {scheduler.get_last_lr()[0]:.2e}")

            # ── Persistent Logging ──
            with open(args.log_file, "a", newline="") as f:
                csv.writer(f).writerow([epoch, train_loss, train_acc, val_loss, val_acc, val_macro_f1])

            # ── Atomic Checkpoint (Every Epoch) ──
            save_checkpoint(last_ckpt_path, model, optimizer, scheduler, scaler, epoch, val_loss, val_acc, args, args.seed)
            
            # ── Early Stopping & Best Model ──
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_ckpt_path = os.path.join(args.checkpoint_dir, "best_model.pt")
                save_checkpoint(best_ckpt_path, model, optimizer, scheduler, scaler, epoch, val_loss, val_acc, args, args.seed)
                print(f"    💾  Saved best checkpoint → {best_ckpt_path}")
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print(f"🛑 Early stopping triggered after {patience_counter} epochs without improvement.")
                    break

        # ── Save final model ──
        final_path = os.path.join(args.checkpoint_dir, "final_model.pt")
        save_checkpoint(final_path, model, optimizer, scheduler, scaler, epoch, best_val_loss, val_acc, args, args.seed)
        print(f"\n✅  Training complete.  Final model → {final_path}")

    except KeyboardInterrupt:
        print("\n⚠️ KeyboardInterrupt caught! Saving emergency checkpoint...")
        save_checkpoint(last_ckpt_path, model, optimizer, scheduler, scaler, epoch, best_val_loss, val_acc, args, args.seed)
        print("💾 Emergency checkpoint saved safely. Exiting.")
        sys.exit(0)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("\n❌ CUDA OOM caught! Attempting to save emergency checkpoint...")
            try:
                model.cpu()
                save_checkpoint(last_ckpt_path, model, None, None, None, epoch, best_val_loss, val_acc, args, args.seed)
                print("💾 Emergency checkpoint saved to CPU successfully.")
            except Exception as e2:
                print(f"Failed to save emergency OOM checkpoint: {e2}")
            sys.exit(1)
        else:
            raise e


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 6 Resumable Swin-T Training")
    parser.add_argument("--train_csv", type=str, default="scratch/train_tasks_v2.csv", help="Path to training CSV")
    parser.add_argument("--val_csv", type=str, default="scratch/gui_patches_v2/gui_tasks_v2.csv", help="Path to validation CSV")
    parser.add_argument("--satellite_dir", type=str, default="satellite_data", help="Directory containing GeoTIFFs")
    parser.add_argument("--epochs", type=int, default=30, help="Number of max epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--accum_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--log_file", type=str, default="./training_log.csv", help="Path to CSV training log")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed")
    parser.add_argument("--dry_run", action="store_true", help="Perform lightweight startup/dataset check without launching training")
    args = parser.parse_args()
    
    train(args)
