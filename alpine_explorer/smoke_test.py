import os
import sys
import torch
from config import SWIN_MODEL_NAME
from transformers import AutoImageProcessor
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase6_train import Phase4Dataset, save_checkpoint
from core.terrain_classifier import SwinTerrainHead
from core.loss import WeightedTerrainLoss
from torch.utils.data import DataLoader

def smoke_test():
    print("=== Phase 6 GPU Smoke Test ===")
    has_gpu = torch.cuda.is_available()
    print(f"CUDA Available to PyTorch: {has_gpu}")
    
    if has_gpu:
        print(f"GPU Detected: {torch.cuda.get_device_name(0)}")
        device = torch.device("cuda")
    else:
        print("WARNING: GPU not detected by PyTorch! Running on CPU for smoke test.")
        device = torch.device("cpu")
        
    print("\n--- 1. Initialization ---")
    processor = AutoImageProcessor.from_pretrained(SWIN_MODEL_NAME)
    
    train_ds = Phase4Dataset("scratch/train_tasks_v2.csv", "satellite_data", "TRAIN", processor)
    val_ds = Phase4Dataset("scratch/gui_patches_v2/gui_tasks_v2.csv", "satellite_data", "VALIDATION", processor)
    
    print(f"Asserting counts...")
    assert len(train_ds) == 16698, "Train count mismatch!"
    assert len(val_ds) == 55, "Val count mismatch!"
    
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)
    
    model = SwinTerrainHead(backbone_name=SWIN_MODEL_NAME).to(device)
    criterion = WeightedTerrainLoss().to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=has_gpu)
    
    print("\n--- 2. Forward/Backward Pass (Train) ---")
    model.train()
    optimizer.zero_grad()
    
    # Just run 2 batches (which is less than accum_steps=4) and then force an optimizer step
    for i, batch in enumerate(train_loader):
        if i >= 2: break
        
        pv = batch["pixel_values"].to(device)
        dem = batch["dem"].to(device)
        elev = batch["elevation"].to(device)
        labels = batch["label"].to(device)
        months = batch["month"].to(device)
        
        print(f"Batch {i+1} loaded. Shape: {pv.shape}")
        
        with torch.cuda.amp.autocast(enabled=has_gpu):
            emb, dims = model.backbone.embeddings(pv)
            dem_tokens = model.dem_encoder(dem)
            gate = torch.sigmoid(model.dem_gate)
            emb = emb + gate * dem_tokens
            emb = model.temporal_embedding(emb, months)
            enc = model.backbone.encoder(emb, dims, output_attentions=False, output_hidden_states=False)
            seq = model.backbone.layernorm(enc[0])
            pooled = seq.mean(dim=1)
            x = model.norm(pooled)
            x = model.fc1(x)
            x = model.gelu(x)
            x = model.dropout(x)
            logits = model.fc2(x)
            
            loss, _ = criterion(logits, labels, pixel_values=pv, elevation=elev, month=months)
            loss = loss / 4.0 # accum_steps
            
        print(f"Forward Pass successful. Loss: {loss.item()}")
        
        scaler.scale(loss).backward()
        print("Backward Pass successful.")
        
    print("\n--- 3. Optimizer Step ---")
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    print("Optimizer Step successful.")
    
    print("\n--- 4. Validation Pass ---")
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= 1: break
            pv = batch["pixel_values"].to(device)
            dem = batch["dem"].to(device)
            elev = batch["elevation"].to(device)
            labels = batch["label"].to(device)
            months = batch["month"].to(device)
            
            with torch.cuda.amp.autocast(enabled=has_gpu):
                emb, dims = model.backbone.embeddings(pv)
                dem_tokens = model.dem_encoder(dem)
                gate = torch.sigmoid(model.dem_gate)
                emb = emb + gate * dem_tokens
                emb = model.temporal_embedding(emb, months)
                enc = model.backbone.encoder(emb, dims, output_attentions=False, output_hidden_states=False)
                seq = model.backbone.layernorm(enc[0])
                pooled = seq.mean(dim=1)
                x = model.norm(pooled)
                x = model.fc1(x)
                x = model.gelu(x)
                x = model.dropout(x)
                logits = model.fc2(x)
                loss, _ = criterion(logits, labels, pixel_values=pv, elevation=elev, month=months)
            print(f"Val Forward Pass successful. Loss: {loss.item()}")
            
    print("\n--- 5. Checkpoint Behavior ---")
    class DummyArgs:
        pass
    dummy_args = DummyArgs()
    dummy_args.seed = 42
    save_checkpoint("scratch/smoke_test_ckpt.pt", model, optimizer, None, scaler, 1, 9.9, 0.0, dummy_args)
    print(f"Checkpoint saved safely: {os.path.exists('scratch/smoke_test_ckpt.pt')}")
    
    print("\n✅ SMOKE TEST COMPLETED SUCCESSFULLY.")

if __name__ == "__main__":
    smoke_test()

    print(f'Peak VRAM (MB): {torch.cuda.max_memory_allocated(0)/(1024**2):.2f}')
