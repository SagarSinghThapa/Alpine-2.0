# ---------------------------------------------------------
# COLAB SCRIPT: Swin Transformer Satellite Training Test
# ---------------------------------------------------------
# INSTRUCTIONS:
# 1. Upload your two Manali April 2026 .tif files to your Google Drive.
# 2. Open Google Colab, create a new Notebook, and change Runtime to "T4 GPU".
# 3. Mount your Google Drive in Colab.
# 4. Copy and paste the code below into cells as indicated.

# ==========================================
# CELL 1: Install Required Libraries
# ==========================================
!pip install rasterio transformers torch torchvision

# ==========================================
# CELL 2: Import Libraries & Setup
# ==========================================
import rasterio
from rasterio.windows import Window
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import SwinForImageClassification
import numpy as np
import os

# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ==========================================
# CELL 3: The Dataset Class (Image Patcher)
# ==========================================
# A Swin Transformer requires 224x224 pixel images.
# This class reads your massive 2GB TIF and slices it into 224x224 patches on the fly.
class SatellitePatchDataset(Dataset):
    def __init__(self, tif_path, udm_path, patch_size=224):
        self.tif_path = tif_path
        self.udm_path = udm_path
        self.patch_size = patch_size
        
        # Open datasets to get dimensions
        with rasterio.open(self.tif_path) as src:
            self.width = src.width
            self.height = src.height
            
        # Calculate how many full 224x224 patches fit in the image
        self.cols = self.width // patch_size
        self.rows = self.height // patch_size
        self.num_patches = self.cols * self.rows
        print(f"Image sliced into {self.num_patches} patches of {patch_size}x{patch_size}.")

    def __len__(self):
        return self.num_patches

    def __getitem__(self, idx):
        # Calculate exactly where this patch is located
        row = idx // self.cols
        col = idx % self.cols
        window = Window(col * self.patch_size, row * self.patch_size, self.patch_size, self.patch_size)
        
        # Read the image and mask for just this 224x224 patch
        with rasterio.open(self.tif_path) as src:
            # PlanetScope 8-band: Red=6, Green=4, Blue=2. We grab RGB for the base Swin model.
            img_patch = src.read([6, 4, 2], window=window) 
            
        with rasterio.open(self.udm_path) as udm:
            mask_patch = udm.read(1, window=window)
            
        # 1. Normalize image pixels to [0, 1]
        img_patch = img_patch.astype(np.float32) / 10000.0  # Planet Reflectance scale
        img_patch = np.clip(img_patch, 0, 1)
        
        # 2. Create a label based on the UDM2 mask
        # In UDM2, class 4 is typically Snow. Class 5 is Cloud.
        # For this test, let's say: Is this patch mostly snow? (1 = Yes, 0 = No)
        snow_pixels = np.sum(mask_patch == 4)
        total_pixels = self.patch_size * self.patch_size
        
        # If more than 30% of the patch is snow, label it 1.
        label = 1 if (snow_pixels / total_pixels) > 0.3 else 0
        
        return torch.tensor(img_patch), torch.tensor(label)


# ==========================================
# CELL 4: The Full Training Loop (with Progress Bar)
# ==========================================
from tqdm import tqdm

def run_full_training():
    # UPDATE THESE PATHS to point to your files in Google Drive!
    TIF_FILE = "/content/drive/MyDrive/manali_apr26_composite.tif" 
    UDM_FILE = "/content/drive/MyDrive/manali_apr26_udm2.tif"
    
    if not os.path.exists(TIF_FILE) or not os.path.exists(UDM_FILE):
        print("ERROR: File paths incorrect! Please check TIF_FILE and UDM_FILE.")
        return

    # 1. Load Full Dataset
    full_dataset = SatellitePatchDataset(TIF_FILE, UDM_FILE)
    
    # 2. Split into 80% Train and 20% Validation
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    # 3. Use Batch Size 32 (Makes training 4x faster!)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    print(f"Total Patches: {len(full_dataset)} | Training on: {train_size} | Validating on: {val_size}")
    
    # 4. Load Pretrained Swin Transformer
    print("Loading Swin Transformer...")
    model = SwinForImageClassification.from_pretrained(
        "microsoft/swin-tiny-patch4-window7-224",
        num_labels=2, 
        ignore_mismatched_sizes=True
    )
    model = model.to(device)
    
    # 5. Setup Optimizer (Lower learning rate for fine-tuning)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    criterion = nn.CrossEntropyLoss()
    
    print("\n--- Starting Full Training ---")
    
    # 6. Train for 5 Epochs
    for epoch in range(5): 
        model.train()
        train_loss = 0.0
        
        # tqdm creates the beautiful progress bar!
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/5")
        
        for images, labels in progress_bar:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images).logits
            loss = criterion(outputs, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            # Update the progress bar text with the current loss
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        # Validation Step (runs silently after the bar finishes)
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images).logits
                preds = torch.argmax(outputs, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = (correct / total) * 100
        print(f"➜ End of Epoch {epoch+1} | Avg Train Loss: {train_loss/len(train_loader):.4f} | Val Accuracy: {val_acc:.2f}%\n")
            
    print("Training Complete! You have fine-tuned a Swin Transformer!")

# Run the training!
run_full_training()
