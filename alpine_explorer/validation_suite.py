"""
Alpine Explorer — Model Validation Suite
========================================
This suite helps you compute the true empirical accuracy of your model.

Step 1: Extract random patches from your satellite data
    python validation_suite.py --mode extract --num-patches 100

Step 2: Manually label the patches
    Open the 'validation_dataset/unlabeled' folder.
    Move the images into the corresponding class folders (snow_ice, forest, etc.)

Step 3: Evaluate model accuracy
    python validation_suite.py --mode evaluate
"""

import os
import random
import argparse
import numpy as np
import rasterio
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from config import TERRAIN_CLASSES, NUM_CLASSES
from core.terrain_classifier import TerrainClassifier
from core.pipeline_logger import PipelineLogger


def is_snow_pixel(bands, cloud_mask=None, g_nir_margin=0.03, bright_thresh=0.55):
    """
    Returns boolean mask = True for snow (excluding cloud_mask).
    bands: dict with keys 'R', 'G', 'B', 'NIR', optional 'RE' (float32 reflectance in [0,1])
    """
    g = bands['G']
    nir = bands['NIR']
    mean_brightness = (bands['R'] + bands['G'] + bands['B'] + bands['NIR']) / 4.0

    snow_mask = (mean_brightness > bright_thresh) & ((g - nir) > g_nir_margin)

    if 'RE' in bands:
        re = bands['RE']
        snow_mask &= ((g - nir) > g_nir_margin) | ((re - nir) > 0.02)

    if cloud_mask is not None:
        snow_mask &= ~cloud_mask.astype(bool)

    return snow_mask


def extract_patches(satellite_dir="satellite_data", out_dir="validation_dataset", num_patches=100):
    """Extracts random 224x224 patches from available TIF files."""
    os.makedirs(out_dir, exist_ok=True)
    unlabeled_dir = os.path.join(out_dir, "unlabeled")
    os.makedirs(unlabeled_dir, exist_ok=True)
    
    # Create class folders for the user to move images into
    for cls in TERRAIN_CLASSES:
        os.makedirs(os.path.join(out_dir, cls), exist_ok=True)

    # Find all TIFs
    tifs = []
    for root, _, files in os.walk(satellite_dir):
        for f in files:
            if f.endswith('.tif') and not f.endswith('_dem.tif') and not f.endswith('_udm2.tif'):
                tifs.append(os.path.join(root, f))
    if not tifs:
        print(f"❌ No .tif files found in {satellite_dir}.")
        return

    print(f"🌍 Found {len(tifs)} TIF files. Extracting {num_patches} random patches...")

    extracted = 0
    attempts = 0
    
    while extracted < num_patches and attempts < num_patches * 10:
        attempts += 1
        filepath = random.choice(tifs)
        tif_file = os.path.basename(filepath)
        
        try:
            with rasterio.open(filepath) as src:
                width = src.width
                height = src.height
                
                # Ensure image is large enough
                if width <= 224 or height <= 224:
                    continue
                
                # Pick a random 224x224 window
                x = random.randint(0, width - 224)
                y = random.randint(0, height - 224)
                
                window = rasterio.windows.Window(x, y, 224, 224)
                
                # Read RGB (bands 1, 2, 3)
                r = src.read(1, window=window)
                g = src.read(2, window=window)
                b = src.read(3, window=window)
                
                img_array = np.dstack((r, g, b))
                
                # Normalize and drop completely black/empty patches
                if img_array.max() == 0:
                    continue
                    
                if img_array.max() > 255:
                    img_array = np.clip(img_array, 0, 10000)
                    img_array = (img_array / 10000.0 * 255).astype(np.uint8)
                else:
                    img_array = img_array.astype(np.uint8)
                
                img = Image.fromarray(img_array, mode='RGB')
                
                # Save as PNG
                filename = f"patch_{tif_file.replace('.tif', '')}_{x}_{y}.png"
                img.save(os.path.join(unlabeled_dir, filename))
                extracted += 1
                
                if extracted % 10 == 0:
                    print(f"  → Extracted {extracted}/{num_patches} patches...")
                    
        except Exception as e:
            continue

    print(f"\n✅ Done! Extracted {extracted} patches to '{unlabeled_dir}'.")
    print("👉 Next Step: Open that folder and move the images into the correct class folders!")


def evaluate_model(val_dir="validation_dataset"):
    """Runs the model on manually labeled patches and computes accuracy."""
    print("🚀 Initializing Swin-T Model...")
    logger = PipelineLogger()
    classifier = TerrainClassifier(logger)
    
    if classifier.model is None:
        print("❌ Model failed to load.")
        return

    y_true = []
    y_pred = []
    
    print("\n🔍 Evaluating labeled patches...")
    
    # Iterate through class folders
    for true_cls in TERRAIN_CLASSES:
        cls_dir = os.path.join(val_dir, true_cls)
        if not os.path.isdir(cls_dir):
            continue
            
        images = [f for f in os.listdir(cls_dir) if f.endswith(('.png', '.jpg'))]
        for img_name in images:
            img_path = os.path.join(cls_dir, img_name)
            try:
                img = Image.open(img_path).convert('RGB')
                
                # We do not have NDSI or elevation context for a raw patch PNG,
                # so we pass dummy values to test the core vision backbone.
                probs = classifier.classify(img, city_name="Unknown", month=6)
                pred_cls = max(probs, key=probs.get)
                
                y_true.append(true_cls)
                y_pred.append(pred_cls)
                
            except Exception as e:
                print(f"  ⚠️ Error processing {img_name}: {e}")

    if not y_true:
        print("❌ No labeled images found! Please move the extracted patches into the class folders.")
        return

    print(f"\n✅ Evaluated {len(y_true)} images.")
    
    # ── Compute Metrics ──
    print(f"\n{'='*50}")
    print("  MODEL ACCURACY REPORT")
    print(f"{'='*50}")
    
    # Calculate overall accuracy
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(y_true)
    print(f"\nOverall Accuracy: {accuracy*100:.1f}%\n")
    
    # Print Classification Report
    labels = [c for c in TERRAIN_CLASSES if c in y_true or c in y_pred]
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))
    
    # Generate Confusion Matrix Heatmap
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title('Swin-T Confusion Matrix')
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    
    cm_path = "confusion_matrix.png"
    plt.savefig(cm_path)
    print(f"📊 Confusion matrix saved to: {cm_path}")


def main():
    parser = argparse.ArgumentParser(description="Model Validation Suite")
    parser.add_argument('--mode', choices=['extract', 'evaluate'], required=True,
                        help="Choose 'extract' to get random patches, or 'evaluate' to test accuracy.")
    parser.add_argument('--num-patches', type=int, default=100,
                        help="Number of patches to extract (default: 100).")
    
    args = parser.parse_args()
    
    if args.mode == 'extract':
        extract_patches(num_patches=args.num_patches)
    elif args.mode == 'evaluate':
        evaluate_model()


if __name__ == "__main__":
    main()
