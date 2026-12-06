import os
import json
import random
import numpy as np
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix

CLASS_NAMES = ['forest', 'snow_ice', 'water', 'urban', 'barren', 'cloud']

def iou_per_class(y_true, y_pred, n_classes):
    """Compute Intersection over Union (IoU) per class."""
    ious = []
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    for cls in range(n_classes):
        tp = np.logical_and(y_true_arr == cls, y_pred_arr == cls).sum()
        fp = np.logical_and(y_true_arr != cls, y_pred_arr == cls).sum()
        fn = np.logical_and(y_true_arr == cls, y_pred_arr != cls).sum()
        denom = tp + fp + fn
        ious.append((float(tp) / float(denom)) if denom > 0 else np.nan)
    return ious

def evaluate(y_true_flat, y_pred_flat, class_names=CLASS_NAMES, outpath='outputs/evaluation_report.json'):
    """Compute accuracy metrics, Cohen's kappa, per-class IoU, and confusion matrix."""
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    
    # Filter labels to only include present classes
    present_labels = sorted(list(set(y_true_flat).union(set(y_pred_flat))))
    present_names = [class_names[i] if i < len(class_names) else f"class_{i}" for i in present_labels]

    report = classification_report(y_true_flat, y_pred_flat, labels=present_labels, target_names=present_names, output_dict=True, zero_division=0)
    kappa = float(cohen_kappa_score(y_true_flat, y_pred_flat))
    cm = confusion_matrix(y_true_flat, y_pred_flat, labels=present_labels).tolist()
    ious = iou_per_class(y_true_flat, y_pred_flat, n_classes=len(class_names))

    per_class_res = {}
    for i, name in enumerate(class_names):
        if name in report:
            per_class_res[name] = report[name]
        else:
            per_class_res[name] = {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0}

    results = {
        'overall_accuracy': float(report.get('accuracy', 0.0)),
        'macro_f1': float(report.get('macro avg', {}).get('f1-score', 0.0)),
        'cohens_kappa': kappa,
        'per_class': per_class_res,
        'confusion_matrix': cm,
        'iou_per_class': dict(zip(class_names, [float('nan') if np.isnan(x) else float(x) for x in ious]))
    }

    with open(outpath, 'w') as f:
        json.dump(results, f, indent=2)

    return results

def spatial_split(tile_list, test_ratio=0.25, seed=42):
    """Split tile list into training and testing spatial subsets."""
    random.seed(seed)
    tiles = list(tile_list)
    random.shuffle(tiles)
    n_test = max(1, int(len(tiles) * test_ratio)) if tiles else 0
    return tiles[n_test:], tiles[:n_test]
