#!/usr/bin/env python3
"""iceye_pipeline.py ─ ICEYE-only rapid flood detection with validation

Usage:
    python iceye_pipeline.py \
        --iceye iceye/ICEYE_GRD_SLEDP_4076767_20240516T080038.tif \
        --ref reference/S1_20240507_20240512_WM_diff.tif \
        --out results_iceye

Steps:
1. Load ICEYE GRD data
2. Convert to γ° dB if needed
3. Apply water threshold (default: -10 dB)
4. Clean up mask (despeckle + hole fill)
5. Compare against NASA reference for validation
6. Generate metrics and visualizations

The reference data is NASA's official flood map for validation only.
It shows where flooding actually occurred, so we can measure how well
our ICEYE algorithm performed.
"""

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import rasterio as rio
from rasterio.warp import reproject, Resampling
from skimage.morphology import opening, remove_small_holes
from skimage.morphology import square
import matplotlib.pyplot as plt
from PIL import Image
from skimage.transform import rescale

DEFAULT_THRESHOLD = -10.0  # dB - typical water threshold

def parse_args():
    p = argparse.ArgumentParser(description="ICEYE-only flood detection with validation")
    p.add_argument("--iceye", required=True, help="ICEYE GRD GeoTIFF path")
    p.add_argument("--ref", required=True, help="Reference flood map (NASA validation data)")
    p.add_argument("--out", default="results_iceye", help="Output directory")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, 
                   help=f"Water threshold in dB (default: {DEFAULT_THRESHOLD})")
    p.add_argument("--percentile", type=float, help="Use percentile-based threshold instead")
    return p.parse_args()

def to_db(arr: np.ndarray) -> np.ndarray:
    """Convert linear power to dB if necessary."""
    arr = arr.astype("float32")
    
    # Check if data is already in dB (negative values, reasonable range)
    if arr.min() < 0 and arr.max() < 50:
        print(f"    Data appears to be in dB already (range: {arr.min():.2f} to {arr.max():.2f})")
        return arr
    
    # Check if data is linear power values
    if arr.max() > 1.0:
        print(f"    Converting from linear to dB (range: {arr.min():.2f} to {arr.max():.2f})")
        arr[arr <= 0] = np.nan
        return 10.0 * np.log10(arr)
    
    # Data appears normalized (0-1 range)
    if arr.max() <= 1.0 and arr.min() >= 0:
        print(f"    Data appears normalized (0-1). Range: {arr.min():.6f} to {arr.max():.6f}")
        unique_vals = len(np.unique(arr[~np.isnan(arr)]))
        if unique_vals > 1000:  # Lots of unique values, likely scaled
            print("    Rescaling normalized data and converting to dB...")
            arr_scaled = arr * 65535  # Assume 16-bit scaling
            arr_scaled[arr_scaled <= 0] = np.nan
            return 10.0 * np.log10(arr_scaled)
    
    return arr

def load_iceye(path: Path):
    """Load and process ICEYE data."""
    print(f"[1/6] Loading ICEYE: {path.name}")
    with rio.open(path) as src:
        data = src.read(1)
        profile = src.profile
        print(f"    Shape: {data.shape}")
        print(f"    Data type: {data.dtype}")
        print(f"    CRS: {src.crs}")
    
    data_db = to_db(data)
    print(f"    Final range: {np.nanmin(data_db):.2f} to {np.nanmax(data_db):.2f} dB")
    print(f"    Valid pixels: {np.sum(~np.isnan(data_db)):,} / {data_db.size:,}")
    
    return data_db, profile

def create_water_mask(data_db: np.ndarray, threshold: float, percentile: float = None):
    """Create binary water mask from ICEYE dB data."""
    print(f"[2/6] Creating water mask...")
    
    valid_data = ~np.isnan(data_db)
    
    if percentile is not None:
        threshold = np.percentile(data_db[valid_data], percentile)
        print(f"    Using {percentile}th percentile threshold: {threshold:.2f} dB")
    else:
        print(f"    Using fixed threshold: {threshold:.2f} dB")
    
    # Count pixels below threshold
    water_pixels = np.sum((data_db <= threshold) & valid_data)
    total_valid = np.sum(valid_data)
    water_percentage = (water_pixels / total_valid) * 100
    
    print(f"    Pixels below threshold: {water_pixels:,} ({water_percentage:.2f}%)")
    
    # Create initial mask
    mask = (data_db <= threshold) & valid_data
    
    print(f"    Water pixels before cleaning: {np.sum(mask):,}")
    
    # Clean up the mask
    mask = opening(mask, square(3))  # Remove noise
    mask = remove_small_holes(mask, area_threshold=4)  # Fill small holes
    
    print(f"    Water pixels after cleaning: {np.sum(mask):,}")
    
    return mask.astype("uint8"), threshold

def load_and_align_reference(ref_path: Path, target_profile):
    """Load reference data and align to ICEYE grid."""
    print(f"[3/6] Loading reference data: {ref_path.name}")
    
    with rio.open(ref_path) as src:
        print(f"    Reference shape: {src.shape}")
        print(f"    Reference CRS: {src.crs}")
        
        # Create empty array matching ICEYE dimensions
        ref_aligned = np.empty((target_profile["height"], target_profile["width"]), dtype="float32")
        
        try:
            # Reproject reference to match ICEYE
            reproject(
                src.read(1), ref_aligned,
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=target_profile["transform"], dst_crs=target_profile["crs"],
                resampling=Resampling.nearest
            )
            print("    Reference successfully reprojected to ICEYE grid")
        except Exception as e:
            print(f"    Reprojection failed: {e}")
            print("    Using simple resize fallback...")
            from skimage.transform import resize
            ref_data = src.read(1)
            ref_aligned = resize(ref_data, (target_profile["height"], target_profile["width"]), 
                               preserve_range=True, anti_aliasing=False).astype("float32")
    
    # Convert to binary flood mask (assuming reference values > 0 indicate flood)
    ref_binary = (ref_aligned > 0).astype("uint8")
    ref_flood_pixels = np.sum(ref_binary)
    ref_percentage = (ref_flood_pixels / ref_binary.size) * 100
    
    print(f"    Reference flood pixels: {ref_flood_pixels:,} ({ref_percentage:.2f}%)")
    
    return ref_binary

def compute_validation_metrics(prediction: np.ndarray, reference: np.ndarray):
    """Compute validation metrics against reference flood map."""
    print(f"[4/6] Computing validation metrics...")
    
    pred_bool = prediction.astype(bool)
    ref_bool = reference.astype(bool)
    
    # Calculate confusion matrix elements
    tp = np.logical_and(pred_bool, ref_bool).sum()    # True Positives
    fp = np.logical_and(pred_bool, ~ref_bool).sum()   # False Positives  
    fn = np.logical_and(~pred_bool, ref_bool).sum()   # False Negatives
    tn = np.logical_and(~pred_bool, ~ref_bool).sum()  # True Negatives
    
    # Calculate metrics
    eps = 1e-9  # Avoid division by zero
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + fp + fn + tn + eps)
    
    metrics = {
        "threshold_db": float(np.nan),  # Will be filled later
        "prediction_flood_pixels": int(np.sum(pred_bool)),
        "reference_flood_pixels": int(np.sum(ref_bool)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "iou": float(iou),
        "accuracy": float(accuracy)
    }
    
    print(f"    Precision: {precision:.3f} (of detected floods, how many are real)")
    print(f"    Recall: {recall:.3f} (of real floods, how many did we detect)")  
    print(f"    F1-Score: {f1:.3f} (balanced precision + recall)")
    print(f"    IoU: {iou:.3f} (intersection over union)")
    print(f"    Accuracy: {accuracy:.3f} (overall correctness)")
    
    return metrics

def save_results(mask: np.ndarray, profile, metrics: dict, threshold: float, outdir: Path):
    """Save flood mask and create visualizations."""
    print(f"[5/6] Saving results to {outdir}")
    outdir.mkdir(exist_ok=True, parents=True)
    
    # Update threshold in metrics
    metrics["threshold_db"] = float(threshold)
    
    # Save flood mask as GeoTIFF
    mask_path = outdir / "iceye_flood_mask.tif"
    prof = profile.copy()
    prof.update(dtype="uint8", count=1, compress="lzw")
    
    with rio.open(mask_path, "w", **prof) as dst:
        dst.write(mask, 1)
    print(f"    Saved flood mask: {mask_path}")
    
    # Save metrics
    metrics_path = outdir / "validation_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"    Saved metrics: {metrics_path}")
    
    # Create preview images (downsampled for viewing)
    create_preview_images(mask, metrics, threshold, outdir)

def create_preview_images(mask: np.ndarray, metrics: dict, threshold: float, outdir: Path):
    """Create downsampled preview images for visualization."""
    print(f"[6/6] Creating preview images...")
    
    # Downsample for visualization (1:100 scale)
    scale_factor = 0.01
    small_mask = rescale(mask, scale_factor, preserve_range=True, anti_aliasing=True)
    small_mask = (small_mask > 0.5).astype(np.uint8) * 255
    
    print(f"    Preview size: {small_mask.shape}")
    
    # Simple binary image
    image = Image.fromarray(small_mask, mode='L')
    preview_path = outdir / "flood_preview.png"
    image.save(preview_path)
    print(f"    Saved preview: {preview_path}")
    
    # Create detailed report
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Flood extent map
    ax1.imshow(small_mask, cmap='Blues', interpolation='nearest')
    ax1.set_title(f'ICEYE Flood Detection\nThreshold: {threshold:.1f} dB')
    ax1.axis('off')
    
    # 2. Performance metrics
    metric_names = ['Precision', 'Recall', 'F1-Score', 'IoU', 'Accuracy']
    metric_values = [metrics['precision'], metrics['recall'], metrics['f1_score'], 
                    metrics['iou'], metrics['accuracy']]
    colors = ['blue', 'green', 'orange', 'red', 'purple']
    
    bars = ax2.bar(metric_names, metric_values, color=colors, alpha=0.7)
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel('Score')
    ax2.set_title('Validation Metrics vs NASA Reference')
    ax2.grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, metric_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 3. Confusion matrix
    cm_data = [[metrics['true_negatives'], metrics['false_positives']],
               [metrics['false_negatives'], metrics['true_positives']]]
    im = ax3.imshow(cm_data, cmap='Blues', interpolation='nearest')
    ax3.set_title('Confusion Matrix')
    ax3.set_xlabel('Reference (NASA)')
    ax3.set_ylabel('Prediction (ICEYE)')
    ax3.set_xticks([0, 1])
    ax3.set_yticks([0, 1])
    ax3.set_xticklabels(['No Flood', 'Flood'])
    ax3.set_yticklabels(['No Flood', 'Flood'])
    
    # Add text annotations
    for i in range(2):
        for j in range(2):
            text = ax3.text(j, i, f'{cm_data[i][j]:,}', ha="center", va="center", 
                           color="white" if cm_data[i][j] > max(cm_data[0] + cm_data[1])/2 else "black")
    
    # 4. Summary statistics
    ax4.axis('off')
    summary_text = f"""
ICEYE Flood Detection Summary

Dataset: {metrics['prediction_flood_pixels']:,} flood pixels detected
Reference: {metrics['reference_flood_pixels']:,} actual flood pixels
Threshold: {threshold:.1f} dB

Key Results:
• Precision: {metrics['precision']:.1%} - Detection accuracy
• Recall: {metrics['recall']:.1%} - Coverage of actual floods  
• F1-Score: {metrics['f1_score']:.3f} - Balanced performance
• IoU: {metrics['iou']:.3f} - Spatial overlap

Interpretation:
{interpret_results(metrics)}
    """
    
    ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    report_path = outdir / "validation_report.png"
    plt.savefig(report_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved report: {report_path}")

def interpret_results(metrics: dict) -> str:
    """Provide interpretation of the validation results."""
    precision = metrics['precision']
    recall = metrics['recall']
    f1 = metrics['f1_score']
    
    if f1 > 0.8:
        return "Excellent performance!"
    elif f1 > 0.6:
        return "Good performance with room for improvement."
    elif precision > 0.8 and recall < 0.5:
        return "Conservative detection - high precision, low recall."
    elif recall > 0.8 and precision < 0.5:
        return "Aggressive detection - high recall, low precision."
    else:
        return "Performance needs improvement - consider adjusting threshold."

def main():
    args = parse_args()
    outdir = Path(args.out)
    
    # Load ICEYE data
    iceye_db, iceye_profile = load_iceye(Path(args.iceye))
    
    # Create water mask
    mask, threshold_used = create_water_mask(iceye_db, args.threshold, args.percentile)
    
    # Load and align reference
    reference = load_and_align_reference(Path(args.ref), iceye_profile)
    
    # Compute validation metrics
    metrics = compute_validation_metrics(mask, reference)
    
    # Save results and create visualizations
    save_results(mask, iceye_profile, metrics, threshold_used, outdir)
    
    print(f"\n✓ ICEYE flood detection complete!")
    print(f"  Results saved to: {outdir}")
    print(f"  F1-Score: {metrics['f1_score']:.3f}")
    print(f"  IoU: {metrics['iou']:.3f}")

if __name__ == "__main__":
    main()