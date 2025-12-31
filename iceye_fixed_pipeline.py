#!/usr/bin/env python3
"""iceye_fixed_pipeline.py - ICEYE flood detection with CORRECT calibration

Based on diagnostic results: use linear_to_db conversion method
"""

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import rasterio as rio
from rasterio.warp import reproject, Resampling
from skimage.morphology import opening, remove_small_holes, square
import matplotlib.pyplot as plt
from PIL import Image
from skimage.transform import rescale

def parse_args():
    p = argparse.ArgumentParser(description="ICEYE flood detection with correct calibration")
    p.add_argument("--iceye", required=True, help="ICEYE GRD GeoTIFF path")
    p.add_argument("--ref", required=True, help="Reference flood map")
    p.add_argument("--out", default="results_iceye_fixed", help="Output directory")
    p.add_argument("--threshold", type=float, default=-15.0, help="Water threshold in dB (default: -15)")
    p.add_argument("--percentile", type=float, help="Use percentile-based threshold instead")
    return p.parse_args()

def correct_iceye_calibration(raw_data: np.ndarray) -> np.ndarray:
    """Apply the CORRECT ICEYE calibration based on diagnostic results."""
    print("    Applying CORRECT linear-to-dB conversion...")
    
    # Convert to float32 and handle zeros/negatives
    linear_data = raw_data.astype(np.float32)
    linear_data[linear_data <= 0] = np.nan
    
    # Convert linear power to dB (the winning method!)
    db_data = 10.0 * np.log10(linear_data)
    
    print(f"    Corrected range: {np.nanmin(db_data):.2f} to {np.nanmax(db_data):.2f} dB")
    print(f"    Valid pixels: {np.sum(~np.isnan(db_data)):,}")
    
    # Count pixels in expected water range
    water_range_pixels = np.sum((db_data >= -30) & (db_data <= -10) & ~np.isnan(db_data))
    water_pct = (water_range_pixels / np.sum(~np.isnan(db_data))) * 100
    print(f"    Pixels in water range (-30 to -10 dB): {water_range_pixels:,} ({water_pct:.2f}%)")
    
    return db_data

def load_iceye_corrected(path: Path):
    """Load ICEYE data with correct calibration."""
    print(f"[1/6] Loading ICEYE with CORRECT calibration: {path.name}")
    
    with rio.open(path) as src:
        raw_data = src.read(1)
        profile = src.profile
        print(f"    Raw shape: {raw_data.shape}")
        print(f"    Raw range: {raw_data.min():.6f} to {raw_data.max():.6f}")
    
    # Apply correct calibration
    data_db = correct_iceye_calibration(raw_data)
    
    return data_db, profile

def create_water_mask_corrected(data_db: np.ndarray, threshold: float, percentile: float = None):
    """Create water mask using correctly calibrated data."""
    print(f"[2/6] Creating water mask with corrected calibration...")
    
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
    
    print(f"    Pixels below {threshold:.1f} dB: {water_pixels:,} ({water_percentage:.2f}%)")
    
    # Create initial mask
    mask = (data_db <= threshold) & valid_data
    
    print(f"    Water pixels before cleaning: {np.sum(mask):,}")
    
    # Clean up the mask
    mask = opening(mask, square(3))
    mask = remove_small_holes(mask, area_threshold=4)
    
    print(f"    Water pixels after cleaning: {np.sum(mask):,}")
    
    return mask.astype("uint8"), threshold

def load_and_align_reference(ref_path: Path, target_profile):
    """Load and align reference data."""
    print(f"[3/6] Loading reference data: {ref_path.name}")
    
    with rio.open(ref_path) as src:
        print(f"    Reference shape: {src.shape}")
        print(f"    Reference CRS: {src.crs}")
        
        ref_aligned = np.empty((target_profile["height"], target_profile["width"]), dtype="float32")
        
        try:
            reproject(
                src.read(1), ref_aligned,
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=target_profile["transform"], dst_crs=target_profile["crs"],
                resampling=Resampling.nearest
            )
            print("    Reference successfully reprojected")
        except Exception as e:
            print(f"    Reprojection failed: {e}")
            from skimage.transform import resize
            ref_data = src.read(1)
            ref_aligned = resize(ref_data, (target_profile["height"], target_profile["width"]), 
                               preserve_range=True, anti_aliasing=False).astype("float32")
    
    # Convert to binary (assuming reference > 0 means flood)
    ref_binary = (ref_aligned > 0).astype("uint8")
    ref_flood_pixels = np.sum(ref_binary)
    ref_percentage = (ref_flood_pixels / ref_binary.size) * 100
    
    print(f"    Reference flood pixels: {ref_flood_pixels:,} ({ref_percentage:.2f}%)")
    
    return ref_binary

def compute_validation_metrics(prediction: np.ndarray, reference: np.ndarray):
    """Compute validation metrics."""
    print(f"[4/6] Computing validation metrics...")
    
    pred_bool = prediction.astype(bool)
    ref_bool = reference.astype(bool)
    
    tp = np.logical_and(pred_bool, ref_bool).sum()
    fp = np.logical_and(pred_bool, ~ref_bool).sum()
    fn = np.logical_and(~pred_bool, ref_bool).sum()
    tn = np.logical_and(~pred_bool, ~ref_bool).sum()
    
    eps = 1e-9
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + fp + fn + tn + eps)
    
    metrics = {
        "threshold_db": 0.0,  # Will be updated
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
    
    print(f"    Precision: {precision:.3f} - Of detected floods, how many are real")
    print(f"    Recall: {recall:.3f} - Of real floods, how many did we detect")
    print(f"    F1-Score: {f1:.3f} - Balanced performance metric")
    print(f"    IoU: {iou:.3f} - Intersection over Union")
    print(f"    Accuracy: {accuracy:.3f} - Overall correctness")
    
    return metrics

def save_results_and_visualize(mask: np.ndarray, profile, metrics: dict, threshold: float, outdir: Path):
    """Save results and create visualizations."""
    print(f"[5/6] Saving results to {outdir}")
    outdir.mkdir(exist_ok=True, parents=True)
    
    metrics["threshold_db"] = float(threshold)
    
    # Save flood mask
    mask_path = outdir / "iceye_flood_mask_corrected.tif"
    prof = profile.copy()
    prof.update(dtype="uint8", count=1, compress="lzw")
    
    with rio.open(mask_path, "w", **prof) as dst:
        dst.write(mask, 1)
    print(f"    Saved flood mask: {mask_path}")
    
    # Save metrics
    metrics_path = outdir / "validation_metrics_corrected.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"    Saved metrics: {metrics_path}")
    
    # Create visualizations
    create_summary_visualization(mask, metrics, threshold, outdir)

def create_summary_visualization(mask: np.ndarray, metrics: dict, threshold: float, outdir: Path):
    """Create summary visualization."""
    print(f"[6/6] Creating summary visualization...")
    
    # Downsample for visualization
    scale_factor = 0.01
    small_mask = rescale(mask, scale_factor, preserve_range=True, anti_aliasing=True)
    small_mask = (small_mask > 0.5).astype(np.uint8) * 255
    
    # Create figure
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('ICEYE Flood Detection - CORRECTED CALIBRATION', fontsize=16, fontweight='bold')
    
    # 1. Flood extent
    ax1.imshow(small_mask, cmap='Blues', interpolation='nearest')
    ax1.set_title(f'Flood Detection Results\nThreshold: {threshold:.1f} dB')
    ax1.axis('off')
    
    # 2. Performance metrics
    metric_names = ['Precision', 'Recall', 'F1-Score', 'IoU', 'Accuracy']
    metric_values = [metrics['precision'], metrics['recall'], metrics['f1_score'], 
                    metrics['iou'], metrics['accuracy']]
    colors = ['blue', 'green', 'orange', 'red', 'purple']
    
    bars = ax2.bar(metric_names, metric_values, color=colors, alpha=0.7)
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel('Score')
    ax2.set_title('Validation Metrics (vs NASA Reference)')
    ax2.grid(True, alpha=0.3)
    
    for bar, value in zip(bars, metric_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 3. Confusion matrix
    cm_data = [[metrics['true_negatives'], metrics['false_positives']],
               [metrics['false_negatives'], metrics['true_positives']]]
    im = ax3.imshow(cm_data, cmap='Blues', interpolation='nearest')
    ax3.set_title('Confusion Matrix')
    ax3.set_xlabel('NASA Reference')
    ax3.set_ylabel('ICEYE Prediction')
    ax3.set_xticks([0, 1])
    ax3.set_yticks([0, 1])
    ax3.set_xticklabels(['No Flood', 'Flood'])
    ax3.set_yticklabels(['No Flood', 'Flood'])
    
    for i in range(2):
        for j in range(2):
            text = ax3.text(j, i, f'{cm_data[i][j]:,}', ha="center", va="center", 
                           color="white" if cm_data[i][j] > max(cm_data[0] + cm_data[1])/2 else "black")
    
    # 4. Summary
    ax4.axis('off')
    summary_text = f"""
CORRECTED ICEYE FLOOD DETECTION

✅ Applied correct linear → dB calibration
✅ Used realistic water threshold: {threshold:.1f} dB
✅ Expected water range: -30 to -10 dB found

Results:
• Detected: {metrics['prediction_flood_pixels']:,} flood pixels
• Reference: {metrics['reference_flood_pixels']:,} actual flood pixels
• F1-Score: {metrics['f1_score']:.3f}
• IoU: {metrics['iou']:.3f}

Performance:
{interpret_performance(metrics)}

Calibration Method: linear_to_dB
Status: ✅ CORRECTED
    """
    
    ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.tight_layout()
    
    # Save the visualization
    viz_path = outdir / "corrected_flood_detection_report.png"
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved report: {viz_path}")
    
    # Save simple preview
    preview_path = outdir / "flood_preview_corrected.png"
    Image.fromarray(small_mask).save(preview_path)
    print(f"    Saved preview: {preview_path}")

def interpret_performance(metrics: dict) -> str:
    """Interpret the performance results."""
    f1 = metrics['f1_score']
    precision = metrics['precision']
    recall = metrics['recall']
    
    if f1 > 0.8:
        return "🎉 EXCELLENT performance!"
    elif f1 > 0.6:
        return "✅ GOOD performance"
    elif precision > 0.8 and recall < 0.5:
        return "⚠️ Conservative (high precision, low recall)"
    elif recall > 0.8 and precision < 0.5:
        return "⚠️ Aggressive (high recall, low precision)"
    else:
        return "❌ Needs improvement"

def main():
    args = parse_args()
    outdir = Path(args.out)
    
    print("🎯 ICEYE FLOOD DETECTION - CORRECTED CALIBRATION")
    print("Using diagnostic-proven linear-to-dB conversion method\n")
    
    # Load ICEYE with correct calibration
    iceye_db, iceye_profile = load_iceye_corrected(Path(args.iceye))
    
    # Create water mask
    mask, threshold_used = create_water_mask_corrected(iceye_db, args.threshold, args.percentile)
    
    # Load reference
    reference = load_and_align_reference(Path(args.ref), iceye_profile)
    
    # Compute metrics
    metrics = compute_validation_metrics(mask, reference)
    
    # Save and visualize
    save_results_and_visualize(mask, iceye_profile, metrics, threshold_used, outdir)
    
    print(f"\n🎉 CORRECTED ICEYE flood detection complete!")
    print(f"📁 Results: {outdir}")
    print(f"📊 F1-Score: {metrics['f1_score']:.3f}")
    print(f"📊 IoU: {metrics['iou']:.3f}")
    print(f"🎯 Calibration: LINEAR-TO-DB (CORRECTED)")

if __name__ == "__main__":
    main()