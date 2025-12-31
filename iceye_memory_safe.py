#!/usr/bin/env python3
"""iceye_memory_safe.py - Memory-efficient ICEYE flood detection

This version uses simple subsampling instead of rescale() to avoid memory issues.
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

def parse_args():
    p = argparse.ArgumentParser(description="Memory-safe ICEYE flood detection")
    p.add_argument("--iceye", required=True, help="ICEYE GRD GeoTIFF path")
    p.add_argument("--ref", required=True, help="Reference flood map")
    p.add_argument("--out", default="results_iceye_safe", help="Output directory")
    p.add_argument("--threshold", type=float, default=-15.0, help="Water threshold in dB")
    p.add_argument("--percentile", type=float, help="Use percentile-based threshold")
    return p.parse_args()

def correct_iceye_calibration(raw_data: np.ndarray) -> np.ndarray:
    """Apply correct linear-to-dB conversion."""
    print("    Applying correct linear-to-dB conversion...")
    
    linear_data = raw_data.astype(np.float32)
    linear_data[linear_data <= 0] = np.nan
    
    db_data = 10.0 * np.log10(linear_data)
    
    print(f"    Corrected range: {np.nanmin(db_data):.2f} to {np.nanmax(db_data):.2f} dB")
    
    # Count water-range pixels efficiently
    water_count = np.sum((db_data >= -30) & (db_data <= -10) & ~np.isnan(db_data))
    valid_count = np.sum(~np.isnan(db_data))
    water_pct = (water_count / valid_count) * 100 if valid_count > 0 else 0
    print(f"    Water-range pixels: {water_count:,} ({water_pct:.2f}%)")
    
    return db_data

def create_preview_fast(mask: np.ndarray, sample_rate: int = 100):
    """Create preview using FAST subsampling instead of rescale."""
    print(f"    Creating preview with 1:{sample_rate} subsampling...")
    
    # Simple subsampling - MUCH faster than rescale
    preview = mask[::sample_rate, ::sample_rate]
    preview_uint8 = (preview * 255).astype(np.uint8)
    
    print(f"    Preview size: {preview.shape} (from {mask.shape})")
    return preview_uint8

def load_iceye_corrected(path: Path):
    """Load ICEYE with correct calibration."""
    print(f"[1/5] Loading ICEYE: {path.name}")
    
    with rio.open(path) as src:
        raw_data = src.read(1)
        profile = src.profile
        print(f"    Shape: {raw_data.shape}")
        print(f"    Raw range: {raw_data.min():.6f} to {raw_data.max():.6f}")
    
    data_db = correct_iceye_calibration(raw_data)
    
    # Clear raw data from memory immediately
    del raw_data
    
    return data_db, profile

def create_water_mask(data_db: np.ndarray, threshold: float, percentile: float = None):
    """Create water mask."""
    print(f"[2/5] Creating water mask...")
    
    valid_data = ~np.isnan(data_db)
    
    if percentile is not None:
        threshold = np.percentile(data_db[valid_data], percentile)
        print(f"    Using {percentile}th percentile: {threshold:.2f} dB")
    else:
        print(f"    Using threshold: {threshold:.2f} dB")
    
    water_pixels = np.sum((data_db <= threshold) & valid_data)
    water_pct = (water_pixels / np.sum(valid_data)) * 100
    print(f"    Pixels below threshold: {water_pixels:,} ({water_pct:.2f}%)")
    
    mask = (data_db <= threshold) & valid_data
    
    # Clean mask
    mask = opening(mask, square(3))
    mask = remove_small_holes(mask, area_threshold=4)
    
    final_count = np.sum(mask)
    print(f"    Final flood pixels: {final_count:,}")
    
    return mask.astype("uint8"), threshold

def load_reference(ref_path: Path, target_profile):
    """Load reference data."""
    print(f"[3/5] Loading reference: {ref_path.name}")
    
    with rio.open(ref_path) as src:
        ref_aligned = np.empty((target_profile["height"], target_profile["width"]), dtype="float32")
        
        try:
            reproject(
                src.read(1), ref_aligned,
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=target_profile["transform"], dst_crs=target_profile["crs"],
                resampling=Resampling.nearest
            )
        except Exception:
            print("    Using resize fallback...")
            from skimage.transform import resize
            ref_data = src.read(1)
            ref_aligned = resize(ref_data, (target_profile["height"], target_profile["width"]), 
                               preserve_range=True, anti_aliasing=False).astype("float32")
    
    # Convert to binary flood mask - NASA uses specific values for flood
    # Value 2 seems to be the main flood class (3.08% coverage)
    ref_binary = (ref_aligned == 2).astype("uint8")
    ref_count = np.sum(ref_binary)
    ref_pct = (ref_count / ref_binary.size) * 100
    print(f"    Reference flood pixels: {ref_count:,} ({ref_pct:.2f}%)")
    
    return ref_binary

def compute_metrics(prediction: np.ndarray, reference: np.ndarray):
    """Compute validation metrics."""
    print(f"[4/5] Computing metrics...")
    
    pred_bool = prediction.astype(bool)
    ref_bool = reference.astype(bool)
    
    tp = int(np.logical_and(pred_bool, ref_bool).sum())
    fp = int(np.logical_and(pred_bool, ~ref_bool).sum())
    fn = int(np.logical_and(~pred_bool, ref_bool).sum())
    tn = int(np.logical_and(~pred_bool, ~ref_bool).sum())
    
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    iou = tp / (tp + fp + fn + 1e-9)
    
    metrics = {
        "threshold_db": 0.0,
        "prediction_flood_pixels": int(np.sum(pred_bool)),
        "reference_flood_pixels": int(np.sum(ref_bool)),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "iou": float(iou)
    }
    
    print(f"    F1: {f1:.3f}, IoU: {iou:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}")
    
    return metrics

def save_and_visualize(mask: np.ndarray, profile, metrics: dict, threshold: float, outdir: Path):
    """Save results with FAST visualization."""
    print(f"[5/5] Saving results to {outdir}")
    outdir.mkdir(exist_ok=True, parents=True)
    
    metrics["threshold_db"] = float(threshold)
    
    # Save mask
    mask_path = outdir / "flood_mask.tif"
    prof = profile.copy()
    prof.update(dtype="uint8", count=1, compress="lzw")
    
    with rio.open(mask_path, "w", **prof) as dst:
        dst.write(mask, 1)
    print(f"    Saved: {mask_path}")
    
    # Save metrics
    metrics_path = outdir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"    Saved: {metrics_path}")
    
    # FAST preview creation
    preview = create_preview_fast(mask, sample_rate=100)  # 40k -> 400 pixels
    
    # Save simple preview
    preview_path = outdir / "flood_preview.png"
    Image.fromarray(preview).save(preview_path)
    print(f"    Saved: {preview_path}")
    
    # Create summary plot (memory-safe)
    create_summary_plot(preview, metrics, threshold, outdir)

def create_summary_plot(preview: np.ndarray, metrics: dict, threshold: float, outdir: Path):
    """Create summary plot using small preview array."""
    print("    Creating summary plot...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('ICEYE Flood Detection - Memory Safe Results', fontsize=14)
    
    # 1. Flood map
    ax1.imshow(preview, cmap='Blues', interpolation='nearest')
    ax1.set_title(f'Flood Detection\nThreshold: {threshold:.1f} dB')
    ax1.axis('off')
    
    # 2. Metrics
    names = ['Precision', 'Recall', 'F1', 'IoU']
    values = [metrics['precision'], metrics['recall'], metrics['f1_score'], metrics['iou']]
    
    bars = ax2.bar(names, values, color=['blue', 'green', 'orange', 'red'], alpha=0.7)
    ax2.set_ylim(0, 1.1)
    ax2.set_title('Performance Metrics')
    ax2.grid(True, alpha=0.3)
    
    for bar, val in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', fontweight='bold')
    
    # 3. Stats text
    ax3.axis('off')
    stats_text = f"""
FLOOD DETECTION RESULTS

Calibration: ✅ CORRECTED (linear→dB)
Threshold: {threshold:.1f} dB

Detected: {metrics['prediction_flood_pixels']:,} pixels
Reference: {metrics['reference_flood_pixels']:,} pixels

Performance:
• F1-Score: {metrics['f1_score']:.3f}
• IoU: {metrics['iou']:.3f}  
• Precision: {metrics['precision']:.3f}
• Recall: {metrics['recall']:.3f}

Status: {"✅ EXCELLENT" if metrics['f1_score'] > 0.8 else "✅ GOOD" if metrics['f1_score'] > 0.6 else "⚠️ FAIR"}
    """
    
    ax3.text(0.1, 0.9, stats_text, transform=ax3.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # 4. Confusion matrix
    cm = [[metrics['true_negatives'], metrics['false_positives']],
          [metrics['false_negatives'], metrics['true_positives']]]
    
    im = ax4.imshow(cm, cmap='Blues')
    ax4.set_title('Confusion Matrix')
    ax4.set_xticks([0, 1])
    ax4.set_yticks([0, 1])
    ax4.set_xticklabels(['No Flood', 'Flood'])
    ax4.set_yticklabels(['No Flood', 'Flood'])
    
    for i in range(2):
        for j in range(2):
            ax4.text(j, i, f'{cm[i][j]:,}', ha="center", va="center",
                    color="white" if cm[i][j] > max(cm[0]+cm[1])/2 else "black")
    
    plt.tight_layout()
    
    plot_path = outdir / "summary_report.png"
    plt.savefig(plot_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {plot_path}")

def main():
    args = parse_args()
    outdir = Path(args.out)
    
    print("🛰️ MEMORY-SAFE ICEYE FLOOD DETECTION")
    print("Using fast subsampling instead of rescale\n")
    
    # Process data
    iceye_db, profile = load_iceye_corrected(Path(args.iceye))
    mask, threshold = create_water_mask(iceye_db, args.threshold, args.percentile)
    reference = load_reference(Path(args.ref), profile)
    metrics = compute_metrics(mask, reference)
    save_and_visualize(mask, profile, metrics, threshold, outdir)
    
    print(f"\n✅ Complete! Results in: {outdir}")
    print(f"📊 F1-Score: {metrics['f1_score']:.3f}")
    print(f"📊 IoU: {metrics['iou']:.3f}")

if __name__ == "__main__":
    main()