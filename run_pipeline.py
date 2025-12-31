#!/usr/bin/env python3
"""run_pipeline.py ─ End‑to‑end ICEYE + Sentinel‑1 rapid flood‑map generator
Usage (all defaults for Houston sample):
    python run_pipeline.py \
        --iceye iceye/ICEYE_Houston_GRD.tif \
        --s1    S1_raw/measurement_only/s1a-iw-grd-vv-20240516T000548.tif \
        --ref   reference/S1_20240507_20240512_WM_diff.tif \
        --out   results
Steps implemented:
1. Load ICEYE GRD and Sentinel‑1 GRD (VV).
2. Convert to γ° dB if values look linear.
3. Re‑project Sentinel‑1 onto the ICEYE 1 m grid.
4. Threshold (ICEYE ≤ –13 dB OR S1 ≤ –17 dB) → binary flood mask.
5. Despeckle (3×3 opening) + hole‑fill (<4 px).
6. Save mask GeoTIFF, compute IoU/F1/Precision/Recall vs. reference.
7. Write metrics.json and pretty‑print to console.
Requires: rasterio, numpy, scikit‑image, tqdm
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import rasterio as rio
from rasterio.warp import reproject, Resampling
from rasterio.crs import CRS
from skimage.morphology import opening, square, remove_small_holes

ICEYE_DFLT_THR = -13  # dB
S1_DFLT_THR    = -17  # dB

def parse_args():
    p = argparse.ArgumentParser(description="ICEYE+S1 rapid flood map generator")
    p.add_argument("--iceye", required=True, help="ICEYE GRD GeoTIFF path")
    p.add_argument("--s1",    required=True, help="Sentinel‑1 VV GeoTIFF path")
    p.add_argument("--ref",   required=True, help="Reference flood raster (aligned or any CRS)")
    p.add_argument("--out",   default="results", help="Output directory")
    p.add_argument("--thr-iceye", type=float, default=ICEYE_DFLT_THR)
    p.add_argument("--thr-s1",    type=float, default=S1_DFLT_THR)
    return p.parse_args()

def to_db(arr: np.ndarray) -> np.ndarray:
    """Convert linear power to dB if necessary (heuristic)."""
    arr = arr.astype("float32")
    
    # Check if data is already in dB (negative values, reasonable range)
    if arr.min() < 0 and arr.max() < 50:
        print(f"    Data appears to be in dB already (range: {arr.min():.2f} to {arr.max():.2f})")
        return arr
    
    # Check if data is linear power values
    if arr.max() > 1.0:  # likely linear values
        print(f"    Converting from linear to dB (range: {arr.min():.2f} to {arr.max():.2f})")
        arr[arr <= 0] = np.nan
        return 10.0 * np.log10(arr)
    
    # Data might be normalized (0-1 range) - this is problematic
    if arr.max() <= 1.0 and arr.min() >= 0:
        print(f"    Warning: Data appears normalized (0-1). Range: {arr.min():.6f} to {arr.max():.6f}")
        if np.all(arr == arr.flat[0]):  # All values are the same
            print("    ERROR: All values are identical! This suggests a data loading problem.")
            return arr
        # Try to detect if it's actually scaled linear data
        unique_vals = len(np.unique(arr[~np.isnan(arr)]))
        if unique_vals > 1000:  # Lots of unique values, might be scaled
            print("    Attempting to rescale and convert to dB...")
            # Assume it's scaled to 0-1 range, rescale to reasonable linear range
            arr_scaled = arr * 65535  # Assume 16-bit scaling
            arr_scaled[arr_scaled <= 0] = np.nan
            return 10.0 * np.log10(arr_scaled)
    
    return arr

def load_iceye(path: Path):
    with rio.open(path) as src:
        data = src.read(1)
        profile = src.profile
    return to_db(data), profile

def load_and_align_s1(path: Path, iceye_profile):
    with rio.open(path) as src:
        print(f"    S1 file info: {src.width}x{src.height}, {src.dtypes[0]}")
        s1 = src.read(1)
        
        print(f"    S1 raw range: {s1.min():.6f} to {s1.max():.6f}")
        print(f"    S1 raw unique values: {len(np.unique(s1))}")
        
        s1 = to_db(s1)
        print(f"    S1 after dB conversion: {np.nanmin(s1):.2f} to {np.nanmax(s1):.2f} dB")
        
        # Handle missing CRS - assume WGS84 UTM for Sentinel-1 data
        src_crs = src.crs
        if src_crs is None:
            print("    Warning: Sentinel-1 file missing CRS, assuming WGS84 UTM Zone 15N (Houston area)")
            src_crs = CRS.from_epsg(32615)  # UTM Zone 15N for Houston
        
        print(f"    S1 CRS: {src_crs}")
        print(f"    ICEYE CRS: {iceye_profile['crs']}")
        
        dst = np.empty((iceye_profile["height"], iceye_profile["width"]), dtype="float32")
        dst.fill(np.nan)  # Initialize with NaN
        
        try:
            reproject(s1, dst,
                      src_transform=src.transform, src_crs=src_crs,
                      dst_transform=iceye_profile["transform"], dst_crs=iceye_profile["crs"],
                      resampling=Resampling.bilinear)
            
            print(f"    S1 after reprojection: {np.nanmin(dst):.2f} to {np.nanmax(dst):.2f} dB")
            print(f"    S1 reprojection valid pixels: {np.sum(~np.isnan(dst))}")
            
            # Check if reprojection failed (all NaN or all zeros)
            if np.all(np.isnan(dst)) or (np.nanmax(dst) == np.nanmin(dst)):
                print("    Reprojection resulted in empty/flat data, trying fallback...")
                raise Exception("Reprojection failed - no valid data")
                
        except Exception as e:
            print(f"    Reprojection failed: {e}")
            print("    Attempting fallback: simple resize...")
            
            # Fallback: simple resize if CRS transformation fails
            from skimage.transform import resize
            target_shape = (iceye_profile["height"], iceye_profile["width"])
            dst = resize(s1, target_shape, preserve_range=True, anti_aliasing=True).astype("float32")
            print(f"    S1 after resize fallback: {np.nanmin(dst):.2f} to {np.nanmax(dst):.2f} dB")
            
    return dst

def water_mask(iceye_db, s1_db, thr_iceye, thr_s1):
    # Handle NaN values
    iceye_valid = ~np.isnan(iceye_db)
    s1_valid = ~np.isnan(s1_db)
    
    print(f"    ICEYE valid pixels: {np.sum(iceye_valid)} / {iceye_valid.size}")
    print(f"    S1 valid pixels: {np.sum(s1_valid)} / {s1_valid.size}")
    
    # Check if thresholds make sense for the data
    iceye_below_thr = np.sum((iceye_db <= thr_iceye) & iceye_valid)
    s1_below_thr = np.sum((s1_db <= thr_s1) & s1_valid)
    
    print(f"    ICEYE pixels below {thr_iceye} dB: {iceye_below_thr}")
    print(f"    S1 pixels below {thr_s1} dB: {s1_below_thr}")
    
    # If no pixels meet the threshold, adjust thresholds automatically
    if iceye_below_thr == 0 and s1_below_thr == 0:
        print("    No pixels meet current thresholds. Adjusting...")
        
        # Use percentile-based thresholds
        if np.sum(iceye_valid) > 0:
            iceye_thr_auto = np.percentile(iceye_db[iceye_valid], 10)  # Bottom 10%
            print(f"    Auto ICEYE threshold (10th percentile): {iceye_thr_auto:.2f} dB")
        else:
            iceye_thr_auto = thr_iceye
            
        if np.sum(s1_valid) > 0:
            s1_thr_auto = np.percentile(s1_db[s1_valid], 10)  # Bottom 10%
            print(f"    Auto S1 threshold (10th percentile): {s1_thr_auto:.2f} dB")
        else:
            s1_thr_auto = thr_s1
        
        # Use auto thresholds
        iceye_water = (iceye_db <= iceye_thr_auto) & iceye_valid
        s1_water = (s1_db <= s1_thr_auto) & s1_valid
    else:
        # Use original thresholds
        iceye_water = (iceye_db <= thr_iceye) & iceye_valid
        s1_water = (s1_db <= thr_s1) & s1_valid
    
    # Combine masks (OR operation)
    mask = iceye_water | s1_water
    
    print(f"    Water pixels before cleaning: {np.sum(mask)}")
    
    # Clean up the mask - handle the deprecation warning
    try:
        from skimage.morphology import rectangle
        mask = opening(mask, rectangle(3, 3))
    except ImportError:
        try:
            from skimage.morphology import footprint_rectangle
            mask = opening(mask, footprint_rectangle((3, 3)))
        except (ImportError, TypeError):
            # Fallback for older scikit-image versions
            mask = opening(mask, square(3))
    
    mask = remove_small_holes(mask, area_threshold=4)
    
    print(f"    Water pixels after cleaning: {np.sum(mask)}")
    
    return mask.astype("uint8")

def compute_metrics(pred: np.ndarray, ref_path: Path, profile):
    with rio.open(ref_path) as src:
        print(f"    Reference CRS: {src.crs}")
        print(f"    Reference shape: {src.shape}")
        
        ref = np.empty_like(pred, dtype="float32")
        
        try:
            reproject(src.read(1), ref,
                      src_transform=src.transform, src_crs=src.crs,
                      dst_transform=profile["transform"], dst_crs=profile["crs"],
                      resampling=Resampling.nearest)
        except Exception as e:
            print(f"    Reference reprojection failed: {e}")
            print("    Using simple resize for reference...")
            from skimage.transform import resize
            ref_data = src.read(1)
            ref = resize(ref_data, pred.shape, preserve_range=True, anti_aliasing=False).astype("float32")
        
        # Convert reference to binary (assuming values > 0 indicate flood)
        reference = ref > 0
    
    pred_bool = pred.astype(bool)
    
    # Calculate metrics
    tp = np.logical_and(pred_bool, reference).sum()
    fp = np.logical_and(pred_bool, ~reference).sum()
    fn = np.logical_and(~pred_bool, reference).sum()
    tn = np.logical_and(~pred_bool, ~reference).sum()
    
    # Add small epsilon to avoid division by zero
    eps = 1e-9
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    
    print(f"    True Positives: {tp}")
    print(f"    False Positives: {fp}")
    print(f"    False Negatives: {fn}")
    print(f"    True Negatives: {tn}")
    
    return {
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)
    }

def main():
    args = parse_args()
    outdir = Path(args.out)
    outdir.mkdir(exist_ok=True, parents=True)
    
    print("[1/5] Loading ICEYE …")
    iceye_db, iceye_profile = load_iceye(Path(args.iceye))
    print(f"    ICEYE shape: {iceye_db.shape}")
    print(f"    ICEYE range: {np.nanmin(iceye_db):.2f} to {np.nanmax(iceye_db):.2f} dB")
    
    print("[2/5] Loading & aligning Sentinel‑1 …")
    s1_db = load_and_align_s1(Path(args.s1), iceye_profile)
    print(f"    S1 shape after alignment: {s1_db.shape}")
    print(f"    S1 range: {np.nanmin(s1_db):.2f} to {np.nanmax(s1_db):.2f} dB")
    
    print("[3/5] Thresholding & cleaning …")
    print(f"    ICEYE threshold: {args.thr_iceye} dB")
    print(f"    S1 threshold: {args.thr_s1} dB")
    
    mask = water_mask(iceye_db, s1_db, args.thr_iceye, args.thr_s1)
    
    flood_pixels = np.sum(mask > 0)
    total_pixels = mask.size
    flood_percentage = (flood_pixels / total_pixels) * 100
    print(f"    Detected flood pixels: {flood_pixels} ({flood_percentage:.2f}%)")
    
    # Save the mask
    mask_path = outdir / "water_mask.tif"
    prof = iceye_profile.copy()
    prof.update(dtype="uint8", count=1, compress="lzw")
    
    with rio.open(mask_path, "w", **prof) as dst:
        dst.write(mask, 1)
    print(f"    Saved {mask_path}")
    
    print("[4/5] Computing metrics …")
    metrics = compute_metrics(mask, Path(args.ref), iceye_profile)
    print("    IoU = {iou:.3f}, F1 = {f1:.3f}, Precision = {precision:.3f}, Recall = {recall:.3f}".format(**metrics))
    
    # Save metrics
    metrics_path = outdir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"    Metrics written to {metrics_path}")
    
    print("[✓] Pipeline complete.")

if __name__ == "__main__":
    main()