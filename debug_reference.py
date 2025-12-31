#!/usr/bin/env python3
"""debug_reference.py - Check what values are actually in NASA reference"""

import numpy as np
import rasterio as rio

def debug_reference():
    ref_path = "reference/S1_20240507_20240512_WM_diff.tif"
    
    print("🔍 DEBUGGING NASA REFERENCE DATA")
    print("="*50)
    
    with rio.open(ref_path) as src:
        ref_data = src.read(1)
        
        print(f"Shape: {ref_data.shape}")
        print(f"Data type: {ref_data.dtype}")
        print(f"Min value: {ref_data.min()}")
        print(f"Max value: {ref_data.max()}")
        print(f"Mean: {ref_data.mean():.6f}")
        print(f"Unique values: {len(np.unique(ref_data))}")
        print()
        
        # Show value distribution
        unique_vals, counts = np.unique(ref_data, return_counts=True)
        print("VALUE DISTRIBUTION:")
        for val, count in zip(unique_vals[:10], counts[:10]):  # Show first 10
            percentage = (count / ref_data.size) * 100
            print(f"  Value {val}: {count:,} pixels ({percentage:.2f}%)")
        
        if len(unique_vals) > 10:
            print(f"  ... and {len(unique_vals) - 10} more unique values")
        
        print()
        
        # Test different interpretations
        print("FLOOD PIXEL COUNTS WITH DIFFERENT INTERPRETATIONS:")
        
        # Method 1: == 0
        flood_eq_0 = np.sum(ref_data == 0)
        print(f"  ref_data == 0: {flood_eq_0:,} pixels ({flood_eq_0/ref_data.size*100:.2f}%)")
        
        # Method 2: > 0
        flood_gt_0 = np.sum(ref_data > 0)
        print(f"  ref_data > 0: {flood_gt_0:,} pixels ({flood_gt_0/ref_data.size*100:.2f}%)")
        
        # Method 3: != 0
        flood_ne_0 = np.sum(ref_data != 0)
        print(f"  ref_data != 0: {flood_ne_0:,} pixels ({flood_ne_0/ref_data.size*100:.2f}%)")
        
        # Method 4: Check for NaN
        nan_count = np.sum(np.isnan(ref_data))
        print(f"  NaN values: {nan_count:,} pixels ({nan_count/ref_data.size*100:.2f}%)")
        
        # Method 5: Check specific values that might indicate flood
        if len(unique_vals) < 20:  # If not too many unique values
            print("\n  TESTING EACH UNIQUE VALUE AS FLOOD INDICATOR:")
            for val in unique_vals:
                count = np.sum(ref_data == val)
                pct = (count / ref_data.size) * 100
                if pct > 1 and pct < 90:  # Reasonable flood percentages
                    print(f"    Value {val} → {count:,} pixels ({pct:.1f}%) - POTENTIAL FLOOD")
        
        print("\n" + "="*50)
        print("RECOMMENDATION:")
        
        # Find the most reasonable interpretation
        reasonable_interpretations = []
        
        for method, count in [("== 0", flood_eq_0), ("> 0", flood_gt_0), ("!= 0", flood_ne_0)]:
            pct = (count / ref_data.size) * 100
            if 5 <= pct <= 50:  # Reasonable flood coverage
                reasonable_interpretations.append((method, count, pct))
        
        if reasonable_interpretations:
            best = max(reasonable_interpretations, key=lambda x: abs(x[2] - 20))  # Closest to 20%
            print(f"✅ Best interpretation: {best[0]}")
            print(f"   Flood coverage: {best[1]:,} pixels ({best[2]:.1f}%)")
        else:
            print("❌ No reasonable flood interpretation found!")
            print("   Check if reference data is corrupted or needs different processing")

if __name__ == "__main__":
    debug_reference()