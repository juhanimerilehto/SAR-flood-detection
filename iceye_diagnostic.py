#!/usr/bin/env python3
"""iceye_diagnostic.py - Deep dive into ICEYE data to understand calibration issues

This script will:
1. Examine raw ICEYE data values and metadata
2. Test different calibration approaches
3. Compare with expected SAR data characteristics
4. Suggest proper processing methods
"""

import numpy as np
import rasterio as rio
import matplotlib.pyplot as plt
from pathlib import Path
import json

def analyze_raw_data(file_path):
    """Analyze the raw ICEYE data without any processing."""
    print("="*60)
    print("RAW ICEYE DATA ANALYSIS")
    print("="*60)
    
    with rio.open(file_path) as src:
        # Read raw data
        raw_data = src.read(1)
        
        # Basic info
        print(f"File: {file_path}")
        print(f"Shape: {raw_data.shape}")
        print(f"Data type: {raw_data.dtype}")
        print(f"CRS: {src.crs}")
        print(f"Transform: {src.transform}")
        print()
        
        # Metadata inspection
        print("METADATA:")
        for key, value in src.tags().items():
            print(f"  {key}: {value}")
        print()
        
        # Statistical analysis
        print("RAW DATA STATISTICS:")
        print(f"  Min value: {raw_data.min()}")
        print(f"  Max value: {raw_data.max()}")
        print(f"  Mean: {raw_data.mean():.6f}")
        print(f"  Std: {raw_data.std():.6f}")
        print(f"  Unique values: {len(np.unique(raw_data))}")
        print()
        
        # Check for common SAR data patterns
        print("DATA PATTERN ANALYSIS:")
        
        # Check if data is integer-like
        is_integer_like = np.allclose(raw_data, raw_data.astype(int))
        print(f"  Integer-like values: {is_integer_like}")
        
        # Check for typical scaling patterns
        max_val = raw_data.max()
        if max_val <= 1.0:
            print("  ✓ Data appears normalized (0-1 range)")
        elif max_val <= 255:
            print("  ✓ Data might be 8-bit scaled (0-255)")
        elif max_val <= 65535:
            print("  ✓ Data might be 16-bit scaled (0-65535)")
        else:
            print(f"  ? Unusual max value: {max_val}")
        
        # Check for zero/no-data values
        zero_count = np.sum(raw_data == 0)
        zero_pct = (zero_count / raw_data.size) * 100
        print(f"  Zero values: {zero_count:,} ({zero_pct:.2f}%)")
        
        # Look for very small values that might indicate problems
        very_small = np.sum(raw_data < 0.001)
        small_pct = (very_small / raw_data.size) * 100
        print(f"  Very small values (<0.001): {very_small:,} ({small_pct:.2f}%)")
        
        return raw_data, src.tags()

def test_calibration_methods(raw_data):
    """Test different calibration approaches."""
    print("\n" + "="*60)
    print("CALIBRATION METHOD TESTING")
    print("="*60)
    
    methods = {}
    
    # Method 1: Assume linear power, convert to dB
    print("Method 1: Linear power → dB")
    try:
        linear_data = raw_data.copy().astype(np.float32)
        linear_data[linear_data <= 0] = np.nan
        db_method1 = 10 * np.log10(linear_data)
        methods['linear_to_db'] = db_method1
        print(f"  Result range: {np.nanmin(db_method1):.2f} to {np.nanmax(db_method1):.2f} dB")
        print(f"  Valid pixels: {np.sum(~np.isnan(db_method1)):,}")
    except Exception as e:
        print(f"  Failed: {e}")
    
    # Method 2: Assume it's already in dB but needs offset correction
    print("\nMethod 2: Already dB, apply offset")
    db_method2 = raw_data.astype(np.float32)
    methods['raw_as_db'] = db_method2
    print(f"  Result range: {db_method2.min():.2f} to {db_method2.max():.2f} dB")
    
    # Method 3: Assume normalized linear power, rescale then convert
    print("\nMethod 3: Normalized → rescale → dB")
    try:
        # Try different scaling factors
        for scale_factor in [255, 65535, 100000]:
            scaled = raw_data * scale_factor
            scaled[scaled <= 0] = np.nan
            db_scaled = 10 * np.log10(scaled)
            methods[f'scaled_{scale_factor}_to_db'] = db_scaled
            print(f"  Scale {scale_factor:,}: {np.nanmin(db_scaled):.2f} to {np.nanmax(db_scaled):.2f} dB")
    except Exception as e:
        print(f"  Failed: {e}")
    
    # Method 4: Digital Number to Sigma-0 (typical ICEYE conversion)
    print("\nMethod 4: Digital Number → Sigma-0 (typical ICEYE)")
    try:
        # Typical ICEYE formula: sigma0 = (DN^2) * scale_factor + offset
        # We'll try to reverse-engineer reasonable parameters
        dn_squared = raw_data ** 2
        # Try some typical scaling factors
        for scale in [1e-6, 1e-5, 1e-4, 1e-3]:
            sigma0_linear = dn_squared * scale
            sigma0_linear[sigma0_linear <= 0] = np.nan
            sigma0_db = 10 * np.log10(sigma0_linear)
            methods[f'dn_squared_scale_{scale}'] = sigma0_db
            print(f"  Scale {scale}: {np.nanmin(sigma0_db):.2f} to {np.nanmax(sigma0_db):.2f} dB")
    except Exception as e:
        print(f"  Failed: {e}")
    
    return methods

def evaluate_water_signatures(methods):
    """Evaluate which method produces realistic water signatures."""
    print("\n" + "="*60)
    print("WATER SIGNATURE EVALUATION")
    print("="*60)
    
    # Expected water dB ranges
    water_range_min = -30
    water_range_max = -10
    
    print(f"Looking for water signatures in range: {water_range_min} to {water_range_max} dB")
    print()
    
    scores = {}
    
    for method_name, data in methods.items():
        if data is None:
            continue
            
        # Count pixels in expected water range
        valid_data = ~np.isnan(data)
        water_pixels = np.sum((data >= water_range_min) & (data <= water_range_max) & valid_data)
        water_pct = (water_pixels / np.sum(valid_data)) * 100 if np.sum(valid_data) > 0 else 0
        
        # Check if minimum is reasonable for water
        min_val = np.nanmin(data)
        max_val = np.nanmax(data)
        
        # Score the method
        score = 0
        if min_val < water_range_max:  # Has some low values
            score += 1
        if water_pct > 0.1:  # Has some pixels in water range
            score += 1
        if water_pct < 50:  # Not too many (unrealistic for most scenes)
            score += 1
        if min_val < -10:  # Has very low values typical of water
            score += 2
            
        scores[method_name] = {
            'score': score,
            'water_pixels': water_pixels,
            'water_percentage': water_pct,
            'min_db': min_val,
            'max_db': max_val
        }
        
        print(f"{method_name}:")
        print(f"  Score: {score}/5")
        print(f"  Range: {min_val:.2f} to {max_val:.2f} dB")
        print(f"  Water-range pixels: {water_pixels:,} ({water_pct:.2f}%)")
        print()
    
    # Find best method
    best_method = max(scores.keys(), key=lambda x: scores[x]['score'])
    print(f"🏆 Best method: {best_method} (score: {scores[best_method]['score']}/5)")
    
    return scores, best_method

def create_visualization(raw_data, methods, best_method, output_dir):
    """Create diagnostic visualizations."""
    print("\n" + "="*60)
    print("CREATING DIAGNOSTIC VISUALIZATIONS")
    print("="*60)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Sample data for visualization (downsample large arrays)
    sample_size = 1000
    if raw_data.size > sample_size:
        # Take random sample
        flat_data = raw_data.flatten()
        sample_indices = np.random.choice(flat_data.size, sample_size, replace=False)
        sample_raw = flat_data[sample_indices]
    else:
        sample_raw = raw_data.flatten()
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('ICEYE Data Diagnostic Analysis', fontsize=16)
    
    # 1. Raw data histogram
    axes[0,0].hist(sample_raw, bins=50, alpha=0.7, edgecolor='black')
    axes[0,0].set_title('Raw Data Distribution')
    axes[0,0].set_xlabel('Raw Values')
    axes[0,0].set_ylabel('Frequency')
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. Best method histogram
    if best_method in methods:
        best_data = methods[best_method]
        if best_data is not None:
            # Sample the best method data too
            flat_best = best_data.flatten()
            valid_best = flat_best[~np.isnan(flat_best)]
            if len(valid_best) > sample_size:
                sample_best = np.random.choice(valid_best, sample_size, replace=False)
            else:
                sample_best = valid_best
                
            axes[0,1].hist(sample_best, bins=50, alpha=0.7, color='green', edgecolor='black')
            axes[0,1].set_title(f'Best Method: {best_method}')
            axes[0,1].set_xlabel('dB')
            axes[0,1].set_ylabel('Frequency')
            axes[0,1].grid(True, alpha=0.3)
            
            # Add water range indicator
            axes[0,1].axvspan(-30, -10, alpha=0.2, color='blue', label='Expected Water Range')
            axes[0,1].legend()
    
    # 3. Raw data image preview (downsampled)
    preview_scale = 0.01  # 1% of original size
    from skimage.transform import rescale
    raw_preview = rescale(raw_data, preview_scale, preserve_range=True, anti_aliasing=True)
    
    im1 = axes[0,2].imshow(raw_preview, cmap='gray', interpolation='nearest')
    axes[0,2].set_title('Raw Data Preview')
    axes[0,2].axis('off')
    plt.colorbar(im1, ax=axes[0,2], shrink=0.8)
    
    # 4. Best method image preview
    if best_method in methods and methods[best_method] is not None:
        best_preview = rescale(methods[best_method], preview_scale, preserve_range=True, anti_aliasing=True)
        im2 = axes[1,0].imshow(best_preview, cmap='gray', interpolation='nearest')
        axes[1,0].set_title(f'Best Method Preview\n{best_method}')
        axes[1,0].axis('off')
        plt.colorbar(im2, ax=axes[1,0], shrink=0.8)
    
    # 5. Method comparison
    method_names = list(methods.keys())[:6]  # Limit to 6 methods
    method_mins = [np.nanmin(methods[name]) if methods[name] is not None else 0 for name in method_names]
    method_maxs = [np.nanmax(methods[name]) if methods[name] is not None else 0 for name in method_names]
    
    x = np.arange(len(method_names))
    width = 0.35
    
    axes[1,1].bar(x - width/2, method_mins, width, label='Min dB', alpha=0.7)
    axes[1,1].bar(x + width/2, method_maxs, width, label='Max dB', alpha=0.7)
    axes[1,1].set_xlabel('Calibration Method')
    axes[1,1].set_ylabel('dB Value')
    axes[1,1].set_title('Method Comparison')
    axes[1,1].set_xticks(x)
    axes[1,1].set_xticklabels(method_names, rotation=45, ha='right')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    # Add water range reference lines
    axes[1,1].axhline(-30, color='blue', linestyle='--', alpha=0.5, label='Water Range')
    axes[1,1].axhline(-10, color='blue', linestyle='--', alpha=0.5)
    
    # 6. Summary text
    axes[1,2].axis('off')
    summary_text = f"""
DIAGNOSTIC SUMMARY

Raw Data:
• Range: {raw_data.min():.6f} to {raw_data.max():.6f}
• Shape: {raw_data.shape}
• Type: {raw_data.dtype}

Best Method: {best_method}
• Expected water range: -30 to -10 dB
• Actual range: {np.nanmin(methods[best_method]):.2f} to {np.nanmax(methods[best_method]):.2f} dB

Recommendations:
• Check ICEYE documentation for proper calibration
• Verify if data is gamma-0, sigma-0, or beta-0
• Consider requesting pre-calibrated data
    """
    
    axes[1,2].text(0.05, 0.95, summary_text, transform=axes[1,2].transAxes, 
                   fontsize=10, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    
    # Save the plot
    plot_path = output_dir / "iceye_diagnostic_report.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved diagnostic plot: {plot_path}")
    
    return plot_path

def main():
    # File path
    iceye_path = "iceye/ICEYE_GRD_SLEDP_4076767_20240516T080038.tif"
    output_dir = "diagnostic_results"
    
    if not Path(iceye_path).exists():
        print(f"Error: File not found: {iceye_path}")
        return
    
    print("🔍 ICEYE DATA DIAGNOSTIC TOOL")
    print("This tool will analyze your ICEYE data to understand calibration issues.\n")
    
    # Step 1: Analyze raw data
    raw_data, metadata = analyze_raw_data(iceye_path)
    
    # Step 2: Test different calibration methods
    methods = test_calibration_methods(raw_data)
    
    # Step 3: Evaluate water signatures
    scores, best_method = evaluate_water_signatures(methods)
    
    # Step 4: Create visualizations
    plot_path = create_visualization(raw_data, methods, best_method, output_dir)
    
    # Step 5: Save detailed results
    results = {
        'file_analyzed': str(iceye_path),
        'raw_data_stats': {
            'min': float(raw_data.min()),
            'max': float(raw_data.max()),
            'mean': float(raw_data.mean()),
            'std': float(raw_data.std()),
            'shape': raw_data.shape,
            'dtype': str(raw_data.dtype)
        },
        'metadata': metadata,
        'method_scores': scores,
        'best_method': best_method,
        'recommendations': [
            "Check ICEYE product documentation for proper calibration formula",
            "Verify the product type (GRD, SLC, etc.) and processing level",
            "Consider using ICEYE's official processing tools",
            "Request properly calibrated sigma-0 or gamma-0 products if possible"
        ]
    }
    
    results_path = Path(output_dir) / "diagnostic_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Diagnostic complete! Results saved to {output_dir}/")
    print(f"📊 View the diagnostic report: {plot_path}")
    print(f"📄 Detailed results: {results_path}")
    
    # Final recommendations
    print("\n" + "="*60)
    print("🎯 FINAL RECOMMENDATIONS")
    print("="*60)
    
    if best_method and best_method in scores:
        score = scores[best_method]['score']
        if score >= 4:
            print("✅ Found a promising calibration method!")
            print(f"   Try using the '{best_method}' approach for flood detection.")
        elif score >= 2:
            print("⚠️  Found a partial solution, but data may still need work.")
            print("   Consider getting properly calibrated ICEYE data.")
        else:
            print("❌ No good calibration method found.")
            print("   The ICEYE data may be incorrectly processed or corrupted.")
    
    print("\n🔗 Next steps:")
    print("1. Check the diagnostic report image")
    print("2. Consult ICEYE documentation for your specific product type")
    print("3. Consider requesting pre-calibrated radiometric products")
    print("4. If needed, contact ICEYE support for proper calibration guidance")

if __name__ == "__main__":
    main()