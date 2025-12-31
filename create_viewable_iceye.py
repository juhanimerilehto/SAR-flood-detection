#!/usr/bin/env python3
"""create_viewable_iceye.py - Create multiple scales of ICEYE images for viewing

This script creates viewable versions of the massive ICEYE file at different scales
so you can understand what you're looking at geographically.
"""

import numpy as np
import rasterio as rio
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path

def correct_iceye_calibration(raw_data: np.ndarray) -> np.ndarray:
    """Apply correct linear-to-dB conversion."""
    linear_data = raw_data.astype(np.float32)
    linear_data[linear_data <= 0] = np.nan
    db_data = 10.0 * np.log10(linear_data)
    return db_data

def create_iceye_previews():
    """Create multiple preview scales of ICEYE data."""
    iceye_path = "iceye/ICEYE_GRD_SLEDP_4076767_20240516T080038.tif"
    output_dir = Path("iceye_previews")
    output_dir.mkdir(exist_ok=True)
    
    print("🛰️ CREATING VIEWABLE ICEYE IMAGES")
    print("="*50)
    
    with rio.open(iceye_path) as src:
        print(f"Original ICEYE: {src.width} x {src.height} pixels")
        print(f"File size: ~{(src.width * src.height * 4) / (1024**3):.1f} GB")
        print(f"Geographic bounds: {src.bounds}")
        print(f"CRS: {src.crs}")
        
        # Read full data (this will take a moment)
        print("\n[1/6] Loading full ICEYE data...")
        raw_data = src.read(1)
        
        print("[2/6] Converting to dB...")
        db_data = correct_iceye_calibration(raw_data)
        print(f"    dB range: {np.nanmin(db_data):.2f} to {np.nanmax(db_data):.2f}")
        
        # Clear raw data to save memory
        del raw_data
        
        # Create different scales for viewing
        scales = [
            (100, "high_detail"),      # 40k → 400 pixels (1:100)
            (200, "medium_detail"),    # 40k → 200 pixels (1:200) 
            (400, "overview"),         # 40k → 100 pixels (1:400)
            (800, "wide_view")         # 40k → 50 pixels (1:800)
        ]
        
        for scale_factor, name in scales:
            print(f"[3/6] Creating {name} (1:{scale_factor} scale)...")
            
            # Simple subsampling for speed
            preview = db_data[::scale_factor, ::scale_factor]
            print(f"    Size: {preview.shape}")
            
            # Convert to viewable format (0-255)
            # Use percentile scaling to handle outliers
            p2, p98 = np.nanpercentile(preview, [2, 98])
            preview_scaled = np.clip((preview - p2) / (p98 - p2), 0, 1)
            preview_uint8 = (preview_scaled * 255).astype(np.uint8)
            
            # Handle NaN values (make them black)
            preview_uint8[np.isnan(preview)] = 0
            
            # Save as PNG
            image_path = output_dir / f"iceye_{name}.png"
            Image.fromarray(preview_uint8, mode='L').save(image_path)
            print(f"    Saved: {image_path}")
            
            # Create flood detection overlay at this scale
            create_flood_overlay(preview, name, output_dir)
    
    # Create a combined view
    print("[4/6] Creating combined overview...")
    create_combined_overview(output_dir)
    
    # Create geographic context
    print("[5/6] Creating geographic context...")
    create_geographic_context(output_dir)
    
    print("[6/6] Creating analysis summary...")
    create_analysis_summary(db_data, output_dir)
    
    print(f"\n✅ All previews created in: {output_dir}")
    print("📁 Files created:")
    for file in output_dir.glob("*.png"):
        print(f"   📄 {file.name}")

def create_flood_overlay(db_data: np.ndarray, scale_name: str, output_dir: Path):
    """Create flood detection overlay at this scale."""
    
    # Apply flood thresholds
    thresholds = [-43, -40, -35]  # Conservative to aggressive
    colors = ['blue', 'cyan', 'red']
    
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f'ICEYE Flood Detection - {scale_name.replace("_", " ").title()}', fontsize=14)
    
    # Original SAR image
    axes[0].imshow(db_data, cmap='gray', vmin=np.nanpercentile(db_data, 2), 
                   vmax=np.nanpercentile(db_data, 98))
    axes[0].set_title('SAR Image (dB)')
    axes[0].axis('off')
    
    # Flood detection at different thresholds
    for i, (threshold, color) in enumerate(zip(thresholds, colors)):
        flood_mask = db_data <= threshold
        flood_mask = flood_mask & ~np.isnan(db_data)
        
        flood_pct = np.sum(flood_mask) / (~np.isnan(db_data)).sum() * 100
        
        # Create RGB overlay
        overlay = np.zeros((*db_data.shape, 3), dtype=np.uint8)
        sar_gray = ((db_data - np.nanmin(db_data)) / (np.nanmax(db_data) - np.nanmin(db_data)) * 255).astype(np.uint8)
        sar_gray[np.isnan(db_data)] = 0
        
        # SAR as grayscale background
        overlay[:,:,0] = sar_gray
        overlay[:,:,1] = sar_gray  
        overlay[:,:,2] = sar_gray
        
        # Flood areas in color
        if color == 'blue':
            overlay[flood_mask, 2] = 255  # Blue channel
        elif color == 'cyan':
            overlay[flood_mask, 1] = 255  # Green channel
            overlay[flood_mask, 2] = 255  # Blue channel
        elif color == 'red':
            overlay[flood_mask, 0] = 255  # Red channel
        
        axes[i+1].imshow(overlay)
        axes[i+1].set_title(f'Threshold: {threshold} dB\n({flood_pct:.1f}% flood)')
        axes[i+1].axis('off')
    
    plt.tight_layout()
    overlay_path = output_dir / f"flood_analysis_{scale_name}.png"
    plt.savefig(overlay_path, dpi=150, bbox_inches='tight')
    plt.close()

def create_combined_overview(output_dir: Path):
    """Create a combined overview showing all scales."""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    fig.suptitle('ICEYE Data - Multiple Scales Overview', fontsize=16)
    
    scales = ["high_detail", "medium_detail", "overview", "wide_view"]
    titles = ["High Detail (1:100)", "Medium Detail (1:200)", "Overview (1:400)", "Wide View (1:800)"]
    
    for i, (scale, title) in enumerate(zip(scales, titles)):
        row, col = i // 2, i % 2
        
        image_path = output_dir / f"iceye_{scale}.png"
        if image_path.exists():
            img = Image.open(image_path)
            axes[row, col].imshow(img, cmap='gray')
            axes[row, col].set_title(title)
            axes[row, col].axis('off')
        else:
            axes[row, col].text(0.5, 0.5, f'Image not found:\n{scale}', 
                               ha='center', va='center', transform=axes[row, col].transAxes)
            axes[row, col].set_title(title)
    
    plt.tight_layout()
    combined_path = output_dir / "iceye_combined_overview.png"
    plt.savefig(combined_path, dpi=150, bbox_inches='tight')
    plt.close()

def create_geographic_context(output_dir: Path):
    """Create geographic context information."""
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # Text-based geographic information
    context_text = """
ICEYE GEOGRAPHIC CONTEXT

📍 Location: Houston, Texas Area
🗓️ Date: May 16, 2024 08:00 UTC
🛰️ Satellite: ICEYE-X38

Coordinates:
• Center: 29.76°N, 95.37°W  
• Coverage: ~5km x 5km area
• Resolution: 1.25m x 1.25m pixels

What you should see:
🏙️ Urban areas: Bright (high dB values)
🌊 Water bodies: Dark (low dB values)  
🌳 Vegetation: Medium gray
🛣️ Roads/Infrastructure: Linear bright features

Flood Event Context:
🌪️ May 16, 2024: Houston Derecho
💨 Winds up to 100 mph
🌊 Significant flooding reported
⚡ Widespread power outages

Expected in SAR Image:
• Gulf Coast/Houston Ship Channel (south/east)
• Buffalo Bayou system
• Urban development patterns
• Flood-affected areas as very dark regions
    """
    
    ax.text(0.05, 0.95, context_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.set_title('Geographic Context: ICEYE Houston Data', fontsize=14, fontweight='bold')
    
    context_path = output_dir / "geographic_context.png"
    plt.savefig(context_path, dpi=150, bbox_inches='tight')
    plt.close()

def create_analysis_summary(db_data: np.ndarray, output_dir: Path):
    """Create data analysis summary."""
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('ICEYE Data Analysis Summary', fontsize=16)
    
    # 1. Data histogram
    valid_data = db_data[~np.isnan(db_data)].flatten()
    sample_data = np.random.choice(valid_data, min(100000, len(valid_data)), replace=False)
    
    ax1.hist(sample_data, bins=50, alpha=0.7, edgecolor='black')
    ax1.set_xlabel('dB Value')
    ax1.set_ylabel('Frequency')
    ax1.set_title('SAR Backscatter Distribution')
    ax1.grid(True, alpha=0.3)
    
    # Add water threshold indicators
    for threshold, color in [(-43, 'blue'), (-40, 'cyan'), (-35, 'red')]:
        ax1.axvline(threshold, color=color, linestyle='--', alpha=0.7, 
                   label=f'{threshold} dB threshold')
    ax1.legend()
    
    # 2. Flood coverage by threshold
    thresholds = np.arange(-50, -30, 1)
    flood_percentages = []
    
    for threshold in thresholds:
        flood_mask = db_data <= threshold
        flood_pct = np.sum(flood_mask & ~np.isnan(db_data)) / np.sum(~np.isnan(db_data)) * 100
        flood_percentages.append(flood_pct)
    
    ax2.plot(thresholds, flood_percentages, 'b-', linewidth=2)
    ax2.set_xlabel('Threshold (dB)')
    ax2.set_ylabel('Flood Coverage (%)')
    ax2.set_title('Flood Detection Sensitivity')
    ax2.grid(True, alpha=0.3)
    
    # Highlight our chosen threshold
    ax2.axvline(-43, color='red', linestyle='--', alpha=0.7, label='Chosen: -43 dB')
    ax2.legend()
    
    # 3. Statistics table
    ax3.axis('off')
    stats_text = f"""
DATA STATISTICS

Shape: {db_data.shape[0]:,} x {db_data.shape[1]:,} pixels
Total pixels: {db_data.size:,}
Valid pixels: {np.sum(~np.isnan(db_data)):,}

dB Value Range:
• Minimum: {np.nanmin(db_data):.2f} dB
• Maximum: {np.nanmax(db_data):.2f} dB  
• Mean: {np.nanmean(db_data):.2f} dB
• Std Dev: {np.nanstd(db_data):.2f} dB

Percentiles:
• 1st: {np.nanpercentile(db_data, 1):.2f} dB
• 5th: {np.nanpercentile(db_data, 5):.2f} dB
• 10th: {np.nanpercentile(db_data, 10):.2f} dB
• 90th: {np.nanpercentile(db_data, 90):.2f} dB
• 95th: {np.nanpercentile(db_data, 95):.2f} dB
• 99th: {np.nanpercentile(db_data, 99):.2f} dB

Flood Detection @ -43 dB:
• Pixels: {np.sum(db_data <= -43):,}
• Coverage: {np.sum(db_data <= -43) / np.sum(~np.isnan(db_data)) * 100:.3f}%
    """
    
    ax3.text(0.05, 0.95, stats_text, transform=ax3.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    # 4. Quick preview image
    preview = db_data[::400, ::400]  # Very coarse for overview
    im = ax4.imshow(preview, cmap='gray', interpolation='nearest')
    ax4.set_title('Quick Overview (1:400 scale)')
    ax4.axis('off')
    plt.colorbar(im, ax=ax4, shrink=0.8, label='dB')
    
    plt.tight_layout()
    summary_path = output_dir / "analysis_summary.png"
    plt.savefig(summary_path, dpi=150, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    create_iceye_previews()