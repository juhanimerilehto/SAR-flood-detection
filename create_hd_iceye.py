#!/usr/bin/env python3
"""create_hd_iceye.py - Create one high-definition viewable ICEYE image"""

import numpy as np
import rasterio as rio
from PIL import Image

def create_hd_iceye():
    """Create a single HD image of ICEYE data."""
    iceye_path = "iceye/ICEYE_GRD_SLEDP_4076767_20240516T080038.tif"
    
    print("🛰️ Creating HD ICEYE image...")
    
    with rio.open(iceye_path) as src:
        print(f"Loading {src.width} x {src.height} pixels...")
        
        # Read full data
        raw_data = src.read(1)
        
        # Convert to dB
        linear_data = raw_data.astype(np.float32)
        linear_data[linear_data <= 0] = np.nan
        db_data = 10.0 * np.log10(linear_data)
        
        # High-quality downsampling: 40k -> 2k pixels (1:20 scale)
        # This gives you 2000x2000 HD image
        scale = 20
        hd_image = db_data[::scale, ::scale]
        
        print(f"HD image size: {hd_image.shape}")
        
        # Convert to viewable format with good contrast
        # Use 2nd and 98th percentiles to handle outliers
        p2, p98 = np.nanpercentile(hd_image, [2, 98])
        
        # Scale to 0-1 range
        hd_scaled = np.clip((hd_image - p2) / (p98 - p2), 0, 1)
        
        # Convert to 8-bit
        hd_uint8 = (hd_scaled * 255).astype(np.uint8)
        
        # Handle NaN values (make them black)
        hd_uint8[np.isnan(hd_image)] = 0
        
        # Save as high-quality PNG
        output_path = "iceye_hd.png"
        Image.fromarray(hd_uint8, mode='L').save(output_path, optimize=True)
        
        print(f"✅ HD image saved: {output_path}")
        print(f"   Size: {hd_image.shape[0]} x {hd_image.shape[1]} pixels")
        print(f"   Scale: 1:{scale} (each pixel = {scale * 1.25:.1f}m)")

if __name__ == "__main__":
    create_hd_iceye()