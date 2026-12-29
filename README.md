# Finnish Flood Observatory

Compare three aligned radar scenes, swipe between the first two, toggle change layers and export real georeferenced masks. The reference is reserved for scoring.

[Start with the current release](STUDIO.md#first-run-from-github) · [Validation](STUDIO.md#evidence-and-limits) · [Plan](PLAN.md)

![Preview](docs/preview.png)

---

## Historical documentation

The material below describes the original project. Use [the current guide](STUDIO.md) for the local edition.

# Rapid Flood Map

> **Author:** [@juhanimerilehto](https://github.com/juhanimerilehto)
> **Status:** Work in Progress (WIP)

A rapid flood detection and mapping system that processes Synthetic Aperture Radar (SAR) satellite imagery to detect flood-affected areas in near-real-time.

## Overview

This project provides automated flood detection and mapping using SAR data from ICEYE and Sentinel-1 satellites, with validation against NASA reference flood maps. It's designed for disaster response, flood monitoring, and environmental assessment applications.

## Technologies Used

### Core Programming Language
- **Python 3.11** - Primary development language

### Geospatial Processing Stack
- **GDAL** (>= 3.7) - Geospatial data abstraction library for comprehensive format support
- **Rasterio** (>= 1.3) - Python library for reading and writing GeoTIFF satellite imagery
- **GeoPandas** - Vector geospatial data processing
- **Shapely** - Geometric operations and spatial analysis
- **PyProj** - Coordinate transformation and CRS (Coordinate Reference System) handling

### Image Processing & Analysis
- **NumPy** - Numerical array operations and data manipulation
- **Scikit-image** - Image processing algorithms and morphological operations
- **Pillow (PIL)** - Image file manipulation and export

### Data Acquisition
- **Sentinel-Sat** (>= 1.0) - Download Sentinel-1 data from Copernicus Data Space Ecosystem (CDSE)
- **Requests** - HTTP client for CDSE API authentication and product downloads
- **Boto3** (optional) - AWS S3 data access

### Visualization & Utilities
- **Matplotlib** - Data visualization and validation report generation
- **tqdm** - Progress bar visualization for long-running operations

## Project Structure

```
satellite/
├── Core Pipeline Scripts
│   ├── satellite.py                    # Main entry point script
│   ├── run_pipeline.py                 # End-to-end ICEYE + Sentinel-1 pipeline
│   ├── iceye_pipeline.py               # ICEYE-only rapid flood detection
│   ├── iceye_fixed_pipeline.py         # Fixed/corrected ICEYE pipeline
│   └── iceye_memory_safe.py            # Memory-efficient ICEYE processing
│
├── Data Processing & Diagnostics
│   ├── iceye_diagnostic.py             # Deep analysis of ICEYE data calibration
│   ├── debug_reference.py              # Reference data validation
│   ├── create_preview.py               # Generate preview images
│   ├── create_viewable_iceye.py        # Multi-scale ICEYE visualization
│   ├── create_hd_iceye.py              # HD image generation
│   └── download_s1_cdse.py             # Sentinel-1 download from CDSE API
│
├── Data Directories
│   ├── S1_raw/                         # Sentinel-1 GRD raw data
│   ├── iceye/                          # ICEYE GRD metadata (XML)
│   ├── reference/                      # NASA reference flood maps
│   ├── results*/                       # Output directories with results
│   └── iceye_previews/                 # Generated preview images
│
└── Configuration
    └── environment.yml                 # Conda environment specification
```

## Key Features

- **Multi-sensor Fusion**: Combines ICEYE and Sentinel-1 SAR data for comprehensive flood detection
- **Automatic Threshold Adaptation**: Adjusts detection thresholds when standard values don't capture water
- **Memory-Safe Processing**: Handles massive imagery (40,000 x 40,000 pixels) efficiently
- **Validation Metrics**: Computes Precision, Recall, F1-Score, IoU, and Accuracy against reference data
- **Morphological Cleaning**: Applies despeckle and hole-filling operations for cleaner flood masks
- **Coordinate System Handling**: Robust reprojection with fallback methods for missing CRS metadata

## Data Flow

1. **Input Sources**:
   - ICEYE SAR GRD (Ground Range Detected) data at 1m resolution
   - Sentinel-1 VV/VH polarization data from CDSE API
   - NASA reference flood maps for validation

2. **Processing Pipeline**:
   - Convert SAR data from linear to decibels (dB)
   - Apply water detection thresholds (-13 dB ICEYE, -17 dB Sentinel-1)
   - Morphological cleaning (opening, hole-filling)
   - Reproject to common coordinate systems
   - Compute validation metrics

3. **Output Products**:
   - GeoTIFF flood detection masks (georeferenced)
   - JSON metrics files (validation statistics)
   - PNG preview visualizations
   - Matplotlib validation reports

## Data Formats

- **Input**: GeoTIFF (satellite imagery with spatial metadata)
- **Output**: GeoTIFF (flood masks), JSON (metrics), PNG (visualizations)
- **Coordinate Systems**: UTM, WGS84 compatible
- **Metadata**: Rasterio profiles, CRS transformations

## Installation

Create the conda environment using the provided configuration:

```bash
conda env create -f environment.yml
conda activate rapid-flood-map
```

## Dependencies Summary

```yaml
Core Dependencies:
  - gdal >= 3.7              # Geospatial raster handling
  - rasterio >= 1.3          # High-level raster interface
  - numpy                    # Numerical computations
  - scikit-image             # Image processing algorithms
  - matplotlib               # Visualization framework
  - geopandas                # Vector geospatial operations
  - shapely                  # Geometric operations
  - pyproj                   # Coordinate transformations
  - tqdm                     # Progress bars

Optional Dependencies:
  - sentinelsat >= 1.0       # Sentinel data downloading
  - boto3                    # AWS data access
  - requests                 # HTTP client for CDSE API
```

## Use Cases

- Disaster response and emergency management
- Real-time flood monitoring and assessment
- Environmental impact analysis
- Satellite imagery validation and calibration studies
- Geospatial data processing research
