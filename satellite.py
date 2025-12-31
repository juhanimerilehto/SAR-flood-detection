#!/usr/bin/env python3
"""download_s1_cdse.py ─ Fetch a Sentinel‑1 GRD scene using CDSE APIs

Example (Houston ICEYE sample, 16 May 2024):
    python download_s1_cdse.py \
        --bbox "-95.4684 29.0778 -94.3087 29.9790" \
        --start 2024-05-15 --end 2024-05-17 \
        --out S1_raw

The script:
1. Queries the Copernicus Data Space Ecosystem OData API for the FIRST
   Sentinel‑1 GRD Dual‑Pol (VV+VH) product intersecting the bbox
   within the date window.
2. Downloads the SAFE via CDSE download API (requires free registration).
3. Optionally extracts only the measurement GeoTIFFs (VV/VH) if
   --extract-measurement is passed, saving ~60 % disk space.

Dependencies: requests, tqdm (for progress)
Note: Requires free CDSE account - register at https://dataspace.copernicus.eu/
"""
import argparse
import os
import shutil
import zipfile
from pathlib import Path
from datetime import datetime
import requests
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser(description="Download Sentinel‑1 GRD scene from CDSE")
    p.add_argument("--bbox", required=True, metavar="minLon minLat maxLon maxLat",
                   help="Bounding box in WGS84 degrees (4 space‑separated floats)")
    p.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    p.add_argument("--end",   required=True, help="End   date YYYY-MM-DD")
    p.add_argument("--out",   default="S1_raw", help="Output directory")
    p.add_argument("--extract-measurement", action="store_true",
                   help="Extract only VV/VH measurement GeoTIFFs from SAFE")
    p.add_argument("--username", help="CDSE username (or set CDSE_USERNAME env var)")
    p.add_argument("--password", help="CDSE password (or set CDSE_PASSWORD env var)")
    return p.parse_args()


def get_access_token(username: str, password: str) -> str:
    """Get access token from CDSE using username/password"""
    data = {
        "client_id": "cdse-public",
        "username": username,
        "password": password,
        "grant_type": "password",
    }
    
    print("[+] Getting access token...")
    try:
        response = requests.post(
            "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token",
            data=data,
        )
        response.raise_for_status()
        token_data = response.json()
        access_token = token_data["access_token"]
        expires_in = token_data.get("expires_in", "unknown")
        print(f"    Token obtained (expires in {expires_in} seconds)")
        return access_token
    except Exception as e:
        print(f"    Failed to get access token: {e}")
        if hasattr(e, 'response') and e.response:
            print(f"    Response: {e.response.text}")
        raise Exception(f"Failed to get access token: {e}")


def to_polygon_wkt(bbox_str: str) -> str:
    """Convert bbox string to WKT polygon format"""
    parts = list(map(float, bbox_str.split()))
    if len(parts) != 4:
        raise ValueError("--bbox must have exactly 4 floats")
    minlon, minlat, maxlon, maxlat = parts
    
    # Create WKT polygon
    wkt = f"POLYGON(({minlon} {maxlat},{minlon} {minlat},{maxlon} {minlat},{maxlon} {maxlat},{minlon} {maxlat}))"
    return wkt


def search_products(bbox_wkt: str, start_date: str, end_date: str) -> dict:
    """Search for Sentinel-1 products using CDSE OData API"""
    
    # Format dates for OData API
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").strftime("%Y-%m-%dT00:00:00.000Z")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").strftime("%Y-%m-%dT23:59:59.999Z")
    
    # Build OData filter query with correct syntax
    filter_query = (
        f"Collection/Name eq 'SENTINEL-1' and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;{bbox_wkt}') and "
        f"ContentDate/Start ge {start_dt} and "
        f"ContentDate/Start le {end_dt}"
    )
    
    url = f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products?$filter={filter_query}&$top=50&$orderby=ContentDate/Start asc"
    
    print(f"[+] Querying CDSE catalogue...")
    print(f"    Date range: {start_date} to {end_date}")
    print(f"    Bbox: {bbox_wkt}")
    
    response = requests.get(url)
    
    if response.status_code != 200:
        print(f"Query URL: {url}")
        print(f"Response: {response.text}")
        response.raise_for_status()
    
    data = response.json()
    
    print(f"[+] Found {len(data.get('value', []))} Sentinel-1 products")
    
    if not data.get('value'):
        print("[!] No Sentinel-1 products found. Let's try a broader search...")
        
        # Try expanding the date range by ±5 days
        from datetime import timedelta
        start_expanded = (datetime.strptime(start_date, "%Y-%m-%d") - timedelta(days=5)).strftime("%Y-%m-%dT00:00:00.000Z")
        end_expanded = (datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=5)).strftime("%Y-%m-%dT23:59:59.999Z")
        
        filter_query_expanded = (
            f"Collection/Name eq 'SENTINEL-1' and "
            f"OData.CSC.Intersects(area=geography'SRID=4326;{bbox_wkt}') and "
            f"ContentDate/Start ge {start_expanded} and "
            f"ContentDate/Start le {end_expanded}"
        )
        
        url_expanded = f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products?$filter={filter_query_expanded}&$top=10"
        
        print(f"[+] Trying expanded date range: {start_expanded[:10]} to {end_expanded[:10]}")
        response_expanded = requests.get(url_expanded)
        
        if response_expanded.status_code == 200:
            data_expanded = response_expanded.json()
            if data_expanded.get('value'):
                print(f"[+] Found {len(data_expanded['value'])} products in expanded range:")
                for i, product in enumerate(data_expanded['value'][:5]):
                    print(f"  {i+1}. {product.get('Name', 'Unknown')} - {product.get('ContentDate', {}).get('Start', 'Unknown date')}")
        
        raise SystemExit("No products found in given window/bbox. Try expanding your date range or bbox.")
    
    # Show all found products
    print("[+] Available Sentinel-1 products:")
    for i, product in enumerate(data['value'][:10]):
        print(f"  {i+1}. {product.get('Name', 'Unknown')} - {product.get('ContentDate', {}).get('Start', 'Unknown date')}")
    
    # Filter for GRD products with VV VH polarization
    grd_products = []
    for product in data['value']:
        name = product.get('Name', '')
        # Check if it's a GRD product and has dual polarization
        if 'GRD' in name and ('DV' in name or 'DH' in name):  # DV = Dual VV+VH, DH = Dual HH+HV
            grd_products.append(product)
    
    if not grd_products:
        print("\n[!] No GRD dual-pol products found. Showing all available products:")
        for product in data['value']:
            print(f"  - {product.get('Name', 'Unknown')}")
        raise SystemExit("No suitable GRD products found.")
    
    print(f"\n[+] Found {len(grd_products)} GRD dual-pol products")
    selected = grd_products[0]
    print(f"[+] Selected: {selected.get('Name', 'Unknown')}")
    
    return selected


def download_product(product: dict, token: str, output_dir: Path) -> Path:
    """Download product using CDSE download API"""
    product_id = product['Id']
    product_name = product['Name']
    
    print(f"[+] Selected {product_name}")
    print(f"    Size: {product.get('ContentLength', 'Unknown')} bytes")
    print(f"    Date: {product['ContentDate']['Start']}")
    
    # Download URL - note the different base URL for downloads
    download_url = f"https://download.dataspace.copernicus.eu/odata/v1/Products({product_id})/$value"
    
    headers = {"Authorization": f"Bearer {token}"}
    
    print(f"[+] Downloading... (~1 GB) this may take a few minutes")
    print(f"    URL: {download_url}")
    
    try:
        response = requests.get(download_url, headers=headers, stream=True, allow_redirects=False)
        
        # Handle redirects manually to preserve auth headers
        redirect_count = 0
        while response.status_code in (301, 302, 303, 307, 308) and redirect_count < 10:
            redirect_count += 1
            new_url = response.headers.get('Location')
            if not new_url:
                break
            print(f"    Following redirect {redirect_count}: {new_url}")
            response = requests.get(new_url, headers=headers, stream=True, allow_redirects=False)
        
        if response.status_code == 401:
            print("    Authentication failed. Checking token...")
            # Try to refresh token
            raise Exception("Authentication failed - token may have expired")
        
        response.raise_for_status()
        
    except Exception as e:
        print(f"    Download failed: {e}")
        print("    Trying alternative download method...")
        
        # Try without redirect handling first
        response = requests.get(download_url, headers=headers, stream=True)
        response.raise_for_status()
    
    # Save file
    zip_path = output_dir / f"{product_name}.zip"
    total_size = int(response.headers.get('content-length', 0))
    
    with open(zip_path, 'wb') as f:
        if total_size > 0:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading") as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        else:
            # Fallback if content-length not available
            downloaded = 0
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if downloaded % (1024*1024) == 0:  # Print every MB
                        print(f"    Downloaded: {downloaded / (1024*1024):.1f} MB")
    
    return zip_path


def extract_safe(zip_path: Path, extract_measurement: bool = False) -> Path:
    """Extract SAFE from zip file"""
    print(f"[+] Extracting {zip_path.name}...")
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(zip_path.parent)
    
    # Find SAFE directory
    safe_dir = None
    for item in zip_path.parent.iterdir():
        if item.is_dir() and item.name.endswith('.SAFE'):
            safe_dir = item
            break
    
    if not safe_dir:
        raise Exception("Could not find SAFE directory after extraction")
    
    if extract_measurement:
        print("[+] Extracting measurement files...")
        meas_dir = safe_dir / "measurement"
        if meas_dir.exists():
            vv_vh_files = list(meas_dir.glob("*vv*.tiff")) + list(meas_dir.glob("*vh*.tiff"))
            
            slim_dir = zip_path.parent / "measurement_only"
            slim_dir.mkdir(exist_ok=True)
            
            for tif_file in vv_vh_files:
                shutil.copy(tif_file, slim_dir / tif_file.name)
                print(f"    extracted {tif_file.name}")
        else:
            print("    Warning: measurement directory not found")
    
    # Clean up zip file
    zip_path.unlink()
    
    return safe_dir


def main():
    args = parse_args()
    
    # Get credentials
    username = args.username or os.environ.get('CDSE_USERNAME')
    password = args.password or os.environ.get('CDSE_PASSWORD')
    
    if not username or not password:
        print("Error: CDSE credentials required!")
        print("Either provide --username and --password arguments,")
        print("or set CDSE_USERNAME and CDSE_PASSWORD environment variables.")
        print("\nRegister for free at: https://dataspace.copernicus.eu/")
        return 1
    
    # Setup output directory
    outdir = Path(args.out).expanduser().absolute()
    outdir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Get access token
        token = get_access_token(username, password)
        
        # Convert bbox to WKT
        bbox_wkt = to_polygon_wkt(args.bbox)
        
        # Search for products
        product = search_products(bbox_wkt, args.start, args.end)
        
        # Download product
        zip_path = download_product(product, token, outdir)
        
        # Extract SAFE
        safe_path = extract_safe(zip_path, args.extract_measurement)
        
        print(f"[✓] Done. Files in {outdir}")
        print(f"    SAFE directory: {safe_path}")
        
        if args.extract_measurement:
            measurement_dir = outdir / "measurement_only"
            if measurement_dir.exists():
                print(f"    Measurement files: {measurement_dir}")
    
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())