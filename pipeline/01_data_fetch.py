"""
Stage 1 – Data Fetch
Fetches Landsat-8/9 and MODIS LST scenes for a given city bounding box and date range.
Supports both Google Earth Engine (GEE) API and direct USGS/LP DAAC download.
"""

import os
import requests
import geopandas as gpd
from pathlib import Path
from datetime import datetime, timedelta

# ─── CONFIG ───────────────────────────────────────────────────────────────────
CITIES = {
    "Bengaluru": (77.45, 12.82, 77.78, 13.15),
    "Delhi": (76.84, 28.40, 77.33, 28.88),
    "Mumbai": (72.77, 18.89, 73.00, 19.27),
    "Chennai": (80.12, 12.92, 80.32, 13.18),
    "Kolkata": (88.25, 22.45, 88.45, 22.65),
    "Hyderabad": (78.25, 17.25, 78.65, 17.55),
    "Pune": (73.70, 18.40, 74.05, 18.65),
    "Ahmedabad": (72.45, 22.90, 72.70, 23.15),
    "Jaipur": (75.65, 26.75, 75.95, 27.05),
    "Lucknow": (80.80, 26.70, 81.10, 27.00),
    "Surat": (72.70, 21.10, 72.95, 21.30),
}

# For live data, fetch the latest scenes from the last 60 days
live_end = datetime.now()
live_start = live_end - timedelta(days=60)
START     = live_start.strftime("%Y-%m-%d")
END       = live_end.strftime("%Y-%m-%d")

BASE_OUT_DIR = Path("data/raw")

# ─── OPTION A: Google Earth Engine ────────────────────────────────────────────
def fetch_via_gee(bbox, start, end, city, out_dir):
    """
    Uses GEE Python API to export Landsat-8/9 LST tiles and MODIS MOD11A2 to GCS/Drive.
    Requires: pip install earthengine-api  &&  earthengine authenticate
    """
    import ee
    ee.Initialize()

    region = ee.Geometry.Rectangle(list(bbox))

    # --- Landsat-8 Collection-2 Level-2 (Band ST_B10 = LST in Kelvin × 0.00341802 + 149.0)
    ls8 = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUD_COVER", 20))
        .select(["ST_B10", "QA_PIXEL", "SR_B4", "SR_B5"])
    )

    # --- MODIS MOD11A2 (LST_Day_1km, LST_Night_1km)
    modis = (
        ee.ImageCollection("MODIS/061/MOD11A2")
        .filterBounds(region)
        .filterDate(start, end)
        .select(["LST_Day_1km", "LST_Night_1km", "QC_Day"])
    )
    
    # --- Sentinel-5P TROPOMI (NO2 column number density) for Air Quality Correlation
    s5p = (
        ee.ImageCollection("COPERNICUS/S5P/NRTI/L3_NO2")
        .filterBounds(region)
        .filterDate(start, end)
        .select(["NO2_column_number_density"])
    )

    print(f"Landsat scenes found : {ls8.size().getInfo()}")
    print(f"MODIS composites     : {modis.size().getInfo()}")
    print(f"Sentinel-5P NO2      : {s5p.size().getInfo()}")

    import requests, zipfile, io
    
    landsat_dir = out_dir / "landsat"
    landsat_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{city}] Requesting direct download URL from Google Earth Engine...")
    try:
        url = ls8.first().select("ST_B10").getDownloadURL({
            'scale': 30,
            'crs': 'EPSG:4326',
            'region': region,
            'format': 'GEO_TIFF'
        })
        
        print(f"[{city}] Downloading Landsat GeoTIFF to your machine...")
        r = requests.get(url, timeout=60)
        
        if r.status_code == 200:
            file_path = landsat_dir / f"LST_{city}_sample.tif"
            with open(file_path, "wb") as f:
                f.write(r.content)
            print(f"[{city}] Successfully saved to: {file_path}")
        else:
            print(f"[{city}] Download failed. Status Code: {r.status_code}")
            
    except Exception as e:
        print(f"[{city}] Direct download error (City might be too large for direct download): {e}")


# ─── OPTION B: Direct USGS EarthExplorer API (M2M) ───────────────────────────
def fetch_via_usgs_m2m(bbox, start, end, username, token, out_dir):
    """
    Downloads Landsat scenes directly from USGS Machine-to-Machine (M2M) API.
    Requires a free USGS EarthExplorer account + M2M access.
    """
    BASE = "https://m2m.cr.usgs.gov/api/api/json/stable/"

    def post(endpoint, payload):
        r = requests.post(BASE + endpoint, json=payload,
                          headers={"X-Auth-Token": token})
        r.raise_for_status()
        return r.json()["data"]

    # Search for Landsat 8 scenes
    results = post("scene-search", {
        "datasetName": "landsat_ot_c2_l2",
        "spatialFilter": {
            "filterType": "mbr",
            "lowerLeft":  {"longitude": bbox[0], "latitude": bbox[1]},
            "upperRight": {"longitude": bbox[2], "latitude": bbox[3]},
        },
        "acquisitionFilter": {"start": start, "end": end},
        "maxResults": 500,
        "sortDirection": "ASC",
    })

    entity_ids = [r["entityId"] for r in results.get("results", [])]
    print(f"Found {len(entity_ids)} Landsat scenes via USGS M2M")

    # Download loop (pseudocode – actual download requires order/request steps)
    for eid in entity_ids[:5]:   # limit for demo
        dl_opts = post("download-options", {"datasetName": "landsat_ot_c2_l2",
                                             "entityIds": [eid]})
        print(f"Download options for {eid}: {[d['productName'] for d in dl_opts]}")


# ─── OPTION C: Direct MODIS LP DAAC HTTPS ─────────────────────────────────────
def fetch_modis_lpdaac(tiles, start_year, end_year, product, out_dir):
    """
    Downloads MODIS HDF tiles from NASA LP DAAC HTTPS endpoint.
    tiles: list of MODIS tile IDs e.g. ['h25v07', 'h25v08']
    product: e.g. 'MOD11A2'
    Requires NASA Earthdata login credentials in ~/.netrc
    """
    import urllib.request
    BASE = f"https://e4ftl01.cr.usgs.gov/MOLT/{product}.061/"

    for year in range(start_year, end_year + 1):
        for doy in range(1, 366, 8):  # 8-day composites
            date_str = f"{year}.{doy:03d}"
            for tile in tiles:
                url = f"{BASE}{date_str}/{product}.A{year}{doy:03d}.{tile}.061.hdf"
                dest = out_dir / Path(url).name
                if not dest.exists():
                    try:
                        urllib.request.urlretrieve(url, dest)
                        print(f"Downloaded: {dest.name}")
                    except Exception as e:
                        print(f"  Skip {dest.name}: {e}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    for city, bbox in CITIES.items():
        print(f"\n=== Data Fetch Stage: {city} ({START} → {END}) ===")
        city_out_dir = BASE_OUT_DIR / city
        city_out_dir.mkdir(parents=True, exist_ok=True)
        
        # Choose ONE of the fetch methods above based on available credentials.
        fetch_via_gee(bbox, START, END, city, city_out_dir)
        # fetch_via_usgs_m2m(bbox, START, END, username="YOUR_USER", token="YOUR_TOKEN", out_dir=city_out_dir)
        # fetch_modis_lpdaac(['h25v07','h25v08'], 2019, 2024, 'MOD11A2', city_out_dir)
    print("\nData fetch triggered.")
