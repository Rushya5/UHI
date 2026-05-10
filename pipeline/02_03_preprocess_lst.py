"""
Stage 2 – Preprocessing
Cloud masking, reprojection (UTM 43N), resampling, and band extraction.
Stage 3 – LST Computation
Physics-based LST retrieval from Landsat-8/9 thermal Band 10.
"""

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject
from pathlib import Path

TARGET_CRS = "EPSG:32643"   # UTM Zone 43N (Bengaluru)
TARGET_RES = 30             # metres


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 2 – PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def apply_cloud_mask_landsat(qa_array: np.ndarray) -> np.ndarray:
    """
    Landsat Collection-2 QA_PIXEL bitmask.
    Bit 3 = Cloud · Bit 4 = Cloud shadow · Bit 1 = Dilated cloud
    Returns boolean mask: True = valid pixel.
    """
    cloud_bit         = (1 << 3)
    cloud_shadow_bit  = (1 << 4)
    dilated_cloud_bit = (1 << 1)
    bad = (qa_array & cloud_bit) | (qa_array & cloud_shadow_bit) | (qa_array & dilated_cloud_bit)
    return bad == 0   # True → keep


def reproject_to_utm(src_path: Path, dst_path: Path,
                     target_crs: str = TARGET_CRS,
                     target_res: int = TARGET_RES) -> None:
    """Reproject and resample a GeoTIFF to target CRS and resolution."""
    with rasterio.open(src_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, target_crs, src.width, src.height, *src.bounds,
            resolution=target_res
        )
        meta = src.meta.copy()
        meta.update(crs=target_crs, transform=transform,
                    width=width, height=height, compress="lzw")

        with rasterio.open(dst_path, "w", **meta) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=target_crs,
                    resampling=Resampling.bilinear,
                )
    print(f"Reprojected → {dst_path.name}")


def extract_bands(scene_dir: Path) -> dict:
    """
    Extract relevant Landsat C2 L2 bands as float32 arrays.
    Returns dict keyed by band alias.
    """
    band_map = {
        "blue"  : "SR_B2",
        "red"   : "SR_B4",
        "nir"   : "SR_B5",
        "swir1" : "SR_B6",
        "tir1"  : "ST_B10",   # Surface Temperature
        "qa"    : "QA_PIXEL",
    }
    arrays = {}
    for alias, bname in band_map.items():
        matches = list(scene_dir.glob(f"*{bname}*.TIF"))
        if not matches:
            print(f"  WARNING: {bname} not found in {scene_dir.name}")
            continue
        with rasterio.open(matches[0]) as src:
            arrays[alias] = src.read(1).astype("float32")
            if alias == "tir1":
                arrays["profile"] = src.profile
    return arrays


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 3 – LST COMPUTATION
# ═══════════════════════════════════════════════════════════════════════════════

# Constants
NDVI_SOIL = 0.2
NDVI_VEG  = 0.5
EPS_SOIL  = 0.996
EPS_VEG   = 0.973
LAMBDA    = 10.895e-6   # centre wavelength Band 10 (m)
RHO       = 1.438e-2    # h*c/σ (m·K)


def compute_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Normalised Difference Vegetation Index."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
    return np.clip(np.nan_to_num(ndvi), -1.0, 1.0)


def compute_ndbi(nir: np.ndarray, swir1: np.ndarray) -> np.ndarray:
    """Normalised Difference Built-up Index."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ndbi = (swir1 - nir) / (swir1 + nir)
    return np.clip(np.nan_to_num(ndbi), -1.0, 1.0)


def compute_emissivity(ndvi: np.ndarray) -> np.ndarray:
    """Estimate land-surface emissivity from NDVI (Sobrino et al., 2004)."""
    fvc = np.clip((ndvi - NDVI_SOIL) / (NDVI_VEG - NDVI_SOIL), 0, 1) ** 2
    eps = EPS_SOIL * (1 - fvc) + EPS_VEG * fvc
    # Cavity effect for mixed pixels
    d_eps = (1 - EPS_SOIL) * (1 - fvc) * 0.55 * EPS_VEG
    return eps + d_eps


def landsat_c2_lst(st_b10: np.ndarray) -> np.ndarray:
    """
    Convert Landsat C2 Level-2 ST_B10 DN to LST in Kelvin.
    Scale factor: 0.00341802 · offset: 149.0  (USGS C2 L2 spec)
    """
    return st_b10 * 0.00341802 + 149.0


def lst_from_brightness_temp(tb: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """
    Single-channel LST retrieval from brightness temperature.
    Jimenez-Munoz & Sobrino (2003) / Weng et al. (2004)
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        lst = tb / (1 + (LAMBDA * tb / RHO) * np.log(eps))
    return lst


def process_scene(scene_dir: Path, out_dir: Path) -> None:
    """End-to-end preprocessing + LST for one Landsat scene."""
    print(f"\nProcessing: {scene_dir.name}")
    bands = extract_bands(scene_dir)

    if "qa" in bands:
        valid = apply_cloud_mask_landsat(bands["qa"].astype("uint16"))
    else:
        valid = np.ones_like(bands["red"], dtype=bool)

    ndvi  = compute_ndvi(bands["red"], bands["nir"])
    ndbi  = compute_ndbi(bands["nir"], bands["swir1"])
    eps   = compute_emissivity(ndvi)
    lst_k = landsat_c2_lst(bands["tir1"])

    # Apply cloud mask
    lst_k[~valid] = np.nan
    ndvi[~valid]  = np.nan
    ndbi[~valid]  = np.nan

    lst_c = lst_k - 273.15   # Celsius

    # Save outputs
    profile = bands.get("profile", {})
    for arr, name in [(lst_k, "LST_K"), (lst_c, "LST_C"),
                      (ndvi, "NDVI"), (ndbi, "NDBI"), (eps, "Emissivity")]:
        out_path = out_dir / f"{scene_dir.name}_{name}.tif"
        if profile:
            profile.update(dtype="float32", count=1, nodata=np.nan)
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(arr.astype("float32"), 1)
    print(f"  → LST range: {np.nanmin(lst_c):.1f}–{np.nanmax(lst_c):.1f} °C "
          f"| cloud-free pixels: {valid.sum():,}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    BASE_RAW_DIR = Path("data/raw")
    BASE_OUT_DIR = Path("data/processed")
    
    if not BASE_RAW_DIR.exists():
        print(f"Directory {BASE_RAW_DIR} does not exist.")
    else:
        # Loop through each city directory in data/raw/
        for city_dir in [d for d in BASE_RAW_DIR.iterdir() if d.is_dir()]:
            city = city_dir.name
            raw_landsat_dir = city_dir / "landsat"
            out_dir = BASE_OUT_DIR / city / "lst"
            out_dir.mkdir(parents=True, exist_ok=True)

            if raw_landsat_dir.exists():
                scenes = sorted(raw_landsat_dir.glob("LC0*/"))
                print(f"\nFound {len(scenes)} Landsat scenes to process for {city}.")
                for scene in scenes:
                    process_scene(scene, out_dir)
            else:
                print(f"\nNo landsat directory found for {city} in {raw_landsat_dir}.")
