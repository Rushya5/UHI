"""
Stage 8 – Heat-Risk / Vulnerability Mapping
Fuses UHII maps with population density to produce ward-level risk scores.

Stage 9 – Validation and Benchmarking
Computes MAE/RMSE/R² vs IMD station data and benchmarks Spark vs single-node.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import time


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 8 – HEAT-RISK VULNERABILITY MAPPING
# ═══════════════════════════════════════════════════════════════════════════════

def normalise(series: pd.Series) -> pd.Series:
    """Min-max normalise a Pandas Series to [0, 1]."""
    return (series - series.min()) / (series.max() - series.min() + 1e-9)


def compute_ward_uhii(pixel_df: pd.DataFrame,
                      ward_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Spatially join pixel-level LST to ward polygons,
    compute per-ward mean UHII and urban pixel fraction.
    """
    from shapely.geometry import Point

    pixel_gdf = gpd.GeoDataFrame(
        pixel_df,
        geometry=gpd.points_from_xy(pixel_df["lon"], pixel_df["lat"]),
        crs="EPSG:4326"
    )
    joined = gpd.sjoin(pixel_gdf, ward_gdf[["ward_name", "geometry"]],
                       how="left", predicate="within")

    ward_stats = (joined
                  .groupby("ward_name")
                  .agg(
                      mean_lst_k=("lst_k",    "mean"),
                      std_lst_k=("lst_k",     "std"),
                      urban_frac=("is_urban", lambda x: (x == 1).mean()),
                      n_pixels=("lst_k",      "count"),
                  )
                  .reset_index())

    return ward_gdf.merge(ward_stats, on="ward_name", how="left")


def compute_heat_risk_index(ward_gdf: gpd.GeoDataFrame,
                             uhii_df: pd.DataFrame,
                             pop_raster_path: str,
                             w_uhii: float = 0.6,
                             w_pop: float = 0.4) -> gpd.GeoDataFrame:
    """
    Compute Heat-Risk Index (HRI) for each ward.
    HRI = w_uhii * UHII_norm + w_pop * PopDens_norm
    Classify into Low / Medium / High risk.
    """
    import rasterio
    from rasterio.mask import mask as rio_mask

    # Aggregate UHII to ward level (use mean over all dates)
    ward_uhii = (uhii_df
                 .groupby("ward_name")
                 .agg(uhii_mean=("uhii_k", "mean"))
                 .reset_index())
    ward_gdf = ward_gdf.merge(ward_uhii, on="ward_name", how="left")

    # Sample population density from raster per ward (zonal stats)
    pop_densities = []
    with rasterio.open(pop_raster_path) as pop_src:
        for _, row in ward_gdf.iterrows():
            try:
                out_image, _ = rio_mask(pop_src, [row.geometry.__geo_interface__],
                                        crop=True, nodata=np.nan)
                pop_mean = np.nanmean(out_image)
            except Exception:
                pop_mean = np.nan
            pop_densities.append(pop_mean)

    ward_gdf["pop_density"] = pop_densities

    # Normalise
    ward_gdf["uhii_norm"]    = normalise(ward_gdf["uhii_mean"].fillna(0))
    ward_gdf["pop_dens_norm"] = normalise(ward_gdf["pop_density"].fillna(0))

    # HRI
    ward_gdf["hri"] = (w_uhii * ward_gdf["uhii_norm"] +
                       w_pop  * ward_gdf["pop_dens_norm"])

    # Risk classification
    ward_gdf["risk_class"] = pd.cut(
        ward_gdf["hri"],
        bins=[0, 0.33, 0.67, 1.01],
        labels=["Low", "Medium", "High"],
        include_lowest=True
    )

    print(ward_gdf["risk_class"].value_counts().to_string())
    return ward_gdf


def plot_risk_map(ward_gdf: gpd.GeoDataFrame, city: str, out_dir: Path) -> None:
    """Choropleth map of ward-level heat-risk classification."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))

    # Left: HRI continuous
    ward_gdf.plot(column="hri", cmap="YlOrRd", legend=True,
                  legend_kwds={"label": "Heat-Risk Index", "shrink": 0.7},
                  ax=axes[0], edgecolor="gray", linewidth=0.3)
    axes[0].set_title(f"{city} — Heat-Risk Index (HRI)", fontsize=13)
    axes[0].axis("off")

    # Right: Risk class (categorical)
    colours = {"Low": "#5B8A72", "Medium": "#F5A623", "High": "#D0021B"}
    for risk, colour in colours.items():
        ward_gdf[ward_gdf["risk_class"] == risk].plot(
            ax=axes[1], color=colour, edgecolor="gray", linewidth=0.3, label=risk
        )
    axes[1].set_title(f"{city} — Risk Classification (Low/Medium/High)", fontsize=13)
    axes[1].legend(title="Risk", loc="lower right")
    axes[1].axis("off")

    plt.suptitle(f"Heat-Risk Vulnerability: {city}", fontsize=15, y=1.01)
    plt.tight_layout()
    out_path = out_dir / f"{city}_heat_risk_map.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved risk map → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 9 – VALIDATION & BENCHMARKING
# ═══════════════════════════════════════════════════════════════════════════════

def validate_lst_vs_stations(sat_lst_df: pd.DataFrame,
                              station_df: pd.DataFrame,
                              radius_km: float = 2.0) -> dict:
    """
    Match satellite LST pixels to nearest IMD station observations.
    Computes MAE, RMSE, R².

    sat_lst_df: [date, lon, lat, lst_k]
    station_df: [date, station_id, lon, lat, T_air_C]
    radius_km: matching radius in km
    """
    from scipy.spatial import cKDTree

    results = []
    for date, grp in sat_lst_df.groupby("date"):
        stations_day = station_df[station_df["date"] == date]
        if stations_day.empty:
            continue

        coords_sat = grp[["lat", "lon"]].values
        coords_sta = stations_day[["lat", "lon"]].values

        # Build KD-tree on satellite pixel coordinates
        tree = cKDTree(coords_sat)
        dists, idxs = tree.query(coords_sta, k=1)

        # Filter by radius (~0.01° ≈ 1 km)
        thresh = radius_km * 0.009
        for i, (d, idx) in enumerate(zip(dists, idxs)):
            if d <= thresh:
                results.append({
                    "date": date,
                    "station_id": stations_day.iloc[i]["station_id"],
                    "t_air_c": stations_day.iloc[i]["T_air_C"],
                    "lst_k":   grp.iloc[idx]["lst_k"],
                    "lst_c":   grp.iloc[idx]["lst_k"] - 273.15,
                })

    if not results:
        print("No matched station-satellite pairs found.")
        return {}

    df = pd.DataFrame(results)
    mae  = mean_absolute_error(df["t_air_c"], df["lst_c"])
    rmse = np.sqrt(mean_squared_error(df["t_air_c"], df["lst_c"]))
    r2   = r2_score(df["t_air_c"], df["lst_c"])
    bias = (df["lst_c"] - df["t_air_c"]).mean()

    metrics = {"MAE": mae, "RMSE": rmse, "R2": r2, "Bias": bias, "n_pairs": len(df)}
    print("\n=== Validation Metrics (Satellite LST vs IMD T_air) ===")
    for k, v in metrics.items():
        print(f"  {k:<8}: {v:.3f}" if isinstance(v, float) else f"  {k:<8}: {v}")
    return metrics


def benchmark_spark_vs_single(scenes_list: list, spark_fn, single_fn) -> pd.DataFrame:
    """
    Run both pipeline variants and record wall-clock time.
    scenes_list: list of scene directory paths
    spark_fn: callable(scenes) → result
    single_fn: callable(scenes) → result
    """
    records = []
    for n_scenes in [10, 30, 60, 120]:
        subset = scenes_list[:n_scenes]

        t0 = time.time()
        spark_fn(subset)
        t_spark = time.time() - t0

        t0 = time.time()
        single_fn(subset)
        t_single = time.time() - t0

        records.append({
            "n_scenes": n_scenes,
            "spark_min": t_spark / 60,
            "single_min": t_single / 60,
            "speedup": t_single / t_spark,
        })
        print(f"  n={n_scenes:3d}: Spark={t_spark/60:.1f}m  "
              f"Single={t_single/60:.1f}m  Speedup={t_single/t_spark:.1f}×")

    return pd.DataFrame(records)


def plot_benchmark(bench_df: pd.DataFrame, out_dir: Path) -> None:
    """Line chart comparing Spark vs single-node runtime."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(bench_df["n_scenes"], bench_df["spark_min"],
                 "o-", color="#4A90D9", label="Spark (4 nodes)")
    axes[0].plot(bench_df["n_scenes"], bench_df["single_min"],
                 "s--", color="#E07B54", label="Single-node Python")
    axes[0].set_xlabel("Number of Scenes")
    axes[0].set_ylabel("Runtime (minutes)")
    axes[0].set_title("Pipeline Runtime: Spark vs Single-Node")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].bar(bench_df["n_scenes"].astype(str), bench_df["speedup"],
                color="#5B8A72", edgecolor="black", linewidth=0.5)
    axes[1].axhline(1, ls="--", color="gray")
    axes[1].set_xlabel("Number of Scenes")
    axes[1].set_ylabel("Speedup (×)")
    axes[1].set_title("Spark Speedup Over Single-Node")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = out_dir / "benchmark_comparison.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved benchmark plot → {out_path}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    OUT_DIR = Path("data/results/plots")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    CITIES = [
        "Bengaluru", "Delhi", "Mumbai", "Chennai", "Kolkata", "Hyderabad",
        "Pune", "Ahmedabad", "Jaipur", "Lucknow", "Surat"
    ]

    # Stage 8 demo (requires actual GeoTIFF/parquet data)
    for city in CITIES:
        print(f"\nProcessing Heat-Risk Map for: {city}")
        # Uncomment below when actual data is available for each city:
        # ward_gdf = gpd.read_file(f"data/boundaries/{city}_wards.geojson")
        # pixel_df = pd.read_parquet(f"data/processed/pixels_{city}.parquet")
        # uhii_df  = pd.read_parquet("data/results/uhii_daily.parquet")
        # ward_uhii_gdf = compute_ward_uhii(pixel_df, ward_gdf)
        # risk_gdf = compute_heat_risk_index(ward_uhii_gdf, uhii_df, f"data/raw/{city}/gpw_pop_density.tif")
        # plot_risk_map(risk_gdf, city, OUT_DIR)
        # risk_gdf.to_file(f"data/results/{city}_risk_map.geojson", driver="GeoJSON")

    # Stage 9 demo (mock benchmark data for illustration)
    print("\nGenerating Benchmark Plots...")
    bench_demo = pd.DataFrame({
        "n_scenes":   [10,  30,   60,   120],
        "spark_min":  [3.5, 10.2, 20.8, 43.0],
        "single_min": [18,  54,  135,  272],
        "speedup":    [5.1, 5.3,  6.5,  6.3],
    })
    plot_benchmark(bench_demo, OUT_DIR)
    print("\nStage 8 & 9 complete.")
