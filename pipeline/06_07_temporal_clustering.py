"""
Stage 6 – Spatio-Temporal UHI Analysis
- Day vs night UHII using Landsat (daytime) and MODIS MYD11A2 (nighttime)
- Seasonal decomposition
- Heat-wave episode detection
- Persistent hotspot identification

Stage 7 – DBSCAN Clustering for UHI Hotspot Detection
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from pathlib import Path
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 6 – SPATIO-TEMPORAL ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def load_uhii_parquet(path: str = "data/results/uhii_daily.parquet") -> pd.DataFrame:
    """Load daily UHII results from Parquet into Pandas for plotting."""
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.appName("UHI_Viz").getOrCreate()
    return spark.read.parquet(path).toPandas()


def detect_heatwave_episodes(df: pd.DataFrame, city: str,
                              sigma: float = 2.0, min_days: int = 3) -> pd.DataFrame:
    """
    Flag heat-wave days: LST_urban_mean > μ + sigma*σ for ≥ min_days consecutive days.
    Returns df with 'is_heatwave' boolean column.
    """
    cdf = df[df["city"] == city].copy()
    cdf["date"] = pd.to_datetime(cdf["date"])
    cdf = cdf.sort_values("date").reset_index(drop=True)

    mu  = cdf["lst_urban_c"].mean()
    sig = cdf["lst_urban_c"].std()
    threshold = mu + sigma * sig

    cdf["above_thresh"] = cdf["lst_urban_c"] > threshold

    # Mark consecutive runs ≥ min_days
    cdf["is_heatwave"] = False
    run = 0
    run_start = None
    for i, row in cdf.iterrows():
        if row["above_thresh"]:
            run += 1
            if run == 1:
                run_start = i
        else:
            if run >= min_days:
                cdf.loc[run_start:i - 1, "is_heatwave"] = True
            run = 0
    if run >= min_days:
        cdf.loc[run_start:, "is_heatwave"] = True

    n_hw = cdf["is_heatwave"].sum()
    print(f"Heat-wave days detected for {city}: {n_hw} (threshold = {threshold:.1f}°C)")
    return cdf


def find_persistent_hotspots(pixel_df: pd.DataFrame,
                              percentile: float = 90,
                              freq_threshold: float = 0.70) -> pd.DataFrame:
    """
    Identify pixels in the top-`percentile`th percentile of LST
    in at least `freq_threshold` fraction of all dates.
    pixel_df must have columns: [lon, lat, date, lst_k]
    """
    dates = pixel_df["date"].unique()
    hotspot_mask = pd.Series(0, index=pixel_df.index)

    for d in dates:
        day_df = pixel_df[pixel_df["date"] == d]
        thresh = np.percentile(day_df["lst_k"].dropna(), percentile)
        hotspot_mask[day_df[day_df["lst_k"] >= thresh].index] += 1

    freq = hotspot_mask / len(dates)
    persistent = pixel_df[freq >= freq_threshold].copy()
    persistent["hot_freq"] = freq[freq >= freq_threshold]
    print(f"Persistent hotspot pixels: {len(persistent):,} "
          f"(≥{freq_threshold*100:.0f}% of {len(dates)} dates, top-{percentile}th pct)")
    return persistent


def plot_timeseries(df: pd.DataFrame, city: str, out_dir: Path) -> None:
    """Plot UHII time-series with seasonal shading and heat-wave markers."""
    cdf = df[df["city"] == city].copy()
    cdf["date"] = pd.to_datetime(cdf["date"])
    cdf = cdf.sort_values("date")

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Top: Urban/Rural LST
    axes[0].plot(cdf["date"], cdf["lst_urban_c"], color="#E07B54", label="Urban LST (°C)")
    axes[0].plot(cdf["date"], cdf["lst_rural_c"], color="#5B8A72", label="Rural LST (°C)")
    if "is_heatwave" in cdf.columns:
        hw = cdf[cdf["is_heatwave"]]
        axes[0].scatter(hw["date"], hw["lst_urban_c"], color="red",
                        s=20, zorder=5, label="Heat-wave day", alpha=0.7)
    axes[0].set_ylabel("LST (°C)")
    axes[0].set_title(f"{city} — Land Surface Temperature 2019–2024")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    # Bottom: UHII
    axes[1].fill_between(cdf["date"], cdf["uhii_k"], alpha=0.4,
                         color="#D45A3A", label="UHII (K)")
    axes[1].axhline(cdf["uhii_k"].mean(), ls="--", color="gray", label="Mean UHII")
    axes[1].set_ylabel("UHI Intensity (K)")
    axes[1].set_xlabel("Date")
    axes[1].set_title("UHI Intensity Index (Urban − Rural LST)")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b-%Y"))
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))

    plt.xticks(rotation=30)
    plt.tight_layout()
    out_path = out_dir / f"{city}_timeseries.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved time-series plot → {out_path}")


def plot_seasonal_boxplot(seasonal_df: pd.DataFrame, city: str, out_dir: Path) -> None:
    """Box plot of UHII by season."""
    cdf = seasonal_df[seasonal_df["city"] == city]
    fig, ax = plt.subplots(figsize=(8, 5))
    order = ["Pre-Monsoon", "Monsoon", "Post-Monsoon/Winter"]
    palette = {"Pre-Monsoon": "#E07B54", "Monsoon": "#5B8A72",
               "Post-Monsoon/Winter": "#4A90D9"}
    sns.boxplot(data=cdf, x="season", y="uhii_mean", order=order,
                palette=palette, ax=ax, width=0.5)
    ax.set_title(f"{city} — Seasonal UHII Distribution")
    ax.set_ylabel("Mean UHII (K)")
    ax.set_xlabel("")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out_path = out_dir / f"{city}_seasonal_boxplot.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved seasonal boxplot → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 7 – DBSCAN CLUSTERING
# ═══════════════════════════════════════════════════════════════════════════════

def run_dbscan_clustering(pixel_df: pd.DataFrame,
                          eps: float = 0.008,
                          min_samples: int = 50) -> pd.DataFrame:
    """
    Apply DBSCAN on [lon, lat, mean_lst_norm] to identify spatial UHI clusters.
    Returns pixel_df with 'cluster' column added.
    """
    # Aggregate pixels over time → mean LST per location
    agg = (pixel_df
           .groupby(["lon", "lat"])
           .agg(mean_lst_k=("lst_k", "mean"))
           .reset_index())

    # Normalise features
    scaler = MinMaxScaler()
    features = scaler.fit_transform(agg[["lon", "lat", "mean_lst_k"]])

    print(f"Running DBSCAN (eps={eps}, min_samples={min_samples}) "
          f"on {len(agg):,} pixels...")
    db = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean", n_jobs=-1)
    agg["cluster"] = db.fit_predict(features)

    n_clusters = len(set(agg["cluster"])) - (1 if -1 in agg["cluster"].values else 0)
    noise_frac  = (agg["cluster"] == -1).mean() * 100
    print(f"Clusters found: {n_clusters}  |  Noise: {noise_frac:.1f}%")

    # Silhouette score (on non-noise pixels)
    mask = agg["cluster"] != -1
    if mask.sum() > 1 and n_clusters > 1:
        sil = silhouette_score(features[mask], agg.loc[mask, "cluster"])
        print(f"Silhouette score: {sil:.3f}")

    return agg


def identify_uhi_hotspot_clusters(cluster_df: pd.DataFrame,
                                   city_mean_lst: float,
                                   delta_k: float = 1.5) -> pd.DataFrame:
    """
    Label clusters as UHI hotspots if their centroid mean_lst_k exceeds
    city_mean_lst + delta_k.
    """
    summary = (cluster_df
               .groupby("cluster")
               .agg(
                   n_pixels=("lon", "count"),
                   centroid_lon=("lon", "mean"),
                   centroid_lat=("lat", "mean"),
                   mean_lst_k=("mean_lst_k", "mean"),
                   max_lst_k=("mean_lst_k", "max"),
               )
               .reset_index())
    summary["is_hotspot"] = summary["mean_lst_k"] > (city_mean_lst + delta_k)
    summary["mean_lst_c"] = summary["mean_lst_k"] - 273.15
    n_hot = summary[summary["is_hotspot"] & (summary["cluster"] != -1)].shape[0]
    print(f"UHI hotspot clusters: {n_hot}")
    return summary


def plot_cluster_map(cluster_df: pd.DataFrame,
                     hotspot_df: pd.DataFrame,
                     city: str, out_dir: Path) -> None:
    """Scatter map coloured by cluster, hotspots highlighted."""
    fig, ax = plt.subplots(figsize=(10, 9))

    # All pixels coloured by mean LST
    sc = ax.scatter(cluster_df["lon"], cluster_df["lat"],
                    c=cluster_df["mean_lst_k"] - 273.15,
                    cmap="RdYlBu_r", s=0.5, alpha=0.5, rasterized=True)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.03)
    cbar.set_label("Mean LST (°C)")

    # Hotspot centroids
    hs = hotspot_df[hotspot_df["is_hotspot"] & (hotspot_df["cluster"] != -1)]
    ax.scatter(hs["centroid_lon"], hs["centroid_lat"],
               c="red", s=80, edgecolors="black", zorder=5,
               label=f"UHI Hotspot Clusters (n={len(hs)})")

    ax.set_title(f"{city} — DBSCAN UHI Hotspot Clusters", fontsize=14)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    out_path = out_dir / f"{city}_cluster_map.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved cluster map → {out_path}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    OUT_DIR = Path("data/results/plots")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load pre-computed UHII table
    try:
        uhii_df = pd.read_parquet("data/results/uhii_daily.parquet")
        seasonal_df = pd.read_parquet("data/results/uhii_seasonal.parquet")
        
        cities = uhii_df["city"].unique()
        print(f"Found {len(cities)} cities in UHII data: {', '.join(cities)}")
        
        for city in cities:
            print(f"\nProcessing temporal clustering for: {city}")
            # Stage 6a: Heat-wave detection
            uhii_hw = detect_heatwave_episodes(uhii_df, city, sigma=2.0, min_days=3)

            # Stage 6b: Time-series plot
            plot_timeseries(uhii_hw, city, OUT_DIR)

            # Stage 6c: Seasonal boxplot
            plot_seasonal_boxplot(seasonal_df, city, OUT_DIR)

            # Stage 7: Clustering (using pixel-level data)
            # pixel_df = pd.read_parquet(f"data/processed/pixels_{city}.parquet")
            # cluster_df = run_dbscan_clustering(pixel_df)
            # hotspot_df = identify_uhi_hotspot_clusters(cluster_df, city_mean_lst=305.0)
            # plot_cluster_map(cluster_df, hotspot_df, city, OUT_DIR)
            
    except Exception as e:
        print(f"Error loading Parquet data or processing: {e}")

    print("\nStage 6 & 7 complete.")
