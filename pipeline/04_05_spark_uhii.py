"""
Stage 4 – Spark Partitioning
Converts preprocessed GeoTIFF LST files into a Spark DataFrame
with spatial tile partitioning for distributed processing.

Stage 5 – UHI Intensity Index (UHII)
Computes per-city, per-date UHII using urban/rural masks in Spark.
"""

import numpy as np
import rasterio
from pathlib import Path
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, FloatType,
    IntegerType, DoubleType, DateType
)

# ─── SPARK SESSION ────────────────────────────────────────────────────────────
spark = (
    SparkSession.builder
    .appName("UHI_LST_Pipeline")
    .config("spark.sql.shuffle.partitions", "200")
    .config("spark.executor.memory", "8g")
    .config("spark.driver.memory",   "4g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 4 – GeoTIFF → SPARK DATAFRAME
# ═══════════════════════════════════════════════════════════════════════════════

TILE_SIZE = 256   # pixels per tile (row/col)

SCHEMA = StructType([
    StructField("city",      StringType(),  True),
    StructField("date",      StringType(),  True),   # "YYYY-MM-DD"
    StructField("tile_row",  IntegerType(), True),
    StructField("tile_col",  IntegerType(), True),
    StructField("lon",       DoubleType(),  True),
    StructField("lat",       DoubleType(),  True),
    StructField("lst_k",     FloatType(),   True),
    StructField("ndvi",      FloatType(),   True),
    StructField("ndbi",      FloatType(),   True),
    StructField("is_urban",  IntegerType(), True),   # 1=urban, 0=rural, -1=other
])


def geotiff_to_rows(lst_path: Path, ndvi_path: Path, ndbi_path: Path,
                    city: str, date_str: str):
    """
    Generator: reads GeoTIFF tiles and yields row dicts for Spark ingestion.
    Uses tile-based chunking to avoid memory overflows on large rasters.
    """
    with rasterio.open(lst_path) as lst_src, \
         rasterio.open(ndvi_path) as ndvi_src, \
         rasterio.open(ndbi_path) as ndbi_src:

        h, w = lst_src.height, lst_src.width
        transform = lst_src.transform

        for row_off in range(0, h, TILE_SIZE):
            for col_off in range(0, w, TILE_SIZE):
                window = rasterio.windows.Window(
                    col_off, row_off,
                    min(TILE_SIZE, w - col_off),
                    min(TILE_SIZE, h - row_off)
                )
                lst  = lst_src.read(1,  window=window).astype("float32").ravel()
                ndvi = ndvi_src.read(1, window=window).astype("float32").ravel()
                ndbi = ndbi_src.read(1, window=window).astype("float32").ravel()

                # Get centre lon/lat for each pixel
                rows_idx, cols_idx = np.mgrid[
                    row_off : row_off + window.height,
                    col_off : col_off + window.width
                ]
                xs, ys = rasterio.transform.xy(
                    transform, rows_idx.ravel(), cols_idx.ravel()
                )

                tile_r = row_off // TILE_SIZE
                tile_c = col_off // TILE_SIZE

                for lst_v, ndvi_v, ndbi_v, x, y in zip(lst, ndvi, ndbi, xs, ys):
                    if np.isnan(lst_v):
                        continue
                    # Urban/rural classification
                    if ndbi_v > 0.0 and ndvi_v < 0.2:
                        is_urban = 1
                    elif ndvi_v > 0.3:
                        is_urban = 0
                    else:
                        is_urban = -1

                    yield {
                        "city": city, "date": date_str,
                        "tile_row": int(tile_r), "tile_col": int(tile_c),
                        "lon": float(x), "lat": float(y),
                        "lst_k": float(lst_v),
                        "ndvi": float(ndvi_v), "ndbi": float(ndbi_v),
                        "is_urban": int(is_urban),
                    }


def build_spark_df(processed_dir: Path, city: str) -> "DataFrame":
    """
    Build a Spark DataFrame from all processed LST/NDVI/NDBI GeoTIFFs.
    Partitioned by city, year, month for efficient querying.
    """
    all_rows = []
    lst_files = sorted(processed_dir.glob("*LST_K.tif"))

    for lst_path in lst_files:
        # Parse date from filename: <scene_id>_LST_K.tif
        # Landsat scene ID contains acquisition date YYYYMMDD
        parts = lst_path.stem.split("_")
        date_str = f"{parts[3][:4]}-{parts[3][4:6]}-{parts[3][6:8]}"
        ndvi_path = Path(str(lst_path).replace("LST_K", "NDVI"))
        ndbi_path = Path(str(lst_path).replace("LST_K", "NDBI"))
        if ndvi_path.exists() and ndbi_path.exists():
            rows = list(geotiff_to_rows(lst_path, ndvi_path, ndbi_path, city, date_str))
            all_rows.extend(rows)
            print(f"  Loaded {len(rows):,} pixels from {lst_path.name}")

    df = spark.createDataFrame(all_rows, schema=SCHEMA)
    df = (df
          .withColumn("year",  F.year(F.to_date("date")))
          .withColumn("month", F.month(F.to_date("date")))
          .repartition("city", "year", "month"))
    df.cache()
    print(f"Spark DataFrame: {df.count():,} pixels · partitions={df.rdd.getNumPartitions()}")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 5 – UHI INTENSITY INDEX
# ═══════════════════════════════════════════════════════════════════════════════

def compute_uhii(df: "DataFrame") -> "DataFrame":
    """
    Compute UHII per (city, date):
    UHII = mean(LST_urban) - mean(LST_rural)
    Returns a summary DataFrame with UHII values and pixel counts.
    """
    urban_df = (df
                .filter(F.col("is_urban") == 1)
                .groupBy("city", "date", "year", "month")
                .agg(
                    F.mean("lst_k").alias("lst_urban_mean"),
                    F.stddev("lst_k").alias("lst_urban_std"),
                    F.count("*").alias("n_urban"),
                ))

    rural_df = (df
                .filter(F.col("is_urban") == 0)
                .groupBy("city", "date")
                .agg(
                    F.mean("lst_k").alias("lst_rural_mean"),
                    F.count("*").alias("n_rural"),
                ))

    uhii_df = (urban_df
               .join(rural_df, on=["city", "date"], how="inner")
               .withColumn("uhii_k", F.col("lst_urban_mean") - F.col("lst_rural_mean"))
               .withColumn("lst_urban_c",  F.col("lst_urban_mean") - 273.15)
               .withColumn("lst_rural_c",  F.col("lst_rural_mean") - 273.15)
               .orderBy("city", "date"))

    return uhii_df


def compute_seasonal_uhii(uhii_df: "DataFrame") -> "DataFrame":
    """Group UHII by meteorological season."""
    season_expr = (
        F.when(F.col("month").isin([3, 4, 5]),  "Pre-Monsoon")
         .when(F.col("month").isin([6, 7, 8, 9]), "Monsoon")
         .otherwise("Post-Monsoon/Winter")
    )
    return (uhii_df
            .withColumn("season", season_expr)
            .groupBy("city", "year", "season")
            .agg(
                F.mean("uhii_k").alias("uhii_mean"),
                F.stddev("uhii_k").alias("uhii_std"),
                F.max("uhii_k").alias("uhii_max"),
                F.count("*").alias("n_observations"),
            )
            .orderBy("city", "year", "season"))


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    BASE_PROC_DIR = Path("data/processed")
    
    if not BASE_PROC_DIR.exists():
        print(f"Directory {BASE_PROC_DIR} does not exist.")
    else:
        print("=== Stage 4: Building Spark DataFrames ===")
        all_dfs = []
        for city_dir in [d for d in BASE_PROC_DIR.iterdir() if d.is_dir()]:
            city = city_dir.name
            lst_dir = city_dir / "lst"
            if lst_dir.exists():
                print(f"\nProcessing city: {city}")
                city_df = build_spark_df(lst_dir, city)
                all_dfs.append(city_df)
                
        if all_dfs:
            # Union all city dataframes
            df = all_dfs[0]
            for c_df in all_dfs[1:]:
                df = df.union(c_df)
            
            df.cache()
            print(f"\nCombined Spark DataFrame: {df.count():,} pixels")
            df.show(5)

            print("\n=== Stage 5: Computing UHII ===")
            uhii_df = compute_uhii(df)
            uhii_df.show(10)

            seasonal_df = compute_seasonal_uhii(uhii_df)
            seasonal_df.show(20)

            # Persist to Parquet for downstream stages
            out_uhii = Path("data/results/uhii_daily.parquet")
            out_seasonal = Path("data/results/uhii_seasonal.parquet")
            out_uhii.parent.mkdir(parents=True, exist_ok=True)
            
            uhii_df.write.mode("overwrite").parquet(str(out_uhii))
            seasonal_df.write.mode("overwrite").parquet(str(out_seasonal))
            print("Saved UHII results to Parquet.")
        else:
            print("No processed LST data found for any city.")

    spark.stop()
