"""
Stage 11 – Machine Learning Forecasting (Spark MLlib)
Trains a Random Forest model on historical LST, NDVI, and NDBI to predict future Heat-Waves.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lag, dayofyear
from pyspark.sql.window import Window
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pathlib import Path
import os

def run_ml_forecasting():
    print("=== Stage 11: Machine Learning Heat-Wave Forecast ===")
    spark = SparkSession.builder.appName("UHI_ML_Forecast").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    parquet_path = "data/results/uhii_daily.parquet"
    if not Path(parquet_path).exists():
        print(f"Dataset not found at {parquet_path}. Cannot run ML forecast.")
        spark.stop()
        return

    df = spark.read.parquet(parquet_path)

    # 1. Feature Engineering: Create Lag features (Predicting tomorrow's LST based on today)
    windowSpec = Window.partitionBy("city").orderBy("date")
    
    df_ml = df.withColumn("lst_yesterday", lag("lst_urban_mean", 1).over(windowSpec)) \
              .withColumn("uhii_yesterday", lag("uhii_k", 1).over(windowSpec)) \
              .withColumn("day_of_year", dayofyear(col("date")))
    
    # Drop first rows that have null lag values
    df_ml = df_ml.dropna(subset=["lst_yesterday", "uhii_yesterday"])

    # Define features
    feature_cols = ["lst_yesterday", "uhii_yesterday", "n_urban", "day_of_year"]
    
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    ml_data = assembler.transform(df_ml).select("city", "date", "features", "lst_urban_mean")

    # Split into Train / Test (80/20)
    train_data, test_data = ml_data.randomSplit([0.8, 0.2], seed=42)

    # 2. Train Random Forest Regressor
    print("Training Spark MLlib Random Forest Model...")
    rf = RandomForestRegressor(featuresCol="features", labelCol="lst_urban_mean", numTrees=50, maxDepth=5)
    model = rf.fit(train_data)

    # 3. Evaluate Model
    predictions = model.transform(test_data)
    evaluator = RegressionEvaluator(labelCol="lst_urban_mean", predictionCol="prediction", metricName="rmse")
    rmse = evaluator.evaluate(predictions)
    print(f"Model RMSE on Test Data: {rmse:.2f} K")

    # 4. Generate Future Forecast (Simulated for tomorrow)
    print("Generating Forecast for tomorrow...")
    forecast_df = predictions.select("city", "date", col("lst_urban_mean").alias("actual_lst"), col("prediction").alias("forecasted_lst"))
    
    # Save to Parquet so the Dashboard can pick it up
    out_dir = Path("data/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    forecast_df.write.mode("overwrite").parquet(str(out_dir / "ml_forecast.parquet"))
    print(f"Forecast saved to {out_dir / 'ml_forecast.parquet'}")

    spark.stop()

if __name__ == "__main__":
    run_ml_forecasting()
