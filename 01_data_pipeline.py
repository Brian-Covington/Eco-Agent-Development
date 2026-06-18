# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Data Pipeline & EDA | EcoTravel Agent
# MAGIC
# MAGIC This notebook ingests three CSV datasets, performs EDA, and writes Delta tables used by the agent.
# MAGIC
# MAGIC | Delta Table | Source | Key Agent Tool |
# MAGIC |---|---|---|
# MAGIC | `eco_travel.hotel_bookings` | Hotel Booking Demand (Kaggle ~119K rows) | `search_hotels`, `get_crowd_score` |
# MAGIC | `eco_travel.airbnb_listings` | Inside Airbnb / Maven Analytics | `search_listings` |
# MAGIC | `eco_travel.weather_normals` | NOAA Climatic Normals (Kaggle) | `get_weather` |
# MAGIC
# MAGIC **Upload CSVs first:** Databricks UI → Catalog → Upload to volume → eco_travel_project → travel_data_schema → eco_travel_volume  
# MAGIC - `hotel_bookings.csv` → `/Volumes/eco_travel_project/travel_data_schema/eco_travel_volume/hotel_bookings.csv`  
# MAGIC - `airbnb_listings.csv` → `/Volumes/eco_travel_project/travel_data_schema/eco_travel_volume/airbnb_listings.csv`  
# MAGIC - `weather_normals.csv` → `/Volumes/eco_travel_project/travel_data_schema/eco_travel_volume/weather_normals.csv`

# COMMAND ----------

# MAGIC %pip install pandas pyarrow matplotlib -q

# COMMAND ----------

import os
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, FloatType, StringType

spark = SparkSession.builder.getOrCreate()

# `display()` is a Databricks built-in — define a fallback for local/Pylance environments
try:
    display
except NameError:
    def display(df):
        try:
            print(df.toPandas().to_string())
        except Exception:
            print(df)

RAW_DATA_PATH = "/Volumes/eco_travel_project/travel_data_schema/eco_travel_volume"
CATALOG       = "workspace"
SCHEMA        = "eco_travel"
FULL_SCHEMA   = f"{CATALOG}.{SCHEMA}"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {FULL_SCHEMA}")

print(f"Spark version : {spark.version}")
print(f"Reading CSVs  : {RAW_DATA_PATH}")
print(f"Writing Delta : {SCHEMA}")
print("Schema ready.")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 1. Hotel Bookings — EDA & Pipeline
# MAGIC
# MAGIC **Source:** [Kaggle — Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)  
# MAGIC ~119,000 records from Resort Hotels and City Hotels. Key fields: `adr`, `lead_time`, `is_canceled`, `arrival_date_month`, `country`, `hotel`.

# COMMAND ----------

hotel_raw = spark.read.csv(f"{RAW_DATA_PATH}/hotel_bookings.csv", header=True, inferSchema=True)
print(f"Rows    : {hotel_raw.count():,}")
print(f"Columns : {len(hotel_raw.columns)}")
hotel_raw.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1a. Missing Value Analysis

# COMMAND ----------

null_counts = hotel_raw.select(
    [F.count(F.when(F.col(c).isNull() | (F.col(c).cast(StringType()) == 'NULL'), c)).alias(c)
     for c in hotel_raw.columns]
).toPandas().T.rename(columns={0: 'null_count'})
null_counts['null_pct'] = (null_counts['null_count'] / hotel_raw.count() * 100).round(2)
non_zero = null_counts[null_counts['null_count'] > 0].sort_values('null_count', ascending=False)
print("Columns with missing values:")
print(non_zero.to_string())
print(f"\nColumns with zero nulls: {(null_counts['null_count'] == 0).sum()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1b. Seasonal Demand — Core EDA Insight
# MAGIC
# MAGIC Monthly booking patterns directly power the **crowd score** formula.

# COMMAND ----------

month_order = ["January","February","March","April","May","June",
               "July","August","September","October","November","December"]

seasonal = (
    hotel_raw.filter(F.col("is_canceled") == 0)
    .groupBy("arrival_date_month")
    .agg(
        F.count("*").alias("confirmed_bookings"),
        F.round(F.avg("adr"), 2).alias("avg_nightly_rate"),
        F.round(F.avg("lead_time"), 0).alias("avg_lead_days"),
    )
    .toPandas()
)
seasonal['month_num'] = seasonal['arrival_date_month'].apply(
    lambda m: month_order.index(m) + 1 if m in month_order else 99)
seasonal = seasonal.sort_values('month_num').drop('month_num', axis=1)
seasonal['crowd_pressure'] = (seasonal['confirmed_bookings'] /
                               seasonal['confirmed_bookings'].max() * 100).round(1)

print("Seasonal confirmed bookings + crowd pressure:")
print(seasonal.to_string(index=False))
print(f"\nPeak month   : {seasonal.loc[seasonal['confirmed_bookings'].idxmax(), 'arrival_date_month']}")
print(f"Off-peak month: {seasonal.loc[seasonal['confirmed_bookings'].idxmin(), 'arrival_date_month']}")

display(spark.createDataFrame(seasonal))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1c. Hotel Type & Top Countries

# COMMAND ----------

print("Hotel type breakdown:")
hotel_raw.groupBy("hotel").agg(
    F.count("*").alias("total_bookings"),
    F.round(F.avg("adr"), 2).alias("avg_adr"),
    F.round(F.sum("is_canceled") / F.count("*") * 100, 1).alias("cancel_pct")
).show()

print("\nTop 10 countries by confirmed bookings:")
hotel_raw.filter(F.col("is_canceled") == 0)     .groupBy("country")     .agg(F.count("*").alias("bookings"), F.round(F.avg("adr"), 2).alias("avg_rate"))     .orderBy(F.desc("bookings")).show(10)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1d. ADR Distribution & Crowd Score Signal Validation
# MAGIC
# MAGIC The crowd score uses three normalized signals: **ADR percentile**, **lead time**, **cancellation rate**.

# COMMAND ----------

print("ADR (Average Daily Rate) distribution — confirmed bookings:")
hotel_raw.filter((F.col("is_canceled") == 0) & (F.col("adr") > 0)).select(
    F.round(F.min("adr"), 2).alias("min"),
    F.round(F.percentile_approx("adr", 0.25), 2).alias("p25"),
    F.round(F.percentile_approx("adr", 0.50), 2).alias("median"),
    F.round(F.avg("adr"), 2).alias("mean"),
    F.round(F.percentile_approx("adr", 0.75), 2).alias("p75"),
    F.round(F.percentile_approx("adr", 0.95), 2).alias("p95"),
    F.round(F.max("adr"), 2).alias("max"),
).show()

# Signal correlation
corr = hotel_raw.filter(F.col("adr") > 0).stat.corr("adr", "lead_time")
print(f"Correlation ADR <-> Lead Time: {corr:.4f}  (modest positive = busier periods booked earlier)")

# Peak vs off-peak
peak_months    = ["July", "August"]
offpeak_months = ["January", "February", "November", "December"]
peak_adr    = hotel_raw.filter(F.col("arrival_date_month").isin(peak_months) & (F.col("is_canceled")==0))                         .agg(F.round(F.avg("adr"), 2)).collect()[0][0]
offpeak_adr = hotel_raw.filter(F.col("arrival_date_month").isin(offpeak_months) & (F.col("is_canceled")==0))                         .agg(F.round(F.avg("adr"), 2)).collect()[0][0]
print(f"\nPeak season ADR (Jul/Aug)      : ${peak_adr}")
print(f"Off-peak ADR (Jan/Feb/Nov/Dec)  : ${offpeak_adr}")
print(f"Peak premium                    : {round((peak_adr/offpeak_adr - 1)*100, 1)}%")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1e. Write `hotel_bookings` Delta Table

# COMMAND ----------

hotel_clean = (
    hotel_raw
    .withColumn("adr",                     F.col("adr").cast(FloatType()))
    .withColumn("lead_time",               F.col("lead_time").cast(IntegerType()))
    .withColumn("is_canceled",             F.col("is_canceled").cast(IntegerType()))
    .withColumn("stays_in_week_nights",    F.col("stays_in_week_nights").cast(IntegerType()))
    .withColumn("stays_in_weekend_nights", F.col("stays_in_weekend_nights").cast(IntegerType()))
    .withColumnRenamed("hotel", "hotel_type")
    .filter((F.col("adr") > 0) & (F.col("adr") < 5000))
    .filter(F.col("country").isNotNull())
)
hotel_clean.write.format("delta").mode("overwrite").saveAsTable(f"{FULL_SCHEMA}.hotel_bookings")
count = spark.sql(f"SELECT COUNT(*) FROM {FULL_SCHEMA}.hotel_bookings").collect()[0][0]
print(f"hotel_bookings written: {count:,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 2. Airbnb Listings — EDA & Pipeline
# MAGIC
# MAGIC **Source:** [Inside Airbnb](https://insideairbnb.com/get-the-data/) or [Maven Analytics](https://mavenanalytics.io/data-playground)  
# MAGIC Used by `search_listings` to return short-term rental options.

# COMMAND ----------

airbnb_raw = spark.read.csv(
    f"{RAW_DATA_PATH}/airbnb_listings.csv",
    header=True, inferSchema=False, multiLine=True, escape='"')
print(f"Rows    : {airbnb_raw.count():,}")
print(f"Columns : {len(airbnb_raw.columns)}")
print(f"First 12 cols: {airbnb_raw.columns[:12]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2a. Room Type & Price Distribution

# COMMAND ----------

airbnb_priced = airbnb_raw.withColumn(
    "price_usd",
    F.regexp_replace(F.col("price"), r"[\$,]", "").cast(FloatType())
).filter(F.col("price_usd").isNotNull() & (F.col("price_usd") > 0))

print("Room type breakdown:")
airbnb_priced.groupBy("room_type").agg(
    F.count("*").alias("listings"),
    F.round(F.avg("price_usd"), 2).alias("avg_price"),
    F.round(F.percentile_approx("price_usd", 0.50), 2).alias("median_price"),
).orderBy(F.desc("listings")).show(truncate=False)

print("Price distribution:")
airbnb_priced.select(
    F.round(F.percentile_approx("price_usd", 0.10), 2).alias("p10"),
    F.round(F.percentile_approx("price_usd", 0.25), 2).alias("p25"),
    F.round(F.percentile_approx("price_usd", 0.50), 2).alias("median"),
    F.round(F.percentile_approx("price_usd", 0.75), 2).alias("p75"),
    F.round(F.percentile_approx("price_usd", 0.90), 2).alias("p90"),
).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2b. Availability & Review Quality
# MAGIC
# MAGIC Higher `availability_365` = property is less booked = proxy for lower destination crowd pressure.

# COMMAND ----------

if 'availability_365' in airbnb_raw.columns:
    print("Availability (days open in next 365):")
    airbnb_raw.withColumn("avail", F.col("availability_365").cast(IntegerType()))         .filter(F.col("avail").isNotNull()).select(
            F.round(F.avg("avail"), 0).alias("mean"),
            F.round(F.percentile_approx("avail", 0.25), 0).alias("p25"),
            F.round(F.percentile_approx("avail", 0.50), 0).alias("median"),
            F.round(F.percentile_approx("avail", 0.75), 0).alias("p75"),
        ).show()

if 'review_scores_rating' in airbnb_raw.columns:
    print("Review score distribution:")
    airbnb_raw.withColumn("score", F.col("review_scores_rating").cast(FloatType()))         .filter(F.col("score").isNotNull() & (F.col("score") > 0)).select(
            F.round(F.avg("score"), 2).alias("mean_rating"),
            F.round(F.percentile_approx("score", 0.25), 2).alias("p25"),
            F.round(F.percentile_approx("score", 0.50), 2).alias("median"),
        ).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2c. Write `airbnb_listings` Delta Table

# COMMAND ----------

agent_cols = [c for c in [
    'id', 'name', 'neighbourhood', 'neighbourhood_cleansed', 'city',
    'room_type', 'price', 'minimum_nights',
    'number_of_reviews', 'review_scores_rating', 'availability_365'
] if c in airbnb_raw.columns]

airbnb_clean = (
    airbnb_raw.select(agent_cols)
    .withColumn("price_usd",              F.regexp_replace(F.col("price"), r"[\$,]", "").cast(FloatType()))
    .withColumn("number_of_reviews",      F.col("number_of_reviews").cast(IntegerType()))
    .withColumn("availability_365",       F.col("availability_365").cast(IntegerType()))
    .withColumn("minimum_nights",         F.col("minimum_nights").cast(IntegerType()))
    .withColumn("review_scores_rating",
                F.col("review_scores_rating").cast(FloatType())
                if "review_scores_rating" in agent_cols else F.lit(None).cast(FloatType()))
    .filter(F.col("price_usd").isNotNull() & (F.col("price_usd") > 0))
)
airbnb_clean.write.format("delta").mode("overwrite").saveAsTable(f"{FULL_SCHEMA}.airbnb_listings")
count = spark.sql(f"SELECT COUNT(*) FROM {FULL_SCHEMA}.airbnb_listings").collect()[0][0]
print(f"airbnb_listings written: {count:,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 3. Weather Normals — EDA & Pipeline
# MAGIC
# MAGIC **Source:** [NOAA Climatic Normals — Kaggle](https://www.kaggle.com/datasets/noaa/noaa-u-s-climatic-normals)  
# MAGIC Pivoted to long format (one row per station per month) for efficient `get_weather` queries.

# COMMAND ----------

weather_raw = spark.read.csv(
    f"{RAW_DATA_PATH}/weather_normals.csv", header=True, inferSchema=False)
print(f"Rows (stations): {weather_raw.count():,}")
mly_cols = [c for c in weather_raw.columns if 'MLY' in c.upper() or 'NORM' in c.upper()]
print(f"Monthly-pattern columns: {len(mly_cols)}")
print(f"Sample columns: {weather_raw.columns[:10]}")
weather_raw.show(3, truncate=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3a. Temperature EDA

# COMMAND ----------

# Convert to pandas for pivot (manageable size for NOAA station data)
weather_pd = weather_raw.toPandas()
print(f"Shape: {weather_pd.shape}")

MONTHS = ["January","February","March","April","May","June",
          "July","August","September","October","November","December"]

def safe_float(v):
    try:
        v = str(v).replace("M","").replace("T","0").strip()
        f = float(v)
        return f if -9000 < f < 9000 else None
    except:
        return None

import re

# Detect annual TMAX/TMIN/PRCP columns (no trailing -NN month suffix)
# Uses re.search so we don't accidentally exclude columns with digits in non-suffix positions
tmax_col = next((c for c in weather_pd.columns
                 if 'TMAX' in c.upper() and 'NORMAL' in c.upper()
                    and not re.search(r'-\d{2}$', c)), None)
tmin_col = next((c for c in weather_pd.columns
                 if 'TMIN' in c.upper() and 'NORMAL' in c.upper()
                    and not re.search(r'-\d{2}$', c)), None)
prcp_col = next((c for c in weather_pd.columns
                 if 'PRCP' in c.upper() and 'NORMAL' in c.upper()
                    and not re.search(r'-\d{2}$', c)), None)
print(f"Detected TMAX annual col : {tmax_col}")
print(f"Detected TMIN annual col : {tmin_col}")
print(f"Detected PRCP annual col : {prcp_col}")

# Build long-format records — try per-month columns (MLY-TMAX-NORMAL-01 … -12) first,
# fall back to the annual column so every month gets its own value where available.
records = []
for _, row in weather_pd.iterrows():
    station = row.get('STATION', row.get('station', str(row.iloc[0])))
    name    = row.get('NAME', row.get('name', ''))
    for i, month in enumerate(MONTHS, 1):
        mm   = f"{i:02d}"
        tmax = (safe_float(row.get(f'MLY-TMAX-NORMAL-{mm}'))
                or safe_float(row.get(tmax_col) if tmax_col else None))
        tmin = (safe_float(row.get(f'MLY-TMIN-NORMAL-{mm}'))
                or safe_float(row.get(tmin_col) if tmin_col else None))
        prcp = (safe_float(row.get(f'MLY-PRCP-NORMAL-{mm}'))
                or safe_float(row.get(prcp_col) if prcp_col else None))
        records.append({
            'station':     station, 'station_name': name,
            'month_num':   i,       'month_name':   month,
            'tmax_normal': tmax,    'tmin_normal':  tmin,
            'prcp_normal': prcp,
        })

weather_long_pd = pd.DataFrame(records)
print(f"Long-format rows: {len(weather_long_pd):,}")
print(weather_long_pd[weather_long_pd['tmax_normal'].notna()].head(3).to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3b. Monthly Temperature Summary

# COMMAND ----------

temp_valid = weather_long_pd.dropna(subset=['tmax_normal'])
if not temp_valid.empty:
    monthly = (temp_valid.groupby(['month_num','month_name'])['tmax_normal']
               .agg(['mean','min','max']).round(1).reset_index().sort_values('month_num'))
    print("Average max temperature (°F) by month across all stations:")
    print(monthly[['month_name','mean','min','max']].to_string(index=False))
    peak = monthly.loc[monthly['mean'].idxmax(), 'month_name']
    low  = monthly.loc[monthly['mean'].idxmin(), 'month_name']
    print(f"\nWarmest avg month: {peak} | Coolest avg month: {low}")
else:
    print("Note: tmax column not auto-detected — check column names above and update tmax_col assignment.")
    print("Proceeding with null tmax values (weather_normals table will still be created).")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3c. Write `weather_normals` Delta Table

# COMMAND ----------

# Create Spark DataFrame directly from pandas (handles None values properly)
weather_spark = spark.createDataFrame(weather_long_pd)
# Cast numeric columns to proper types
weather_spark = (weather_spark
    .withColumn("month_num",   F.col("month_num").cast(IntegerType()))
    .withColumn("tmax_normal", F.col("tmax_normal").cast(FloatType()))
    .withColumn("tmin_normal", F.col("tmin_normal").cast(FloatType()))
    .withColumn("prcp_normal", F.col("prcp_normal").cast(FloatType()))
)
weather_spark.write.format("delta").mode("overwrite").saveAsTable(f"{FULL_SCHEMA}.weather_normals")
count = spark.sql(f"SELECT COUNT(*) FROM {FULL_SCHEMA}.weather_normals").collect()[0][0]
print(f"weather_normals written: {count:,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 4. Pipeline Validation

# COMMAND ----------

print("=" * 60)
print("PIPELINE VALIDATION")
print("=" * 60)

checks = {
    "hotel_bookings":  f"SELECT COUNT(*) AS rows FROM {FULL_SCHEMA}.hotel_bookings",
    "airbnb_listings": f"SELECT COUNT(*) AS rows FROM {FULL_SCHEMA}.airbnb_listings",
    "weather_normals": f"SELECT COUNT(*) AS rows FROM {FULL_SCHEMA}.weather_normals",
}
all_ok = True
for table, q in checks.items():
    rows = spark.sql(q).collect()[0][0]
    status = "✓" if rows > 0 else "✗"
    print(f"  {status} {SCHEMA}.{table:<22}: {rows:>8,} rows")
    all_ok = all_ok and rows > 0

print()
print("All tables ready — run 02_agent_definition.ipynb" if all_ok
      else "WARNING: one or more tables empty — check CSV uploads above")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 5. Crowd Score Preview
# MAGIC
# MAGIC Validate the core query logic that powers `get_crowd_score`.

# COMMAND ----------

print("Top 15 lowest-crowd country+month combinations (≥50 confirmed bookings):")
spark.sql(f"""
    SELECT
        country,
        arrival_date_month                            AS month,
        COUNT(*)                                       AS confirmed_bookings,
        ROUND(AVG(adr), 2)                             AS avg_nightly_rate,
        ROUND(AVG(lead_time), 0)                       AS avg_lead_days,
        ROUND(SUM(is_canceled)/COUNT(*)*100, 1)        AS cancel_pct
    FROM {FULL_SCHEMA}.hotel_bookings
    WHERE is_canceled = 0
    GROUP BY country, arrival_date_month
    HAVING COUNT(*) >= 50
    ORDER BY avg_nightly_rate ASC, avg_lead_days ASC
    LIMIT 15
""").show(truncate=False)

print("\nPipeline complete — proceed to 02_agent_definition.ipynb")