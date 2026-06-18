#!/usr/bin/env python3
"""
01_data_pipeline_local.py  —  Local VS Code version of notebook 01
Replaces PySpark + Delta with pandas + parquet. No Java required.

Install:
    pip install pandas pyarrow matplotlib

CSV files — place in ./data/ folder:
    hotel_bookings.csv   (Kaggle: Hotel Booking Demand ~119K rows)
    airbnb_listings.csv  (Inside Airbnb / Maven Analytics)
    weather_normals.csv  (NOAA Climatic Normals)

Outputs parquet tables to ./data/tables/ — read by 02_agent_definition_local.py
"""

import os
import re
import pandas as pd
from pathlib import Path

DATA_DIR   = Path("./data")
TABLES_DIR = Path("./data/tables")
TABLES_DIR.mkdir(parents=True, exist_ok=True)

MONTHS = ["January","February","March","April","May","June",
          "July","August","September","October","November","December"]

print(f"Reading CSVs from : {DATA_DIR.resolve()}")
print(f"Saving tables to  : {TABLES_DIR.resolve()}")

# =============================================================================
# 1. HOTEL BOOKINGS — EDA & Pipeline
# =============================================================================
print("\n" + "=" * 60)
print("1. Hotel Bookings — EDA & Pipeline")
print("=" * 60)
print("Source: Kaggle — Hotel Booking Demand (~119K rows)")

hotel_raw = pd.read_csv(DATA_DIR / "hotel_bookings.csv", low_memory=False)
print(f"Rows    : {len(hotel_raw):,}")
print(f"Columns : {len(hotel_raw.columns)}")

# ── 1a. Missing Value Analysis ────────────────────────────────────────────────
print("\n--- 1a. Missing Value Analysis ---")
null_counts = hotel_raw.isnull().sum()
null_pct    = (null_counts / len(hotel_raw) * 100).round(2)
missing     = pd.DataFrame({"null_count": null_counts, "null_pct": null_pct})
missing     = missing[missing["null_count"] > 0].sort_values("null_count", ascending=False)
print("Columns with missing values:")
print(missing.to_string())
print(f"\nColumns with zero nulls: {(null_counts == 0).sum()}")

# ── 1b. Seasonal Demand ───────────────────────────────────────────────────────
print("\n--- 1b. Seasonal Demand ---")
confirmed = hotel_raw[hotel_raw["is_canceled"] == 0].copy()
seasonal  = (confirmed
             .groupby("arrival_date_month")
             .agg(confirmed_bookings=("arrival_date_month", "count"),
                  avg_nightly_rate=("adr", "mean"),
                  avg_lead_days=("lead_time", "mean"))
             .round(2)
             .reset_index())

seasonal["month_num"] = seasonal["arrival_date_month"].apply(
    lambda m: MONTHS.index(m) + 1 if m in MONTHS else 99)
seasonal = seasonal.sort_values("month_num").drop("month_num", axis=1)
seasonal["crowd_pressure"] = (seasonal["confirmed_bookings"] /
                               seasonal["confirmed_bookings"].max() * 100).round(1)

print("Seasonal confirmed bookings + crowd pressure:")
print(seasonal.to_string(index=False))
peak_month = seasonal.loc[seasonal["confirmed_bookings"].idxmax(), "arrival_date_month"]
low_month  = seasonal.loc[seasonal["confirmed_bookings"].idxmin(), "arrival_date_month"]
print(f"\nPeak month    : {peak_month}")
print(f"Off-peak month: {low_month}")

# ── 1c. Hotel Type & Top Countries ───────────────────────────────────────────
print("\n--- 1c. Hotel Type & Top Countries ---")
print("Hotel type breakdown:")
ht = (hotel_raw.groupby("hotel")
      .agg(total_bookings=("hotel", "count"),
           avg_adr=("adr", "mean"),
           cancel_pct=("is_canceled", lambda x: round(x.mean() * 100, 1)))
      .round(2))
print(ht.to_string())

print("\nTop 10 countries by confirmed bookings:")
top_countries = (confirmed
                 .groupby("country")
                 .agg(bookings=("country", "count"), avg_rate=("adr", "mean"))
                 .round(2)
                 .sort_values("bookings", ascending=False)
                 .head(10))
print(top_countries.to_string())

# ── 1d. ADR Distribution & Crowd Score Signal Validation ─────────────────────
print("\n--- 1d. ADR Distribution ---")
conf_pos = confirmed[confirmed["adr"] > 0]
print("ADR (Average Daily Rate) distribution — confirmed bookings:")
print(conf_pos["adr"].describe(percentiles=[.25, .50, .75, .95]).round(2).to_string())

corr = hotel_raw[hotel_raw["adr"] > 0][["adr", "lead_time"]].corr().iloc[0, 1]
print(f"\nCorrelation ADR <-> Lead Time: {corr:.4f}  (modest positive = busier periods booked earlier)")

peak_months    = ["July", "August"]
offpeak_months = ["January", "February", "November", "December"]
peak_adr    = round(confirmed[confirmed["arrival_date_month"].isin(peak_months)]["adr"].mean(), 2)
offpeak_adr = round(confirmed[confirmed["arrival_date_month"].isin(offpeak_months)]["adr"].mean(), 2)
print(f"\nPeak season ADR (Jul/Aug)       : ${peak_adr}")
print(f"Off-peak ADR (Jan/Feb/Nov/Dec)  : ${offpeak_adr}")
print(f"Peak premium                    : {round((peak_adr / offpeak_adr - 1) * 100, 1)}%")

# ── 1e. Write hotel_bookings parquet ─────────────────────────────────────────
print("\n--- 1e. Writing hotel_bookings.parquet ---")
hotel_clean = hotel_raw.copy()
hotel_clean["adr"]                     = pd.to_numeric(hotel_clean["adr"], errors="coerce")
hotel_clean["lead_time"]               = pd.to_numeric(hotel_clean["lead_time"], errors="coerce").astype("Int64")
hotel_clean["is_canceled"]             = pd.to_numeric(hotel_clean["is_canceled"], errors="coerce").astype("Int64")
hotel_clean["stays_in_week_nights"]    = pd.to_numeric(hotel_clean["stays_in_week_nights"], errors="coerce").astype("Int64")
hotel_clean["stays_in_weekend_nights"] = pd.to_numeric(hotel_clean["stays_in_weekend_nights"], errors="coerce").astype("Int64")
hotel_clean = hotel_clean.rename(columns={"hotel": "hotel_type"})
hotel_clean = hotel_clean[(hotel_clean["adr"] > 0) & (hotel_clean["adr"] < 5000)]
hotel_clean = hotel_clean[hotel_clean["country"].notna()]
hotel_clean.to_parquet(TABLES_DIR / "hotel_bookings.parquet", index=False)
print(f"hotel_bookings written: {len(hotel_clean):,} rows → {TABLES_DIR / 'hotel_bookings.parquet'}")

# =============================================================================
# 2. AIRBNB LISTINGS — EDA & Pipeline
# =============================================================================
print("\n" + "=" * 60)
print("2. Airbnb Listings — EDA & Pipeline")
print("=" * 60)
print("Source: Inside Airbnb / Maven Analytics")

airbnb_raw = pd.read_csv(DATA_DIR / "airbnb_listings.csv", low_memory=False)
print(f"Rows    : {len(airbnb_raw):,}")
print(f"Columns : {len(airbnb_raw.columns)}")

# Parse price column
if "price" in airbnb_raw.columns:
    airbnb_raw["price_usd"] = (airbnb_raw["price"]
                                .astype(str)
                                .str.replace(r"[\$,]", "", regex=True)
                                .pipe(pd.to_numeric, errors="coerce"))

airbnb_priced = airbnb_raw[airbnb_raw["price_usd"].notna() & (airbnb_raw["price_usd"] > 0)].copy()

# ── 2a. Room Type & Price Distribution ───────────────────────────────────────
print("\n--- 2a. Room Type & Price Distribution ---")
if "room_type" in airbnb_raw.columns:
    print("Room type breakdown:")
    rt = (airbnb_priced.groupby("room_type")
          .agg(listings=("room_type", "count"),
               avg_price=("price_usd", "mean"),
               median_price=("price_usd", "median"))
          .round(2)
          .sort_values("listings", ascending=False))
    print(rt.to_string())

print("\nPrice distribution:")
print(airbnb_priced["price_usd"].describe(percentiles=[.10, .25, .50, .75, .90]).round(2).to_string())

# ── 2b. Availability & Review Quality ────────────────────────────────────────
print("\n--- 2b. Availability & Review Quality ---")
if "availability_365" in airbnb_raw.columns:
    avail = pd.to_numeric(airbnb_raw["availability_365"], errors="coerce").dropna()
    print(f"Availability mean: {avail.mean():.0f}  p25: {avail.quantile(.25):.0f}  "
          f"median: {avail.median():.0f}  p75: {avail.quantile(.75):.0f}")

if "review_scores_rating" in airbnb_raw.columns:
    scores = pd.to_numeric(airbnb_raw["review_scores_rating"], errors="coerce")
    scores = scores[scores > 0].dropna()
    if not scores.empty:
        print(f"Review score mean: {scores.mean():.2f}  "
              f"p25: {scores.quantile(.25):.2f}  median: {scores.median():.2f}")

# ── 2c. Write airbnb_listings parquet ────────────────────────────────────────
print("\n--- 2c. Writing airbnb_listings.parquet ---")
agent_cols = [c for c in [
    "id", "name", "neighbourhood", "neighbourhood_cleansed", "city",
    "room_type", "price", "minimum_nights",
    "number_of_reviews", "review_scores_rating", "availability_365"
] if c in airbnb_raw.columns]

airbnb_clean = airbnb_raw[agent_cols].copy()
airbnb_clean["price_usd"] = (airbnb_clean["price"].astype(str)
                              .str.replace(r"[\$,]", "", regex=True)
                              .pipe(pd.to_numeric, errors="coerce"))
airbnb_clean["number_of_reviews"]    = pd.to_numeric(airbnb_clean.get("number_of_reviews"), errors="coerce").fillna(0).astype(int)
airbnb_clean["availability_365"]     = pd.to_numeric(airbnb_clean.get("availability_365"), errors="coerce").astype("Int64")
airbnb_clean["minimum_nights"]       = pd.to_numeric(airbnb_clean.get("minimum_nights"), errors="coerce").astype("Int64")
airbnb_clean["review_scores_rating"] = pd.to_numeric(airbnb_clean.get("review_scores_rating"), errors="coerce")
airbnb_clean = airbnb_clean[airbnb_clean["price_usd"].notna() & (airbnb_clean["price_usd"] > 0)]
airbnb_clean.to_parquet(TABLES_DIR / "airbnb_listings.parquet", index=False)
print(f"airbnb_listings written: {len(airbnb_clean):,} rows → {TABLES_DIR / 'airbnb_listings.parquet'}")

# =============================================================================
# 3. WEATHER NORMALS — EDA & Pipeline
# =============================================================================
print("\n" + "=" * 60)
print("3. Weather Normals — EDA & Pipeline")
print("=" * 60)
print("Source: NOAA Climatic Normals (Kaggle)")

weather_pd = pd.read_csv(DATA_DIR / "weather_normals.csv", low_memory=False)
print(f"Shape: {weather_pd.shape}")
print(f"Sample columns: {list(weather_pd.columns[:10])}")

def safe_float(v):
    try:
        v = str(v).replace("M", "").replace("T", "0").strip()
        f = float(v)
        return f if -9000 < f < 9000 else None
    except Exception:
        return None

# Detect annual TMAX/TMIN/PRCP columns (no trailing -NN month suffix)
tmax_col = next((c for c in weather_pd.columns
                 if "TMAX" in c.upper() and "NORMAL" in c.upper()
                    and not re.search(r"-\d{2}$", c)), None)
tmin_col = next((c for c in weather_pd.columns
                 if "TMIN" in c.upper() and "NORMAL" in c.upper()
                    and not re.search(r"-\d{2}$", c)), None)
prcp_col = next((c for c in weather_pd.columns
                 if "PRCP" in c.upper() and "NORMAL" in c.upper()
                    and not re.search(r"-\d{2}$", c)), None)
print(f"Detected TMAX annual col : {tmax_col}")
print(f"Detected TMIN annual col : {tmin_col}")
print(f"Detected PRCP annual col : {prcp_col}")

# Build long-format records — try per-month columns first, fall back to annual
records = []
for _, row in weather_pd.iterrows():
    station = row.get("STATION", row.get("station", str(row.iloc[0])))
    name    = row.get("NAME",    row.get("name",    ""))
    for i, month in enumerate(MONTHS, 1):
        mm   = f"{i:02d}"
        tmax = (safe_float(row.get(f"MLY-TMAX-NORMAL-{mm}"))
                or safe_float(row.get(tmax_col) if tmax_col else None))
        tmin = (safe_float(row.get(f"MLY-TMIN-NORMAL-{mm}"))
                or safe_float(row.get(tmin_col) if tmin_col else None))
        prcp = (safe_float(row.get(f"MLY-PRCP-NORMAL-{mm}"))
                or safe_float(row.get(prcp_col) if prcp_col else None))
        records.append({
            "station":     station, "station_name": name,
            "month_num":   i,       "month_name":   month,
            "tmax_normal": tmax,    "tmin_normal":  tmin,
            "prcp_normal": prcp,
        })

weather_long = pd.DataFrame(records)
print(f"Long-format rows: {len(weather_long):,}")

# ── 3b. Monthly Temperature Summary ──────────────────────────────────────────
print("\n--- 3b. Monthly Temperature Summary ---")
temp_valid = weather_long.dropna(subset=["tmax_normal"])
if not temp_valid.empty:
    monthly = (temp_valid
               .groupby(["month_num", "month_name"])["tmax_normal"]
               .agg(["mean", "min", "max"])
               .round(1)
               .reset_index()
               .sort_values("month_num"))
    print("Average max temperature (°F) by month across all stations:")
    print(monthly[["month_name", "mean", "min", "max"]].to_string(index=False))
    warmest = monthly.loc[monthly["mean"].idxmax(), "month_name"]
    coolest = monthly.loc[monthly["mean"].idxmin(), "month_name"]
    print(f"\nWarmest avg month: {warmest} | Coolest avg month: {coolest}")
else:
    print("Note: tmax column not detected — check column names above.")

# ── 3c. Write weather_normals parquet ────────────────────────────────────────
print("\n--- 3c. Writing weather_normals.parquet ---")
weather_long["tmax_normal"] = pd.to_numeric(weather_long["tmax_normal"], errors="coerce")
weather_long["tmin_normal"] = pd.to_numeric(weather_long["tmin_normal"], errors="coerce")
weather_long["prcp_normal"] = pd.to_numeric(weather_long["prcp_normal"], errors="coerce")
weather_long.to_parquet(TABLES_DIR / "weather_normals.parquet", index=False)
print(f"weather_normals written: {len(weather_long):,} rows → {TABLES_DIR / 'weather_normals.parquet'}")

# =============================================================================
# 4. PIPELINE VALIDATION
# =============================================================================
print("\n" + "=" * 60)
print("PIPELINE VALIDATION")
print("=" * 60)

tables = {
    "hotel_bookings":  TABLES_DIR / "hotel_bookings.parquet",
    "airbnb_listings": TABLES_DIR / "airbnb_listings.parquet",
    "weather_normals": TABLES_DIR / "weather_normals.parquet",
}
all_ok = True
for name, path in tables.items():
    if path.exists():
        rows = len(pd.read_parquet(path))
        status = "OK" if rows > 0 else "EMPTY"
        print(f"  [{status}] {name:<25}: {rows:>8,} rows")
        all_ok = all_ok and rows > 0
    else:
        print(f"  [MISSING] {name:<25}: file not found")
        all_ok = False

print()
if all_ok:
    print("All tables ready — run 02_agent_definition_local.py")
else:
    print("WARNING: one or more tables missing — check CSV files in ./data/")

# =============================================================================
# 5. CROWD SCORE PREVIEW
# =============================================================================
print("\n" + "=" * 60)
print("5. Crowd Score Preview")
print("=" * 60)

hotel_df      = pd.read_parquet(TABLES_DIR / "hotel_bookings.parquet")
confirmed_all = hotel_df[hotel_df["is_canceled"] == 0]
crowd_preview = (
    confirmed_all[confirmed_all["adr"] > 0]
    .groupby(["country", "arrival_date_month"])
    .agg(confirmed_bookings=("adr", "count"),
         avg_nightly_rate=("adr", "mean"),
         avg_lead_days=("lead_time", "mean"),
         cancel_pct=("is_canceled", lambda x: round(float(x.mean()) * 100, 1)))
    .round(2)
    .reset_index()
    .query("confirmed_bookings >= 50")
    .sort_values(["avg_nightly_rate", "avg_lead_days"])
    .head(15)
)
print("Top 15 lowest-crowd country+month combinations (>=50 confirmed bookings):")
print(crowd_preview.to_string(index=False))
print("\nPipeline complete — proceed to 02_agent_definition_local.py")
