# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Agent Definition | EcoTravel Agent
# MAGIC
# MAGIC **Run `01_data_pipeline.ipynb` first** to create the Delta tables this notebook queries.
# MAGIC
# MAGIC ## Architecture
# MAGIC
# MAGIC | Component | Detail |
# MAGIC |---|---|
# MAGIC | **LLM** | Claude (`claude-sonnet-4-6`) via Anthropic API |
# MAGIC | **Pattern** | ReAct — Claude reasons → picks a tool → observes result → reasons again |
# MAGIC | **Tools** | 5 tools: Delta table crowd signals + TripAdvisor + OpenWeatherMap live APIs |
# MAGIC | **Static Data** | Amadeus fixture pricing + TripAdvisor fixtures for Sedona / Savannah / Asheville |
# MAGIC | **Memory** | `SessionMemory` — preferences + conversation history per session |
# MAGIC | **Tracing** | MLflow (built into Databricks) |

# COMMAND ----------

# MAGIC %pip install --upgrade typing_extensions anthropic requests pydantic mlflow python-dotenv -q
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup — API Keys & Config

# COMMAND ----------

import os, json, requests, math, time
from dotenv import load_dotenv

load_dotenv()

try:
    from pyspark.sql import SparkSession
    _SPARK_AVAILABLE = True
except ImportError:
    _SPARK_AVAILABLE = False
    SparkSession = None

try:
    import mlflow
except ImportError:
    mlflow = None

ANTHROPIC_API_KEY   = os.getenv("ANTHROPIC_API_KEY", "")
TRIPADVISOR_API_KEY = os.getenv("TRIPADVISOR_API_KEY", "")
OWM_API_KEY         = os.getenv("OWM_API_KEY", "")

CATALOG     = "workspace"
SCHEMA      = "eco_travel"
FULL_SCHEMA = f"{CATALOG}.{SCHEMA}"   # must match 01_data_pipeline.py
CLAUDE_MODEL = "claude-sonnet-4-6"

if _SPARK_AVAILABLE:
    spark = SparkSession.builder.getOrCreate()
    print(f"Spark  : {spark.version}")
else:
    spark = None
    print("Spark  : not available (running locally — Delta queries will use fixtures)")
print(f"Schema : {SCHEMA}")
print(f"Model  : {CLAUDE_MODEL}")
print("Keys set ✓" if ANTHROPIC_API_KEY else "⚠ ANTHROPIC_API_KEY is empty — add it to .env")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Static Fixture Data
# MAGIC
# MAGIC Embedded fixture data for **Sedona AZ**, **Savannah GA**, and **Asheville NC**.  
# MAGIC Used when Amadeus API is unavailable and as the static-data demo for the presentation.  
# MAGIC This proves the full pipeline: raw data → EDA → Delta table → agent → fixture fallback.

# COMMAND ----------

AMADEUS_FIXTURE = [
    {"hotel": {"name": "Red Rock Canyon Lodge",       "hotelId": "FX001"},
     "offers": [{"price": {"total": "142.00"}}, {"price": {"total": "158.00"}}, {"price": {"total": "171.00"}}]},
    {"hotel": {"name": "Oak Creek Boutique Inn",      "hotelId": "FX002"},
     "offers": [{"price": {"total": "129.00"}}, {"price": {"total": "139.00"}}]},
    {"hotel": {"name": "Village of Oak Creek Resort", "hotelId": "FX003"},
     "offers": [{"price": {"total": "189.00"}}, {"price": {"total": "205.00"}}, {"price": {"total": "212.00"}}]},
    {"hotel": {"name": "Sedona Cathedral Rock B&B",   "hotelId": "FX004"},
     "offers": [{"price": {"total": "175.00"}}, {"price": {"total": "185.00"}}]},
    {"hotel": {"name": "Uptown Sedona Inn",           "hotelId": "FX005"},
     "offers": [{"price": {"total": "118.00"}}]},
]

TRIPADVISOR_FIXTURE = {
    "savannah": [
        {"location_id": "ta-sav-001", "name": "The Gastonian Historic Inn",        "rating": 4.7},
        {"location_id": "ta-sav-002", "name": "River Street Riverside Hotel",       "rating": 4.3},
        {"location_id": "ta-sav-003", "name": "Forsyth Park Bed & Breakfast",       "rating": 4.6},
        {"location_id": "ta-sav-004", "name": "Bohemian Hotel Savannah Riverfront", "rating": 4.2},
    ],
    "sedona": [
        {"location_id": "ta-sed-001", "name": "Red Rock Canyon Lodge",             "rating": 4.8},
        {"location_id": "ta-sed-002", "name": "L'Auberge de Sedona",               "rating": 4.9},
        {"location_id": "ta-sed-003", "name": "Enchantment Resort",                "rating": 4.7},
        {"location_id": "ta-sed-004", "name": "Amara Resort and Spa",              "rating": 4.5},
        {"location_id": "ta-sed-005", "name": "Sedona Rouge Hotel and Spa",        "rating": 4.3},
    ],
    "asheville": [
        {"location_id": "ta-ash-001", "name": "Inn on Biltmore Estate",            "rating": 4.8},
        {"location_id": "ta-ash-002", "name": "The Omni Grove Park Inn",           "rating": 4.6},
        {"location_id": "ta-ash-003", "name": "Aloft Asheville Downtown",          "rating": 4.1},
        {"location_id": "ta-ash-004", "name": "AC Hotel Asheville Downtown",       "rating": 4.3},
    ],
    "default": [
        {"location_id": "ta-def-001", "name": "City Center Hotel",                 "rating": 4.0},
        {"location_id": "ta-def-002", "name": "Riverside Inn",                     "rating": 3.8},
        {"location_id": "ta-def-003", "name": "Mountain View Lodge",               "rating": 4.2},
    ],
}

EVENTS_FIXTURE = {
    "savannah":  {"magnitude": 0.18, "names": []},
    "sedona":    {"magnitude": 0.44, "names": ["Sedona Plein Air Festival", "Verde Valley Wine Weekend"]},
    "asheville": {"magnitude": 0.31, "names": ["Downtown Art Walk"]},
    "default":   {"magnitude": 0.20, "names": []},
}

def _fixture_key(table: dict, location: str) -> str:
    low = (location or "").lower()
    for key in table:
        if key != "default" and key in low:
            return key
    return "default"

print("Fixture data loaded — Sedona, Savannah, Asheville covered.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Data Models & Session Memory

# COMMAND ----------

from typing import Optional

class UserPreferences:
    def __init__(self, budget=200.0, weather="any", max_drive=25, crowd_tolerance="low"):
        self.budget_per_night  = budget
        self.weather           = weather
        self.max_drive_miles   = max_drive
        self.crowd_tolerance   = crowd_tolerance

    @property
    def crowd_threshold(self):
        return {"low": 35.0, "medium": 55.0, "high": 80.0}.get(self.crowd_tolerance, 55.0)


class SessionMemory:
    def __init__(self):
        self._prefs    = None
        self._messages = []

    def set_preferences(self, prefs: UserPreferences): self._prefs = prefs
    def get_preferences(self): return self._prefs
    def has_preferences(self): return self._prefs is not None

    def add_turn(self, user_msg: str, assistant_reply: str):
        self._messages += [{"role": "user", "content": user_msg},
                           {"role": "assistant", "content": assistant_reply}]

    def get_history(self): return list(self._messages)
    def clear(self): self._messages.clear(); self._prefs = None

print("Models and SessionMemory ready.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## API Clients — TripAdvisor & OpenWeatherMap

# COMMAND ----------

class TripAdvisorClient:
    BASE = "https://api.content.tripadvisor.com/api/v1"

    def __init__(self, api_key: str):
        self.key     = api_key
        self.headers = {"accept": "application/json"}

    def search_hotels(self, location: str, radius_miles: int = 25) -> list:
        if not self.key:
            return self._fixture(location)
        try:
            r = requests.get(f"{self.BASE}/location/search",
                             params={"key": self.key, "searchQuery": location,
                                     "category": "hotels", "radius": radius_miles,
                                     "radiusUnit": "mi", "language": "en"},
                             headers=self.headers, timeout=10)
            r.raise_for_status()
            data = r.json().get("data", [])
            return data if data else self._fixture(location)
        except Exception as e:
            print(f"  TripAdvisor fallback ({type(e).__name__})")
            return self._fixture(location)

    def get_reviews(self, location_id: str, limit: int = 3) -> list:
        if not self.key:
            return []
        try:
            r = requests.get(f"{self.BASE}/location/{location_id}/reviews",
                             params={"key": self.key, "language": "en", "limit": limit},
                             headers=self.headers, timeout=10)
            r.raise_for_status()
            return r.json().get("data", [])
        except:
            return []

    def _fixture(self, location: str) -> list:
        return list(TRIPADVISOR_FIXTURE[_fixture_key(TRIPADVISOR_FIXTURE, location)])


class OpenWeatherMapClient:
    GEO_URL = "http://api.openweathermap.org/geo/1.0/direct"
    WX_URL  = "https://api.openweathermap.org/data/2.5/weather"

    def __init__(self, api_key: str):
        self.key = api_key

    def get_current_weather(self, city: str) -> dict:
        if not self.key:
            return {"city": city, "temp_f": 72.0, "description": "mild conditions",
                    "humidity": 55, "suitability": 0.7, "source": "default"}
        try:
            geo = requests.get(self.GEO_URL,
                               params={"q": city, "limit": 1, "appid": self.key}, timeout=8).json()
            if not geo:
                raise ValueError("City not found")
            lat, lon = geo[0]["lat"], geo[0]["lon"]
            w = requests.get(self.WX_URL,
                             params={"lat": lat, "lon": lon, "appid": self.key, "units": "imperial"},
                             timeout=8).json()
            desc = w.get("weather", [{}])[0].get("description", "n/a")
            temp = w.get("main", {}).get("temp", 70)
            suit = 0.9 if any(x in desc for x in ("clear","cloud","partly")) else 0.4
            return {"city": city, "temp_f": round(temp, 1), "description": desc,
                    "humidity": w.get("main", {}).get("humidity", 55),
                    "suitability": suit, "source": "OpenWeatherMap live"}
        except Exception as e:
            print(f"  OWM fallback ({type(e).__name__})")
            return {"city": city, "temp_f": 72.0, "description": "mild conditions",
                    "humidity": 55, "suitability": 0.7, "source": "default"}

TA_CLIENT  = TripAdvisorClient(TRIPADVISOR_API_KEY)
OWM_CLIENT = OpenWeatherMapClient(OWM_API_KEY)
print("API clients initialized.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Tool Implementations
# MAGIC
# MAGIC Each tool **combines two data sources**:
# MAGIC - **Delta tables** (`hotel_bookings`, `airbnb_listings`, `weather_normals`) — crowd & demand signals from EDA
# MAGIC - **Live APIs** (TripAdvisor, OpenWeatherMap) — real hotel names, current weather  
# MAGIC - **Static fixtures** — Amadeus pricing + event data (used when APIs unavailable)

# COMMAND ----------

if _SPARK_AVAILABLE:
    from pyspark.sql import functions as F

MONTHS = ["January","February","March","April","May","June",
          "July","August","September","October","November","December"]

# ── Shared: crowd baseline from Delta table ───────────────────────────────────
def _delta_crowd_score(country: str, month: str) -> dict:
    try:
        df = spark.sql(f"""
            SELECT COUNT(*) AS bookings,
                   ROUND(AVG(adr), 2)                             AS avg_adr,
                   ROUND(AVG(lead_time), 0)                       AS avg_lead_days,
                   ROUND(SUM(is_canceled)/COUNT(*)*100, 1)        AS cancel_pct
            FROM {FULL_SCHEMA}.hotel_bookings
            WHERE UPPER(country) = '{country.upper().strip()}'
              AND LOWER(arrival_date_month) = '{month.lower().strip()}'
              AND adr > 0
        """).toPandas()
        if df.empty or int(df['bookings'].iloc[0]) == 0:
            return {"avg_adr": 120.0, "avg_lead_days": 60.0, "cancel_pct": 30.0,
                    "bookings": 0, "crowd_score": 40.0, "source": "default (no data)"}
        row = df.iloc[0]
        adr_c  = min(float(row['avg_adr'])    / 250 * 40, 40)
        lead_c = min(float(row['avg_lead_days'])/ 200 * 30, 30)
        dem_c  = max(0, (100 - float(row['cancel_pct'])) / 100 * 30)
        return {"avg_adr":      float(row['avg_adr']),
                "avg_lead_days": float(row['avg_lead_days']),
                "cancel_pct":   float(row['cancel_pct']),
                "bookings":     int(row['bookings']),
                "crowd_score":  round(adr_c + lead_c + dem_c, 1),
                "source":       "hotel_bookings Delta table"}
    except Exception as e:
        return {"avg_adr": 120.0, "avg_lead_days": 60.0, "cancel_pct": 30.0,
                "bookings": 0, "crowd_score": 40.0, "source": f"fallback ({e})"}


# ── Tool 1: search_hotels ─────────────────────────────────────────────────────
def _search_hotels(inp: dict) -> dict:
    location     = inp.get("location", inp.get("destination", "Sedona"))
    month        = inp.get("arrival_month", "August")
    max_price    = float(inp.get("max_price", 99999))
    country_code = inp.get("country_code", "US")

    crowd = _delta_crowd_score(country_code, month)
    base  = crowd["crowd_score"]

    ta_hotels = TA_CLIENT.search_hotels(location)
    results   = []
    for i, hotel in enumerate(ta_hotels[:8]):
        # Pricing: Amadeus fixture for first 5, estimate beyond
        if i < len(AMADEUS_FIXTURE):
            offers    = AMADEUS_FIXTURE[i]["offers"]
            avg_price = round(sum(float(o["price"]["total"]) for o in offers) / len(offers), 2)
            avail_pct = min(len(offers) * 15, 90)
        else:
            avg_price = round(90 + i * 22 + abs(hash(hotel.get("name","")) % 50), 2)
            avail_pct = 60

        if avg_price > max_price:
            continue

        hotel_crowd = round(max(10, min(92, base + (i - 3) * 2.5)), 1)
        results.append({
            "name":             hotel.get("name", f"Hotel {i+1}"),
            "location_id":      hotel.get("location_id", f"ta-{i}"),
            "rating":           float(hotel.get("rating", 4.0)),
            "avg_nightly_rate": avg_price,
            "availability_pct": avail_pct,
            "crowd_score":      hotel_crowd,
        })

    results.sort(key=lambda h: h["crowd_score"])
    return {"destination": location, "month": month,
            "crowd_context": crowd, "hotels": results[:8]}


# ── Tool 2: get_crowd_score ───────────────────────────────────────────────────
def _get_crowd_score(inp: dict) -> dict:
    country  = inp.get("country", inp.get("country_code", "US"))
    month    = inp.get("arrival_month", inp.get("month", "August"))
    location = inp.get("location", country)

    result = _delta_crowd_score(country, month)

    evt_key = _fixture_key(EVENTS_FIXTURE, location)
    evt     = EVENTS_FIXTURE[evt_key]
    boost   = round(evt["magnitude"] * 20, 1)
    result["events_boost"]       = boost
    result["significant_events"] = evt["names"]
    result["crowd_score"]        = min(99, round(result["crowd_score"] + boost, 1))
    result["interpretation"] = (
        "low crowd — great time to visit"     if result["crowd_score"] < 35 else
        "moderate crowd — book early"         if result["crowd_score"] < 60 else
        "high crowd — consider alternatives"
    )
    return result


# ── Tool 3: get_weather ───────────────────────────────────────────────────────
def _get_weather(inp: dict) -> dict:
    city  = inp.get("city", inp.get("location", "Sedona"))
    month = inp.get("month", "August")

    live = OWM_CLIENT.get_current_weather(city)

    hist = {}
    try:
        month_num = MONTHS.index(month) + 1 if month in MONTHS else 8
        df = spark.sql(f"""
            SELECT ROUND(AVG(tmax_normal), 1) AS avg_high_f,
                   ROUND(AVG(prcp_normal), 2) AS avg_prcp_in
            FROM {FULL_SCHEMA}.weather_normals
            WHERE month_num = {month_num}
              AND tmax_normal IS NOT NULL
        """).toPandas()
        if not df.empty and df['avg_high_f'].iloc[0]:
            hist = {"historical_avg_high_f":   float(df['avg_high_f'].iloc[0]),
                    "historical_avg_precip_in": float(df['avg_prcp_in'].iloc[0] or 0)}
    except Exception as e:
        hist = {"historical_note": f"unavailable: {e}"}

    return {"city": city, "month": month, **live, **hist}


# ── Tool 4: search_listings ───────────────────────────────────────────────────
def _search_listings(inp: dict) -> dict:
    city        = inp.get("city", inp.get("location", ""))
    max_price   = float(inp.get("max_price", 500))
    room_type   = inp.get("room_type", "any")
    min_reviews = int(inp.get("min_reviews", 0))

    try:
        type_clause = (f"AND LOWER(room_type) LIKE '%{room_type.lower().replace('/','').replace(' ','%')}%'"
                       if room_type not in ("any", "") else "")
        df = spark.sql(f"""
            SELECT name, neighbourhood, room_type, price_usd,
                   review_scores_rating, number_of_reviews, availability_365
            FROM {FULL_SCHEMA}.airbnb_listings
            WHERE price_usd <= {max_price}
              AND price_usd > 0
              AND number_of_reviews >= {min_reviews}
              {type_clause}
            ORDER BY review_scores_rating DESC NULLS LAST, availability_365 DESC NULLS LAST
            LIMIT 10
        """).toPandas()
        return {"city": city, "listings": df.to_dict("records"),
                "total_returned": len(df)}
    except Exception as e:
        return {"city": city, "listings": [], "error": str(e)}


# ── Tool 5: build_itinerary ───────────────────────────────────────────────────
def _build_itinerary(inp: dict) -> dict:
    dest    = inp.get("destination", "the destination")
    checkin = inp.get("checkin_date", "")
    out     = inp.get("checkout_date", "")
    score   = float(inp.get("crowd_score", 50))
    wx      = inp.get("weather_summary", "pleasant conditions")
    level   = "low" if score < 35 else "moderate" if score < 60 else "high"
    return {
        "destination": dest, "checkin_date": checkin, "checkout_date": out,
        "crowd_level": level, "weather": wx,
        "itinerary_hint": (
            f"For {dest} ({checkin} to {out}): Crowd level is {level} — "
            f"{'ideal for off-peak exploration, no need to book far ahead' if level=='low' else 'book accommodations 4-6 weeks in advance' if level=='moderate' else 'consider nearby smaller towns; book 2-3 months ahead'}. "
            f"Weather: {wx}."
        )
    }


# ── Dispatcher ───────────────────────────────────────────────────────────────
def dispatch_tool(name: str, inp: dict):
    dispatch = {
        "search_hotels":   _search_hotels,
        "get_crowd_score": _get_crowd_score,
        "get_weather":     _get_weather,
        "search_listings": _search_listings,
        "build_itinerary": _build_itinerary,
    }
    fn = dispatch.get(name)
    return fn(inp) if fn else {"error": f"Unknown tool: {name}"}

print("5 tools registered: search_hotels, get_crowd_score, get_weather, search_listings, build_itinerary")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Tool Definitions (Anthropic Format)

# COMMAND ----------

TOOLS = [
    {"name": "search_hotels",
     "description": ("Search for hotels at a destination for a given arrival month. "
                     "Pulls crowd signals from the hotel_bookings Delta table, hotel names from "
                     "TripAdvisor, and pricing from Amadeus fixture data. Returns hotels sorted "
                     "by crowd score — lower score means less crowded."),
     "input_schema": {"type": "object",
                      "properties": {
                          "location":      {"type": "string",  "description": "City or destination name (e.g. 'Sedona AZ', 'Savannah Georgia')"},
                          "arrival_month": {"type": "string",  "description": "Month name (e.g. 'October')"},
                          "max_price":     {"type": "number",  "description": "Maximum nightly rate in USD"},
                          "country_code":  {"type": "string",  "description": "2-letter ISO country code, default 'US'"},
                      }, "required": ["location", "arrival_month"]}},

    {"name": "get_crowd_score",
     "description": ("Calculate the crowd score for a destination and month using hotel booking "
                     "patterns from the Delta table plus local events data. Score 0-100 (lower = "
                     "less crowded). Below 35 is excellent; above 60 is high-crowd."),
     "input_schema": {"type": "object",
                      "properties": {
                          "country":       {"type": "string", "description": "2-letter ISO country code"},
                          "arrival_month": {"type": "string", "description": "Month name (e.g. 'October')"},
                          "month":         {"type": "string", "description": "Alias for arrival_month"},
                          "location":      {"type": "string", "description": "City name for events context"},
                      }, "required": ["country"]}},

    {"name": "get_weather",
     "description": ("Get current weather from OpenWeatherMap plus historical climate normals from "
                     "the NOAA Delta table. Returns temperature (°F), conditions, humidity, and a "
                     "weather suitability score 0-1 (higher = better travel weather)."),
     "input_schema": {"type": "object",
                      "properties": {
                          "city":  {"type": "string", "description": "City name"},
                          "month": {"type": "string", "description": "Month for historical context"},
                      }, "required": ["city"]}},

    {"name": "search_listings",
     "description": ("Search Airbnb listings from the Delta table filtered by max price, room type, "
                     "and minimum reviews. Returns up to 10 listings sorted by review score."),
     "input_schema": {"type": "object",
                      "properties": {
                          "city":        {"type": "string", "description": "City name"},
                          "max_price":   {"type": "number", "description": "Max price per night (USD)"},
                          "room_type":   {"type": "string", "description": "Entire home/apt, Private room, Shared room, or any"},
                          "min_reviews": {"type": "integer","description": "Minimum number of reviews"},
                      }, "required": ["city"]}},

    {"name": "build_itinerary",
     "description": ("Generate a low-crowd itinerary for a destination using crowd score and weather context."),
     "input_schema": {"type": "object",
                      "properties": {
                          "destination":    {"type": "string"},
                          "checkin_date":   {"type": "string", "description": "YYYY-MM-DD"},
                          "checkout_date":  {"type": "string", "description": "YYYY-MM-DD"},
                          "crowd_score":    {"type": "number", "description": "0-100 crowd score"},
                          "weather_summary":{"type": "string"},
                      }, "required": ["destination", "checkin_date", "checkout_date"]}},
]
print(f"{len(TOOLS)} tools defined in Anthropic format.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## EcoTravel Agent — Claude (Anthropic)
# MAGIC
# MAGIC ReAct loop: Claude reasons → calls a tool → observes result → reasons again until it delivers a final answer.

# COMMAND ----------

import anthropic as _anthropic

SYSTEM_PROMPT = """You are EcoTravelAgent, an AI travel assistant specializing in low-crowd hotel destinations.
You help users avoid over-touristed areas by analyzing hotel booking patterns, Airbnb availability,
and weather data to produce crowd likelihood scores.

You ONLY assist with:
- Finding hotels and accommodations at a destination
- Assessing and explaining crowd levels
- Suggesting nearby low-crowd alternatives
- Building low-crowd itineraries
- Explaining crowd drivers (high occupancy, price spikes, events, season)

Gracefully reject any unrelated request and redirect: "I can help with [travel topic] instead."

At the start of a NEW session (no preferences collected yet), ask for:
1. Approximate nightly budget (USD)
2. Preferred weather: warm / cool / mild / any
3. Maximum drive distance from destination center: 15, 25, 50, or 100 miles
4. Crowd tolerance: low / medium / high

Then ask for destination, check-in date, check-out date.

Present hotel results sorted by crowd score (lowest first) in a clear markdown table.
Crowd score < 35 = excellent. Never expose raw JSON to the user.
"""

IN_SCOPE = {
    "hotel","motel","inn","stay","book","reservation","destination","travel","trip",
    "vacation","crowd","lodging","accommodation","check-in","checkout","nearby",
    "itinerary","visit","explore","beach","mountain","city","town","area","resort",
    "airbnb","room","suite","night","weekend","getaway","listing","weather","season",
    "temperature","busy","quiet","off-peak","sedona","savannah","asheville",
}


class EcoTravelAgent:
    def __init__(self, model: str = CLAUDE_MODEL):
        self.model          = model
        self.memory         = SessionMemory()
        self._client        = _anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self.tool_calls     = 0
        self.total_tokens   = 0

    def _in_scope(self, msg: str) -> bool:
        return any(t in msg.lower() for t in IN_SCOPE)

    def chat(self, user_message: str, verbose: bool = False) -> str:
        if not self._in_scope(user_message):
            return ("I specialize in travel accommodation and destination planning — "
                    "finding hotels, comparing crowd levels, checking weather, and building "
                    "low-crowd itineraries. What destination are you considering?")

        msgs = self.memory.get_history() + [{"role": "user", "content": user_message}]
        final_text = ""

        for _ in range(8):
            try:
                response = self._client.messages.create(
                    model=self.model,
                    max_tokens=4096,
                    system=SYSTEM_PROMPT,
                    tools=TOOLS,
                    messages=msgs,
                )
            except Exception as e:
                final_text = ("Sorry — I ran into a problem reaching the travel-planning "
                              "service just now. Please try again in a moment.")
                if verbose:
                    print(f"  [error] Claude API call failed: {e}")
                self.memory.add_turn(user_message, final_text)
                return final_text

            self.total_tokens += response.usage.input_tokens + response.usage.output_tokens
            msgs.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                final_text = " ".join(
                    b.text for b in response.content if hasattr(b, "text")).strip()
                break

            elif response.stop_reason == "tool_use":
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        self.tool_calls += 1
                        if verbose:
                            args_preview = json.dumps(block.input, default=str)[:100]
                            print(f"  [tool] {block.name}({args_preview})")
                        result = dispatch_tool(block.name, block.input)
                        tool_results.append({
                            "type":        "tool_result",
                            "tool_use_id": block.id,
                            "content":     json.dumps(result, default=str),
                        })
                msgs.append({"role": "user", "content": tool_results})
            else:
                final_text = f"[Stopped: {response.stop_reason}]"
                break

        self.memory.add_turn(user_message, final_text)
        return final_text


print(f"EcoTravelAgent ready  model={CLAUDE_MODEL}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quick Tool Verification
# MAGIC
# MAGIC Run each tool independently to confirm Delta tables and APIs are working.

# COMMAND ----------

print("Tool verification...")
print()

r1 = _get_crowd_score({"country": "US", "arrival_month": "August", "location": "sedona"})
print(f"get_crowd_score  score={r1['crowd_score']}  source={r1['source']}  events={r1['significant_events']}")

r2 = _get_weather({"city": "Sedona", "month": "August"})
print(f"get_weather      {r2['temp_f']}F  {r2['description']}  suitability={r2['suitability']}  source={r2['source']}")

r3 = _search_hotels({"location": "Sedona", "arrival_month": "October", "max_price": 300, "country_code": "US"})
print(f"search_hotels    {len(r3['hotels'])} hotels")
if r3['hotels']:
    h = r3['hotels'][0]
    print(f"  Best: {h['name']}  ${h['avg_nightly_rate']}/night  crowd={h['crowd_score']}  rating={h['rating']}")

r4 = _search_listings({"city": "Asheville", "max_price": 150, "room_type": "Entire home/apt", "min_reviews": 5})
print(f"search_listings  {len(r4.get('listings',[]))} listings")

print()
print("All tools verified.")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Demo 1 — Full Multi-Turn Conversation
# MAGIC
# MAGIC Shows preference collection → hotel search → crowd scoring → itinerary in one session.

# COMMAND ----------

agent = EcoTravelAgent()
print("=" * 70)
print("DEMO 1 — Full Agent Conversation")
print("=" * 70)

turns = [
    "Hi! I'm looking for a low-crowd destination for a fall trip.",
    "Budget is $200/night, I like warm weather, max 50 miles drive, low crowd tolerance.",
    "I'm thinking Sedona, Arizona. Check-in October 10, check-out October 13.",
    "Can you build a quick itinerary for that trip?",
]

for msg in turns:
    print(f"\nUser: {msg}")
    print("-" * 60)
    reply = agent.chat(msg, verbose=True)
    print(f"Agent: {reply[:700]}{'...' if len(reply)>700 else ''}")

print(f"\nTool calls: {agent.tool_calls}  |  Tokens: {agent.total_tokens:,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Demo 2 — Static Fixture Demo (Presentation Mode)
# MAGIC
# MAGIC Ask about **Sedona**, **Savannah**, or **Asheville** — all have curated fixture hotel data, pricing, and events. This demonstrates the full data pipeline end-to-end without live API calls.

# COMMAND ----------

fixture_agent = EcoTravelAgent()
print("=" * 70)
print("DEMO 2 — Static Fixture Demo (Sedona | Savannah | Asheville)")
print("=" * 70)

queries = [
    ("Crowd Check",    "What is the crowd situation in Sedona, AZ this October?"),
    ("Hotel Search",   "Find hotels in Savannah, Georgia for March under $200/night."),
    ("Events Alert",   "Are there any major events in Asheville, NC in October?"),
]

for label, query in queries:
    print(f"\n[{label}]")
    print(f"User: {query}")
    reply = fixture_agent.chat(query, verbose=True)
    print(f"Agent: {reply[:600]}{'...' if len(reply)>600 else ''}")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Demo 3 — Graceful Rejection
# MAGIC
# MAGIC The agent declines out-of-scope questions and redirects to travel topics.

# COMMAND ----------

rejection_agent = EcoTravelAgent()
print("DEMO 3 — Graceful Rejection")
print("=" * 70)

out_of_scope = [
    "What is the best restaurant in Paris?",
    "Help me write a cover letter.",
    "What is 2 + 2?",
]
for q in out_of_scope:
    print(f"User:  {q}")
    print(f"Agent: {rejection_agent.chat(q)}")
    print()

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Demo 4 — Airbnb Listings Search
# MAGIC
# MAGIC Shows `search_listings` querying the Airbnb Delta table directly.

# COMMAND ----------

listing_agent = EcoTravelAgent()
print("DEMO 4 — Airbnb Listings Search")
print("=" * 70)

msg = "Show me Airbnb entire homes under $120/night with at least 10 reviews."
print(f"User: {msg}")
reply = listing_agent.chat(msg, verbose=True)
print(f"Agent: {reply[:800]}{'...' if len(reply)>800 else ''}")