#!/usr/bin/env python3
"""
02_agent_definition_local.py  —  Local VS Code version of notebook 02
Replaces spark.sql() Delta queries with pandas parquet reads. No Java required.

Install:
    pip install anthropic requests python-dotenv pandas pyarrow

Run 01_data_pipeline_local.py first to generate ./data/tables/*.parquet

Add to .env in this folder:
    ANTHROPIC_API_KEY=sk-ant-...
    TRIPADVISOR_API_KEY=...   (optional — fixtures used if empty)
    OWM_API_KEY=...           (optional — default weather if empty)
"""

import os, json, requests, time
from dotenv import load_dotenv
from pathlib import Path
import pandas as pd

load_dotenv()

ANTHROPIC_API_KEY   = os.getenv("ANTHROPIC_API_KEY", "")
TRIPADVISOR_API_KEY = os.getenv("TRIPADVISOR_API_KEY", "")
OWM_API_KEY         = os.getenv("OWM_API_KEY", "")

TABLES_DIR   = Path("./data/tables")
CLAUDE_MODEL = "claude-sonnet-4-6"

print(f"Tables : {TABLES_DIR.resolve()}")
print(f"Model  : {CLAUDE_MODEL}")
print("Keys set ✓" if ANTHROPIC_API_KEY else "⚠  ANTHROPIC_API_KEY not set — add to .env")

# =============================================================================
# Load parquet tables once at startup
# =============================================================================
def _load_table(name: str) -> pd.DataFrame:
    path = TABLES_DIR / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    print(f"⚠  {name}.parquet not found — run 01_data_pipeline_local.py first")
    return pd.DataFrame()

_hotel_df   = _load_table("hotel_bookings")
_airbnb_df  = _load_table("airbnb_listings")
_weather_df = _load_table("weather_normals")
print(f"Loaded : hotel={len(_hotel_df):,}  airbnb={len(_airbnb_df):,}  weather={len(_weather_df):,} rows")

# =============================================================================
# Static Fixture Data
# =============================================================================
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

print("Fixture data loaded.")

# =============================================================================
# Data Models & Session Memory
# =============================================================================
class UserPreferences:
    def __init__(self, budget=200.0, weather="any", max_drive=25, crowd_tolerance="low"):
        self.budget_per_night = budget
        self.weather          = weather
        self.max_drive_miles  = max_drive
        self.crowd_tolerance  = crowd_tolerance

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
        self._messages += [{"role": "user",      "content": user_msg},
                           {"role": "assistant", "content": assistant_reply}]

    def get_history(self): return list(self._messages)
    def clear(self):       self._messages.clear(); self._prefs = None

print("SessionMemory ready.")

# =============================================================================
# API Clients — TripAdvisor & OpenWeatherMap
# =============================================================================
MONTHS = ["January","February","March","April","May","June",
          "July","August","September","October","November","December"]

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
                             params={"lat": lat, "lon": lon,
                                     "appid": self.key, "units": "imperial"}, timeout=8).json()
            desc = w.get("weather", [{}])[0].get("description", "n/a")
            temp = w.get("main", {}).get("temp", 70)
            suit = 0.9 if any(x in desc for x in ("clear", "cloud", "partly")) else 0.4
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

# =============================================================================
# Tool Implementations — pandas parquet instead of spark.sql()
# =============================================================================

def _parquet_crowd_score(country: str, month: str) -> dict:
    """Replaces _delta_crowd_score — queries hotel_bookings.parquet with pandas."""
    try:
        if _hotel_df.empty:
            raise ValueError("hotel_bookings.parquet not loaded")
        mask = (
            (_hotel_df["country"].str.upper() == country.upper().strip()) &
            (_hotel_df["arrival_date_month"].str.lower() == month.lower().strip()) &
            (_hotel_df["adr"] > 0)
        )
        sub = _hotel_df[mask]
        if sub.empty:
            return {"avg_adr": 120.0, "avg_lead_days": 60.0, "cancel_pct": 30.0,
                    "bookings": 0, "crowd_score": 40.0, "source": "default (no data)"}
        avg_adr    = float(sub["adr"].mean())
        avg_lead   = float(sub["lead_time"].mean())
        cancel_pct = float(sub["is_canceled"].mean() * 100)
        bookings   = len(sub)
        adr_c  = min(avg_adr  / 250 * 40, 40)
        lead_c = min(avg_lead / 200 * 30, 30)
        dem_c  = max(0, (100 - cancel_pct) / 100 * 30)
        return {"avg_adr":       round(avg_adr, 2),
                "avg_lead_days": round(avg_lead, 0),
                "cancel_pct":    round(cancel_pct, 1),
                "bookings":      bookings,
                "crowd_score":   round(adr_c + lead_c + dem_c, 1),
                "source":        "hotel_bookings parquet"}
    except Exception as e:
        return {"avg_adr": 120.0, "avg_lead_days": 60.0, "cancel_pct": 30.0,
                "bookings": 0, "crowd_score": 40.0, "source": f"fallback ({e})"}


# ── Tool 1: search_hotels ─────────────────────────────────────────────────────
def _search_hotels(inp: dict) -> dict:
    location     = inp.get("location", inp.get("destination", "Sedona"))
    month        = inp.get("arrival_month", "August")
    max_price    = float(inp.get("max_price", 99999))
    country_code = inp.get("country_code", "US")

    crowd   = _parquet_crowd_score(country_code, month)
    base    = crowd["crowd_score"]
    ta_hotels = TA_CLIENT.search_hotels(location)
    results = []
    for i, hotel in enumerate(ta_hotels[:8]):
        if i < len(AMADEUS_FIXTURE):
            offers    = AMADEUS_FIXTURE[i]["offers"]
            avg_price = round(sum(float(o["price"]["total"]) for o in offers) / len(offers), 2)
            avail_pct = min(len(offers) * 15, 90)
        else:
            avg_price = round(90 + i * 22 + abs(hash(hotel.get("name", "")) % 50), 2)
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

    result   = _parquet_crowd_score(country, month)
    evt_key  = _fixture_key(EVENTS_FIXTURE, location)
    evt      = EVENTS_FIXTURE[evt_key]
    boost    = round(evt["magnitude"] * 20, 1)
    result["events_boost"]       = boost
    result["significant_events"] = evt["names"]
    result["crowd_score"]        = min(99, round(result["crowd_score"] + boost, 1))
    result["interpretation"] = (
        "low crowd — great time to visit"    if result["crowd_score"] < 35 else
        "moderate crowd — book early"        if result["crowd_score"] < 60 else
        "high crowd — consider alternatives"
    )
    return result


# ── Tool 3: get_weather ───────────────────────────────────────────────────────
def _get_weather(inp: dict) -> dict:
    city  = inp.get("city", inp.get("location", "Sedona"))
    month = inp.get("month", "August")
    live  = OWM_CLIENT.get_current_weather(city)

    hist = {}
    try:
        if not _weather_df.empty:
            month_num = MONTHS.index(month) + 1 if month in MONTHS else 8
            sub = _weather_df[
                (_weather_df["month_num"] == month_num) &
                (_weather_df["tmax_normal"].notna())
            ]
            if not sub.empty:
                hist = {
                    "historical_avg_high_f":   round(float(sub["tmax_normal"].mean()), 1),
                    "historical_avg_precip_in": round(float(sub["prcp_normal"].mean()
                                                            if "prcp_normal" in sub.columns else 0), 2),
                }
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
        if _airbnb_df.empty:
            raise ValueError("airbnb_listings.parquet not loaded")
        mask = (
            (_airbnb_df["price_usd"] <= max_price) &
            (_airbnb_df["price_usd"] > 0) &
            (_airbnb_df["number_of_reviews"] >= min_reviews)
        )
        if room_type not in ("any", ""):
            rt_pattern = room_type.lower().replace("/", "").replace(" ", "")
            mask &= _airbnb_df["room_type"].str.lower().str.replace("/", "", regex=False).str.contains(
                rt_pattern, na=False)

        cols = [c for c in ["name", "neighbourhood", "room_type", "price_usd",
                             "review_scores_rating", "number_of_reviews", "availability_365"]
                if c in _airbnb_df.columns]
        sub = (_airbnb_df[mask][cols]
               .sort_values(["review_scores_rating", "availability_365"],
                            ascending=[False, False], na_position="last")
               .head(10))
        return {"city": city, "listings": sub.to_dict("records"), "total_returned": len(sub)}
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
            f"{'ideal for off-peak exploration, no need to book far ahead' if level == 'low' else 'book accommodations 4-6 weeks in advance' if level == 'moderate' else 'consider nearby smaller towns; book 2-3 months ahead'}. "
            f"Weather: {wx}."
        )
    }


# ── Dispatcher ────────────────────────────────────────────────────────────────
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

# =============================================================================
# Tool Definitions (Anthropic Format)
# =============================================================================
TOOLS = [
    {"name": "search_hotels",
     "description": ("Search for hotels at a destination for a given arrival month. "
                     "Pulls crowd signals from hotel_bookings parquet, hotel names from "
                     "TripAdvisor, and pricing from Amadeus fixture data."),
     "input_schema": {"type": "object",
                      "properties": {
                          "location":      {"type": "string",  "description": "City or destination name"},
                          "arrival_month": {"type": "string",  "description": "Month name (e.g. 'October')"},
                          "max_price":     {"type": "number",  "description": "Maximum nightly rate USD"},
                          "country_code":  {"type": "string",  "description": "2-letter ISO country code, default 'US'"},
                      }, "required": ["location", "arrival_month"]}},

    {"name": "get_crowd_score",
     "description": ("Calculate the crowd score 0-100 for a destination and month. "
                     "Below 35 is excellent; above 60 is high-crowd."),
     "input_schema": {"type": "object",
                      "properties": {
                          "country":       {"type": "string", "description": "2-letter ISO country code"},
                          "arrival_month": {"type": "string", "description": "Month name (e.g. 'October')"},
                          "month":         {"type": "string", "description": "Alias for arrival_month"},
                          "location":      {"type": "string", "description": "City name for events context"},
                      }, "required": ["country"]}},

    {"name": "get_weather",
     "description": ("Get current weather from OpenWeatherMap plus historical NOAA normals. "
                     "Returns temperature (°F), conditions, and a suitability score 0-1."),
     "input_schema": {"type": "object",
                      "properties": {
                          "city":  {"type": "string", "description": "City name"},
                          "month": {"type": "string", "description": "Month for historical context"},
                      }, "required": ["city"]}},

    {"name": "search_listings",
     "description": "Search Airbnb listings filtered by max price, room type, and minimum reviews.",
     "input_schema": {"type": "object",
                      "properties": {
                          "city":        {"type": "string",  "description": "City name"},
                          "max_price":   {"type": "number",  "description": "Max price per night USD"},
                          "room_type":   {"type": "string",  "description": "Entire home/apt, Private room, or any"},
                          "min_reviews": {"type": "integer", "description": "Minimum number of reviews"},
                      }, "required": ["city"]}},

    {"name": "build_itinerary",
     "description": "Generate a low-crowd itinerary using crowd score and weather context.",
     "input_schema": {"type": "object",
                      "properties": {
                          "destination":     {"type": "string"},
                          "checkin_date":    {"type": "string", "description": "YYYY-MM-DD"},
                          "checkout_date":   {"type": "string", "description": "YYYY-MM-DD"},
                          "crowd_score":     {"type": "number", "description": "0-100 crowd score"},
                          "weather_summary": {"type": "string"},
                      }, "required": ["destination", "checkin_date", "checkout_date"]}},
]
print(f"{len(TOOLS)} tools defined.")

# =============================================================================
# EcoTravel Agent — Claude (Anthropic)
# =============================================================================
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

Gracefully reject any unrelated request and redirect to travel topics.

At the start of a NEW session (no preferences collected yet), ask for:
1. Approximate nightly budget (USD)
2. Preferred weather: warm / cool / mild / any
3. Maximum drive distance: 15, 25, 50, or 100 miles
4. Crowd tolerance: low / medium / high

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
        self.model        = model
        self.memory       = SessionMemory()
        self._client      = _anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self.tool_calls   = 0
        self.total_tokens = 0

    def _in_scope(self, msg: str) -> bool:
        return any(t in msg.lower() for t in IN_SCOPE)

    def chat(self, user_message: str, verbose: bool = False) -> str:
        if not self._in_scope(user_message):
            return ("I specialize in travel accommodation and destination planning — "
                    "finding hotels, comparing crowd levels, checking weather, and building "
                    "low-crowd itineraries. What destination are you considering?")

        msgs       = self.memory.get_history() + [{"role": "user", "content": user_message}]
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
                            print(f"  [tool] {block.name}({json.dumps(block.input, default=str)[:100]})")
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

# =============================================================================
# Quick Tool Verification (no API key needed)
# =============================================================================
print("\n--- Tool Verification ---")
r1 = _get_crowd_score({"country": "US", "arrival_month": "August", "location": "sedona"})
print(f"get_crowd_score  score={r1['crowd_score']}  source={r1['source']}  events={r1['significant_events']}")

r2 = _get_weather({"city": "Sedona", "month": "August"})
print(f"get_weather      {r2['temp_f']}F  {r2['description']}  suitability={r2['suitability']}")

r3 = _search_hotels({"location": "Sedona", "arrival_month": "October", "max_price": 300, "country_code": "US"})
print(f"search_hotels    {len(r3['hotels'])} hotels returned")
if r3["hotels"]:
    h = r3["hotels"][0]
    print(f"  Best: {h['name']}  ${h['avg_nightly_rate']}/night  crowd={h['crowd_score']}")

r4 = _search_listings({"city": "Asheville", "max_price": 150, "room_type": "Entire home/apt", "min_reviews": 5})
print(f"search_listings  {len(r4.get('listings', []))} listings returned")
print("All tools verified.\n")

# =============================================================================
# Demo 1 — Full Multi-Turn Conversation
# =============================================================================
if __name__ != "__main__":
    pass  # imported (e.g. by streamlitapp.py) — skip the demo blocks
elif not ANTHROPIC_API_KEY:
    print("Skipping agent demos — ANTHROPIC_API_KEY not set in .env")
else:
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
        print(f"Agent: {reply[:700]}{'...' if len(reply) > 700 else ''}")

    print(f"\nTool calls: {agent.tool_calls}  |  Tokens: {agent.total_tokens:,}")

    # =============================================================================
    # Demo 2 — Static Fixture Demo
    # =============================================================================
    fixture_agent = EcoTravelAgent()
    print("\n" + "=" * 70)
    print("DEMO 2 — Static Fixture Demo (Sedona | Savannah | Asheville)")
    print("=" * 70)

    queries = [
        ("Crowd Check",  "What is the crowd situation in Sedona, AZ this October?"),
        ("Hotel Search", "Find hotels in Savannah, Georgia for March under $200/night."),
        ("Events Alert", "Are there any major events in Asheville, NC in October?"),
    ]

    for label, query in queries:
        print(f"\n[{label}]")
        print(f"User: {query}")
        reply = fixture_agent.chat(query, verbose=True)
        print(f"Agent: {reply[:600]}{'...' if len(reply) > 600 else ''}")

    # =============================================================================
    # Demo 3 — Graceful Rejection
    # =============================================================================
    rejection_agent = EcoTravelAgent()
    print("\n" + "=" * 70)
    print("DEMO 3 — Graceful Rejection")
    print("=" * 70)

    for q in ["What is the best restaurant in Paris?",
              "Help me write a cover letter.",
              "What is 2 + 2?"]:
        print(f"User:  {q}")
        print(f"Agent: {rejection_agent.chat(q)}\n")

    # =============================================================================
    # Demo 4 — Airbnb Listings Search
    # =============================================================================
    listing_agent = EcoTravelAgent()
    print("=" * 70)
    print("DEMO 4 — Airbnb Listings Search")
    print("=" * 70)

    msg = "Show me Airbnb entire homes under $120/night with at least 10 reviews."
    print(f"User: {msg}")
    reply = listing_agent.chat(msg, verbose=True)
    print(f"Agent: {reply[:800]}{'...' if len(reply) > 800 else ''}")
