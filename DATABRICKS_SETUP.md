# EcoTravel Agent — Databricks Setup Guide

## Project Structure

All agent code is **self-contained inside each notebook** — no `src/` imports needed.

```
DataBricks EcoTraveler/
├── 01_data_pipeline.ipynb      ← Run first:  EDA + ingest CSVs → Delta tables
├── 02_agent_definition.ipynb   ← Run second: Agent demos (Claude + APIs + fixtures)
├── 03_traces_evaluation.ipynb  ← Run third:  5 MLflow traces + ROI + Claude vs Gemini
└── DATABRICKS_SETUP.md
```

## APIs Used

| API | Purpose | Key Name |
|---|---|---|
| Anthropic (Claude) | LLM brain — ReAct agent loop | `ANTHROPIC_API_KEY` |
| TripAdvisor Content API | Live hotel names & ratings | `TRIPADVISOR_API_KEY` |
| OpenWeatherMap | Live current weather | `OWM_API_KEY` |
| Google Gemini | LLM comparison in Notebook 03 | `GOOGLE_API_KEY` |
| Amadeus | Hotel pricing — **fixture data** (registration paused) | embedded in notebook |

## Step 1 — Upload the 3 Notebooks to Databricks

Since Databricks Free Edition does not have Git/Repos integration, upload each `.ipynb`
file manually:

1. In Databricks, go to **Workspace → Shared → EcoTraveler_Group3**
2. Click **⋯ (three dots) → Import**
3. Upload `01_data_pipeline.ipynb`, `02_agent_definition.ipynb`, `03_traces_evaluation.ipynb` one at a time

## Step 2 — Upload Datasets to DBFS

In Databricks: **Data → Add Data → Upload File** (or drag & drop):

| File | Upload to DBFS path | Download from |
|---|---|---|
| `hotel_bookings.csv` | `dbfs:/FileStore/eco_travel/raw/hotel_bookings.csv` | [Kaggle — Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) |
| `airbnb_listings.csv` | `dbfs:/FileStore/eco_travel/raw/airbnb_listings.csv` | [Inside Airbnb](https://insideairbnb.com/get-the-data/) or [Maven Analytics](https://mavenanalytics.io/data-playground) |
| `weather_normals.csv` | `dbfs:/FileStore/eco_travel/raw/weather_normals.csv` | [NOAA Climatic Normals — Kaggle](https://www.kaggle.com/datasets/noaa/noaa-u-s-climatic-normals) |

## Step 3 — Fill in API Keys

In **each notebook**, find the Setup cell and paste your keys:

```python
ANTHROPIC_API_KEY   = "sk-ant-..."
TRIPADVISOR_API_KEY = "..."
OWM_API_KEY         = "..."
GOOGLE_API_KEY      = "..."   # Notebook 03 only
```

## Step 4 — Attach a Cluster & Run in Order

1. Open each notebook → **Connect** (top right) → select or create a cluster
2. Run all cells in order: **Run All** or Shift+Enter cell by cell

| Notebook | Purpose | Est. Runtime |
|---|---|---|
| `01_data_pipeline.ipynb` | EDA + write 3 Delta tables | 5–10 min |
| `02_agent_definition.ipynb` | Agent demos + rejection tests | 3–5 min |
| `03_traces_evaluation.ipynb` | 5 traces + LLM judge + ROI | 8–15 min |

## Viewing MLflow Traces

After running Notebook 03:
**Experiments → /eco-travel-agent/traces-evaluation**

Each run logs: latency, tool calls, token usage, LLM judge scores (helpfulness / accuracy / safety), and the full reply as an artifact.

## Static Fixture Demo (Presentation)

The agent has embedded fixture data for **Sedona AZ**, **Savannah GA**, and **Asheville NC**.
Asking about these cities during the demo returns curated hotel names, pricing, events, and
crowd scores — no live API calls required. This demonstrates the full EDA → Delta table →
agent pipeline end-to-end.

## Rubric Checklist

- [x] Data pipeline notebook runs EDA and writes Delta tables from 3 CSV datasets
- [x] Agent includes an LLM (Claude claude-sonnet-4-6 via Anthropic API)
- [x] Agent uses at least 2 external APIs (TripAdvisor + OpenWeatherMap)
- [x] Agent uses static dataset for feedback/demo (Amadeus fixture + events fixture)
- [x] 5 tools implemented (search_hotels, get_crowd_score, get_weather, search_listings, build_itinerary)
- [x] Agent rejects out-of-scope queries gracefully (Demo 3 in Notebook 02)
- [x] Five evaluated traces with MLflow logging (Notebook 03)
- [x] LLM comparison: Claude vs Gemini (Trace 5)
- [x] LLM-as-judge scoring with composite scores
- [x] ROI analysis with cost-per-trace calculation
