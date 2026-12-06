# Handoff: RentScope Almaty (ML final project) — state on 4 Dec 2026

Read this first. It summarises a long previous session: what the project is, what exists, what was decided and
why, and what is left to do.

## 1. The project
- **Who:** student at KBTU (Almaty), course "Machine Learning", final exam project. Works on a Mac, in
  `~/Coding/MachineLearning/machine_learning_final_project`, Python venv at `../.venv` (activate with
  `source ../.venv/bin/activate`). Other course work (practices, SIS, a FastAPI + Docker + MLflow + Streamlit
  Titanic project in `../model_fastapi_and_docker`) is in the parent folder and can be used as reference.
- **Title:** *RentScope Almaty: Rental Price Evaluation for Residents and Tourists*. Focus: tourists (daily
  rentals); monthly rentals are the residents' market and the benchmark.
- **What it does:** predicts a fair rent for an Almaty flat (daily ₸/night and monthly ₸/month, one model each),
  gives a verdict for a listing (good deal / fair price / overpriced / suspicious) with reasons, a 0–10 tourist
  rating of the location, comparable listings, and a daily-vs-monthly comparison for owners.
- **Exam requirements (summary of the PDF the professor gave; ask the user for the file if details are needed):**
  report 8–10 pages as PDF with the GitHub link on page 2; presentation; GitHub repo whose notebooks run start to
  finish. Required sections: problem & relevance/impact, novelty, related work, data, preprocessing, models,
  metrics, **system design & architecture and how it would work in production (mandatory)**, system logic
  (predictions → decisions, front-end view), results, visualisations, limitations/conclusions. The professor
  asked for more "depth", especially for tourists (metro, sights, local food…) and suggested Booking.com reviews
  (rejected: no public API, ToS forbid scraping, listings can't be matched — replaced by 2GIS ratings).

## 2. Data
- **Krisha.kz** listings saved on 28 Nov 2026: 250 daily pages → 4,602 listings (4,488 after cleaning), 204
  monthly pages → 3,758 (3,691). Krisha blocks automated requests with a slider bot check (HTTP 468); we decided
  **not** to bypass it. Pages were saved by hand in Safari with a one-click "Save + next" bookmarklet
  (`collect/bookmarklet.txt`), then parsed offline. Raw pages are not in git.
- **Geocoding:** OpenStreetMap Nominatim (`collect/geocode.py`, cache `geocode_cache.json`): 80% house/street
  level. **2GIS** re-geocoded 889 of 913 district-only addresses (1,223 listings) → `data/external/twogis_geocode.json`.
- **OpenStreetMap (Overpass)** in `data/external/osm_*.json`: metro, malls, parks, food, sights, local food
  (only 9 places — OSM is weak on businesses), nightlife, hotels. Landmarks (Zenkov Cathedral, Green Bazaar,
  Arbat, Kok-Tobe, Medeu, airport, Almaty-2 station, Esentai) in `landmarks.json`.
- **2GIS demo API** (key in `.env` as `TWOGIS_API_KEY`, valid until ~4 Jan 2027, **budget mostly spent**: used
  regions 1, categories 4, geocoder 900, places 958, matrix 156 of 1,000 each; demo limits: 10 results/page,
  10×10 distance matrix, 10 requests/minute). Downloaded once and cached (`data/external/2gis_raw/`, not in git):
  - `twogis_grid.csv`: per 1 km cell (342 cells, 319 filled): cafés+restaurants within 1 km, their mean rating
    (10 nearest), Kazakh-cuisine places, hotels + rating.
  - `twogis_travel.csv`: per cell: public transport (bus, trolleybus, metro; no minibuses) to centre / airport /
    station / business centre, car to airport / Medeu / business centre, walk to centre.
    **Rush-hour times are NOT used**: 2GIS returned 8:30 faster than noon in 75% of cells (it most likely ignored
    `start_time`), so `rush_business_min` / `traffic_penalty_min` are excluded on purpose.
  - Do **not** re-run `collect/twogis.py` downloads without need: the budget is one-time.
- **Elevation** (opentopodata SRTM), **PM2.5** (OpenAQ, `src/air_quality.py`, key `OPENAQ_API_KEY` in `.env`),
  **BNS** official Almaty housing prices (`data/external/bns_almaty_housing_prices.*`): official 2025 rent
  5,965 ₸/m²/month vs our Krisha median 6,000 ₸/m² → the sample is representative (use in the report).

## 3. Code (all in the project folder)
- `collect/` — bookmarklet, `collect_pages.py` (moves saved pages, names them by section/page, parses),
  `parse_pages.py`, `geocode.py`, `twogis.py` (2GIS: `plan`, `all`, `places --add-cells N`, `travel-probe`,
  `travel [--lean]`; cached, budget-aware).
- `src/features.py` — cleaning + features → `data/features/{daily,monthly}_2026-11-28.csv`.
- `src/location.py` — open data, location/tourist/2GIS features for any point, **tourist rating**:
  5 parts (sights & centre 25%, food & local cuisine 20%, getting around 25%, hotels & nightlife 15%,
  clean air & nature 15%), each 0–10 = percentile among Almaty listings; reference in
  `data/features/tourist_score_reference.json`. Columns `tourist_rating`, `tr_sights`, `tr_food`,
  `tr_transport`, `tr_buzz`, `tr_nature` (and old `tourist_score` = rating×10).
- `src/utils.py` — feature lists / sets (`FINAL_FEATURES = "card + location + PM2.5 + tourist + 2GIS"`), building-
  grouped train/test split, preprocessing, metrics. Used by the notebooks.
- `src/train.py` — final tuned XGBoost per market (params from `data/results/<market>/best_params.json`, found in
  notebook 03), out-of-fold verdict thresholds, `models/<market>/{model.joblib, meta.json, listings.csv}`,
  `data/results/tourist_ablation.csv`.
- `src/predict.py` — engine: fair price, range, verdict, reasons (XGBoost pred_contribs grouped into readable
  reasons), area facts, tourist rating, comparables, other-market comparison, owner calculator.
- `api/main.py` — FastAPI: `/`, `/model-info`, `/evaluate` (address via 2GIS geocoder → Nominatim fallback),
  `/evaluate-link` (listing in the dataset), `/owner`, `/listings`.
- `app/app.py` — Streamlit: Explore the map (pydeck, click a dot → listing card, filters, "best stays for
  tourists"), Check a listing, Owner: daily or monthly, How it works.
- `docker/Dockerfile.api` (trains the models inside the image), `docker/Dockerfile.app`, `docker-compose.yml`,
  `run.py` (local, no docker), `requirements*.txt`.
- `notebooks/01_eda`, `02_preprocessing`, `03_models` — written before the tourist/2GIS features; need re-running.
- `REPORT.md` — an older results write-up + honest self-evaluation (useful source for the final report).

Run order: `python src/features.py` → `python src/train.py` → `python run.py` (or `docker compose up --build`)
→ app http://localhost:8501, API docs http://localhost:8000/docs.

## 4. Results so far
- Test MAPE on held-out buildings (tuned XGBoost): **daily ≈ 13.9%, monthly ≈ 15.6%** (baseline "district median"
  ~26% / 36%; linear regression ~15% / 17%). 10 models compared and 5 tuned in notebook 03.
- Feature ablation (`data/results/tourist_ablation.csv`): card+location+PM2.5 13.79 / 15.51; + OSM tourist
  13.83 / 15.56; + OSM + 2GIS 13.88 / 15.59 → **no accuracy gain** (differences ~0.1 pp, fold std ~0.5 pp).
  Interpretation: neighbourhood amenities are already "priced in" through location (coordinates, district,
  distance to centre). Their value is explanation, the tourist rating and better geocoding, not accuracy.
- PM2.5 is priced in but cannot be separated from elevation (r ≈ −0.9); one month of rent ≈ 13–20 nights of
  daily rent by district; nightly price per m² rises with the tourist rating (Spearman 0.23).
- Tourist rating by district (median): Medeu 7.5, Almaly 7.3, Bostandyk 5.2 … Alatau 2.4.

## 5. State and what is next
- Everything above is written; features and models were rebuilt with the tourist rating (4 Dec, 07:20 UTC).
- **The app has never been opened visually.** It was only executed against stand-ins for Streamlit/pydeck (no
  errors). First task: run it, look at it, fix what is broken (map background, click selection, layout).
- Git: last commit `b24a29f`; all the work above is **uncommitted**. Commit only when the user asks.
  `.env`, raw pages, `data/external/2gis_raw/`, `models/` are git-ignored.

To-do, in order:
1. Run the app (`python run.py` and/or `docker compose up --build`) and fix issues.
2. Re-run notebooks 01–03 top to bottom with the new features (exam: notebooks must run start to finish); add the
   tourist/2GIS ablation and the tourist-rating analysis to notebook 03 (or a 04 notebook).
3. Bootstrap 95% confidence intervals for the test MAPE (to state "no significant difference" properly).
4. Charts for report/slides: price map, model comparison, ablation, SHAP, verdict counts, BNS validation,
   daily vs monthly (tourist premium), tourist rating map, errors by rooms.
5. Architecture diagram + production description (weekly refresh, retraining, model versions; MLflow optional).
6. Related work (check references before citing: KBTU 2025 "Forecast of Housing Prices in Almaty Using ML",
   National Bank of Kazakhstan 2026 working paper on Krisha listings, NYC Airbnb pricing work).
7. Report (8–10 pages PDF, GitHub link on page 2) and presentation.
8. Optional: weekly re-saves of 30–50 pages to test whether "good deals" disappear faster (main weakness).

## 6. How to work with this user
- Explain plainly and briefly; the user runs commands themselves on the Mac (the assistant's shell may not have
  internet). Give exact commands, one step at a time, and check outputs.
- Don't automate Krisha downloads past the bot check. Don't spend 2GIS budget without asking.
- Proposal docs made earlier (claude.ai): project idea https://claude.ai/artifact/MNjmXMaPVt2wBeQ59kcTc8 ,
  older proposal https://claude.ai/artifact/PmnY5xQK9qqGtYkMbNgiF6 .
