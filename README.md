# RentScope Almaty — rental price evaluation for tourists and residents

Predicts a fair rent for Almaty apartments listed on krisha.kz and says if a listing is a good deal, fair, overpriced or suspicious.
Two markets are modelled separately: daily rent (₸ per night) and monthly rent (₸ per month).
Final report: `report/report.pdf` (source `report/report.md`, build with `report/build.sh`).
Slides: `presentation/RentScope_Almaty.pptx` (built by `presentation/make_deck.js`).

## Run the app
```
docker compose up --build
```
- app: http://localhost:8501 (map of deals, check a listing: paste its text, a link or a form → verdict on a
  price bar with reasons and how sure the model is; owner calculator with suggested asking prices)
- api: http://localhost:8000/docs

The api image trains the models while it is built (about a minute), so the model always matches the installed
libraries. Without docker: `pip install -r requirements.txt`, then `python run.py` (starts MLflow, trains if needed,
starts the api and the app).

## MLflow (experiment tracking + model registry)
`python run.py` also starts an MLflow server: http://localhost:5050 (switch to "Model training" at the top left).
- every `python src/train.py` is logged as one run per market: XGBoost settings, test and out-of-fold scores,
  verdict thresholds and shares, the with/without tourist features comparison, and the files the api needs
- the model is registered as `rentscope-daily` / `rentscope-monthly`. A new version gets the alias **champion**
  only if its test MAPE is not worse than the current champion's by more than 0.5 pp (`src/tracking.py`);
  `--promote yes|no` overrides this
- the api serves the champion of each market and falls back to `models/` when MLflow is off;
  `POST /reload` switches to a new champion without restarting. `/` and `/model-info` say which version is served
- data: `mlflow_data/` (sqlite database + artifacts, not in git). The docker setup does not use MLflow: its api
  image trains its own model at build time

```
Krisha pages ─► parse ─► geocode ─► open-data features (OSM, elevation, PM2.5, tourist) ─► src/train.py
                                                                                              │
          Streamlit app ◄── FastAPI  /evaluate  /evaluate-link  /owner  /listings ◄── models/<market>/
```

## Folders
- `collect/` getting the listings: Safari bookmarklet, `collect_pages.py`, `parse_pages.py`, `geocode.py`,
  `twogis.py` (2GIS geocoding + places, optional)
- `src/` `paste.py` (reads a pasted Krisha listing), `features.py` (cleaning + features), `text.py` (description → `text_price` feature, no leakage), `location.py` (open data, location + tourist features, tourist score),
  `air_quality.py` (OpenAQ PM2.5), `utils.py` (shared by notebooks), `train.py` (final models for the api),
  `predict.py` (fair price, verdict, reasons, comparables)
- `api/` FastAPI service, `app/` Streamlit app, `docker/` + `docker-compose.yml`
- `models/` made by `src/train.py` (not in git)
- `notebooks/` `01_eda`, `02_preprocessing`, `03_models`, `04_tourist_and_uncertainty` (tourist features,
  bootstrap 95% confidence intervals, tourist rating), `05_text_features` (the description text as a feature)
- `data/raw_pages/` saved html pages (not in git, too big)
- `data/processed/` parsed + geocoded csv
- `data/external/` OpenStreetMap, elevation, OpenAQ and BNS data
- `data/features/` model-ready csv
- `data/results/` scores, confidence intervals, tuned parameters, SHAP plot, `deals.csv` with a verdict for every
  listing; `figures/` charts for the report (notebook 04 + `python docs/figures.py`)
- `docs/` architecture diagram (`architecture.py`), checked references (`related_work.md`)
- `report/`, `presentation/` the final report and slides

## Run
1. `pip install -r requirements.txt`, put `OPENAQ_API_KEY=...` in `.env`
2. In Safari open krisha.kz rent search (pick «Посуточно» or «Помесячно») and click "Save + next" on every page (`collect/bookmarklet.txt`)
3. `python collect/collect_pages.py` moves the pages into `data/raw_pages/` and parses them
4. `python collect/geocode.py data/processed/daily/listings_2026-11-28.csv data/processed/daily/listings_2026-11-28_geo.csv` (same for monthly, takes ~1 h each)
5. `python src/air_quality.py`
6. optional, 2GIS (needs `TWOGIS_API_KEY=...` in `.env`): `python collect/twogis.py plan`, then
   `python collect/twogis.py all`: re-geocodes listings OSM placed only in the district centre, counts cafés /
   restaurants (+ rating), Kazakh-cuisine places and hotels (+ rating) around every 1 km cell, and gets travel
   times from every cell (public transport to the centre / airport, car to the airport / Medeu, walk to the centre). A demo key allows
   1,000 requests per service; the script plans for that, caches every answer and can be resumed.
   Raw answers stay in `data/external/2gis_raw/` (not in git); only the derived `twogis_grid.csv` and
   `twogis_geocode.json` are used by the project.
7. `python src/features.py`
8. Run the notebooks in order, then `python docs/figures.py` for the remaining report charts
9. `python src/train.py` trains the final models (+ `data/results/tourist_ablation.csv`), then `python run.py`
