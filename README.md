# Almaty listing deal checker — ML final project

## Data collection workflow
1. In Safari, open a krisha.kz search page and click the "Save + next" button (see `tools/bookmarklet.txt`) once per page.
   - Daily rent: open https://krisha.kz/arenda/kvartiry/almaty/ and pick «Посуточно» first.
   - Monthly rent: https://krisha.kz/arenda/kvartiry/almaty/ (default «Помесячно»).
2. File and parse: `python tools/collect_pages.py` (or `--watch` while you click; `--snapshot YYYY-MM-DD` for another date).
   Each page goes to `data/raw_pages/<daily|monthly|sale>/<date>/` (read from inside the page), and the parser writes
   `data/processed/<daily|monthly|sale>/listings_<date>.csv`.
3. Geocode, for example daily:
   `python parser/geocode.py data/processed/daily/listings_2026-11-28.csv data/processed/daily/listings_2026-11-28_geo.csv`

Repeat for the same districts to track which listings disappear or get price cuts.

## Folders
- `data/raw_pages/monthly/`, `daily/`, `sale/`  saved HTML pages (input), one subfolder per snapshot date
- `data/processed/monthly/`, `daily/`, `sale/`  CSVs produced by the parser/geocoder (column `rent_period`: day / month)
- `parser/`  krisha_parser.py, geocode.py, krisha_pipeline.py (parse + geocode in one step)
- `tools/`   Safari bookmarklet, collect_pages.py

Monthly data from 2026-11-28 (203 pages, 3,758 listings) is kept in the `monthly` folders.

Requirements: `pip install -r requirements.txt`

## Modelling (after geocoding)
1. `python3 model/air_quality.py`  downloads winter PM2.5 from OpenAQ (needs `OPENAQ_API_KEY=...` in `.env`,
   which git ignores) → `data/external/openaq_pm25_winter.csv`
2. `python3 model/build_features.py`  cleans the `_geo.csv` files and adds distance to centre / metro / mall / park,
   cafés within 500 m, elevation (OpenStreetMap + SRTM) and winter PM2.5 → `data/features/`
3. Research notebooks (run in order, from `notebooks/`):
   - `01_eda.ipynb`            dataset overview, missing values, distributions, price drivers, air quality vs elevation
   - `02_preprocessing.ipynb`  experiments: random vs building split, imputation, scaling, encoding, log features
   - `03_modeling.ipynb`       10 models, randomized-search tuning, held-out test, feature ablation (does PM2.5 help?),
                               SHAP, error analysis, calibrated deal verdicts → `data/results/`
4. `python3 model/train.py`  quick first version of the models (kept for reference; the notebooks supersede it)
