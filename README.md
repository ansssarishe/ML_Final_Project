# Almaty rent deal checker — ML final project

Predicts a fair rent for Almaty apartments listed on krisha.kz and says if a listing is a good deal, fair, overpriced or suspicious.
Two markets are modelled separately: daily rent (₸ per night) and monthly rent (₸ per month).
Results and discussion are in `REPORT.md`.

## Folders
- `collect/` getting the listings: Safari bookmarklet, `collect_pages.py`, `parse_pages.py`, `geocode.py`
- `src/` `features.py` (cleaning + location features), `air_quality.py` (OpenAQ PM2.5), `utils.py` (shared by notebooks)
- `notebooks/` `01_eda`, `02_preprocessing`, `03_models`
- `data/raw_pages/` saved html pages (not in git, too big)
- `data/processed/` parsed + geocoded csv
- `data/external/` OpenStreetMap, elevation, OpenAQ and BNS data
- `data/features/` model-ready csv
- `data/results/` scores, tuned parameters, SHAP plot, `deals.csv` with a verdict for every listing

## Run
1. `pip install -r requirements.txt`, put `OPENAQ_API_KEY=...` in `.env`
2. In Safari open krisha.kz rent search (pick «Посуточно» or «Помесячно») and click "Save + next" on every page (`collect/bookmarklet.txt`)
3. `python collect/collect_pages.py` moves the pages into `data/raw_pages/` and parses them
4. `python collect/geocode.py data/processed/daily/listings_2026-11-28.csv data/processed/daily/listings_2026-11-28_geo.csv` (same for monthly, takes ~1 h each)
5. `python src/air_quality.py`, then `python src/features.py`
6. Run the notebooks in order
