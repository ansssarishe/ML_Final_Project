# RentScope Almaty

Final project for the Machine Learning course, KBTU, 2026.
Ansar Anastassov, Ali Kozhakhmetov.

The project predicts a fair rental price for a flat in Almaty from its listing on Krisha.kz and says if the asking price is a good deal, fair, overpriced or suspicious. There are two models: daily rent (₸ per night) and monthly rent (₸ per month). For tourists it also rates the location from 0 to 10.

- Report: `report/report.pdf`
- Slides: `report/RentScope_Almaty.pptx`

## Results

Test set: 20% of buildings, the model has not seen them.

| | Daily rent | Monthly rent |
|---|---|---|
| Listings after cleaning | 4,488 | 3,691 |
| MAPE of the median price (Dummy) | 25.7% | 35.6% |
| MAPE of the final XGBoost | 13.2% | 15.0% |
| Median error | 1,900 ₸ | 32,000 ₸ |
| R² (log price) | 0.79 | 0.84 |

## How to run

With Docker:
```
docker compose up --build
```

The API image trains the models while it is built. The library versions there can be newer, so the numbers can differ a little from the report (13.3% and 14.8%).

Without Docker (Python 3.12 or newer):
```
pip install -r requirements.txt
python run.py
```

`run.py` starts MLflow, the API and the app. If there are no saved models, it trains them first (about a minute).

- app: http://localhost:8501
- API: http://localhost:8000/docs
- MLflow: http://localhost:5050 (only without Docker)

The app can search addresses with 2GIS if `.env` has `TWOGIS_API_KEY=...`. Without the key it uses OpenStreetMap.

## Files

- `main.py` API (FastAPI), `app.py` web app (Streamlit), `train.py` trains the final models, `run.py` starts everything
- `notebooks/` the research, run them in order
  - `01_eda` data and charts
  - `02_preprocessing` split, missing values, scaling, encoding
  - `03_models` comparison of the models, tuning, SHAP (takes about 20 minutes)
  - `04_tourist_and_uncertainty` tourist features, confidence intervals, tourist rating
  - `05_text_features` text of the description as a feature
- `src/` functions for the notebooks, training and API
- `collect/` scripts that were used to collect the data
- `data/` listings, open data, features and results
- `report/` report, slides and their charts

## How the data was made

The results of these steps are already in `data/`, so it is not needed to run them again.

1. The pages of Krisha.kz were opened in Safari and saved by hand with a bookmarklet (`collect/bookmarklet.txt`), because the website checks for bots. The pages are not in git (300 MB).
2. `collect/collect_pages.py` and `collect/parse_pages.py` turn the pages into a table.
3. `collect/geocode.py` finds coordinates with OpenStreetMap, `collect/twogis.py` with 2GIS (it also gets places and travel times).
4. `collect/open_data.py` downloads metro, parks, sights and elevation, `collect/air_quality.py` downloads PM2.5 (needs `OPENAQ_API_KEY`).
5. `python src/features.py` makes the final tables in `data/features/`.

## Training

`python train.py` trains the final models with the parameters from notebook 03 and saves them to `models/`. If MLflow is running, every training is saved there. The new model becomes "champion" if its test MAPE is not worse than the current one by more than 0.5. The API uses the champion, and `POST /reload` loads a new one without a restart.

`python report/figures.py` and `python report/architecture.py` make the charts for the report, `sh report/build.sh` builds the PDF (needs xelatex).
