> **Older working notes** (numbers from the first run, before the tourist / 2GIS features). The final report with
> the current results is `report/report.pdf`; the notebooks are the source of truth.

# Is this Almaty listing worth it? — results report

ML final project. Snapshot of krisha.kz rent listings for Almaty on **28 November 2026**.
Everything below comes from `notebooks/01_eda`, `02_preprocessing` and `03_models`; numbers are on data the model did not see unless said otherwise.

---

## 1. What was done

| step | what | where |
|---|---|---|
| data collection | every Almaty rent listing on krisha.kz saved page by page from Safari (250 daily pages, 203 monthly pages). A direct scraper was blocked by Krisha's bot check (HTTP 468), so pages were saved by hand with a "Save + next" bookmarklet, no bot-check bypass | `collect/` |
| parsing | 4,602 daily + 3,758 monthly listing cards → rooms, area, floor, price, district, address, seller type, photos, 15 keyword flags from the description | `collect/parse_pages.py` |
| geocoding | OpenStreetMap Nominatim, 1 request/s: 80% (daily) / 69% (monthly) matched to the building, the rest to the street or district | `collect/geocode.py` |
| location features | distance to centre, metro, mall, park; cafés within 500 m (OpenStreetMap); elevation (SRTM 30 m) | `src/features.py` |
| air quality | yearly PM2.5 from 158 OpenAQ stations (AirGradient, Clarity, AirNow), 2024–2026, faulty sensors removed, interpolated to each flat from the 5 nearest stations | `src/air_quality.py` |
| cleaning | removed empty cards, rooms-in-a-flat / dorms, odd areas, repeat posts → **4,488 daily, 3,691 monthly**; extreme prices (1st/99th pct of ₸/m²) kept for scoring but not for training | `src/features.py` |
| EDA | distributions, missing values, outliers, price drivers, maps, air quality vs elevation, daily vs monthly | `notebooks/01_eda` |
| preprocessing experiments | random vs building split, 3 imputations, 4 scalers, 2 encodings, log-transform of skewed features | `notebooks/02_preprocessing` |
| models | 10 models, randomized-search tuning of 5, held-out test, feature ablation, SHAP, error analysis, deal verdicts | `notebooks/03_models` |

**Evaluation setup.** Target = log(price). 20% of *buildings* held out as the test set; model selection and tuning use 5-fold GroupKFold by building on the other 80%. A building never appears in both training and evaluation (some buildings have up to 92 listings).

---

## 2. Results

### 2.1 Preprocessing (CV MAPE %, lower is better)

| experiment | finding |
|---|---|
| random KFold vs GroupKFold | random split looks 0.4–0.6 pp better (13.9 vs 14.5 daily, 16.5 vs 16.9 monthly), but only because flats in one building leak between folds → GroupKFold used |
| imputation | median, median + indicator, KNN all within 0.5 pp → median + missing indicator |
| scaling | MinMax worst (KNN monthly 28.0), RobustScaler best for KNN / SVR (KNN 19.8, SVR 17.8) |
| encoding | one-hot ≥ target encoding (only 9 districts) |
| log1p of skewed features | helps Ridge, KNN, SVR (e.g. Ridge monthly 18.5 → 18.0) |
| all chosen steps together vs plain | KNN −1.6 / −3.4 pp, SVR −0.8 / −1.4 pp, Ridge −0.1 / −0.5 pp (daily / monthly) |

### 2.2 Ten models, default settings (5-fold CV on training buildings)

| model | daily MAPE % | daily R² (log) | monthly MAPE % | monthly R² (log) |
|---|---|---|---|---|
| Dummy (median) | 24.4 | −0.04 | 37.7 | −0.04 |
| Linear Regression | 15.8 | 0.66 | 18.0 | 0.81 |
| Ridge | 15.8 | 0.66 | 18.0 | 0.81 |
| Lasso | 15.9 | 0.66 | 18.0 | 0.81 |
| KNN | 17.0 | 0.58 | 19.5 | 0.76 |
| SVR (RBF) | 14.6 | 0.70 | 17.1 | 0.82 |
| Decision Tree | 19.0 | 0.52 | 22.0 | 0.73 |
| Random Forest | 14.5 | 0.71 | 17.0 | 0.83 |
| HistGradientBoosting | **14.2** | 0.72 | **16.4** | 0.84 |
| XGBoost | 15.3 | 0.68 | 17.3 | 0.82 |

### 2.3 Hyperparameter tuning (RandomizedSearchCV, 20–40 candidates, same grouped folds)

| model | daily default → tuned | monthly default → tuned |
|---|---|---|
| Ridge | 15.83 → 15.78 | 17.98 → 17.90 |
| KNN | 16.96 → 16.30 | 19.49 → 19.21 |
| SVR | 14.62 → 14.62 | 17.10 → 16.26 |
| Random Forest | 14.45 → 14.32 | 17.04 → 16.56 |
| XGBoost | 15.30 → **14.07** | 17.34 → **15.77** |

Tuned XGBoost: learning rate ≈ 0.02, 1,000–1,200 trees, depth 4–6, row/column subsampling. Parameters are in `data/results/<group>/best_params.json`.

### 2.4 Final test (held-out buildings: 1,003 daily listings in 459 buildings, 680 monthly in 532)

| model | daily MAPE % | daily MAE ₸ | daily R² | monthly MAPE % | monthly MAE ₸ | monthly R² |
|---|---|---|---|---|---|---|
| Dummy (median) | 25.7 | 6,525 | −0.08 | 35.6 | 145,832 | −0.02 |
| Linear Regression | 15.1 | 3,698 | 0.72 | 16.8 | 76,629 | 0.79 |
| Ridge (tuned) | 15.1 | 3,697 | 0.72 | 16.7 | 76,209 | 0.80 |
| KNN (tuned) | 16.8 | 4,197 | 0.61 | 17.6 | 75,360 | 0.77 |
| SVR (tuned) | 14.7 | 3,579 | 0.73 | 15.8 | 70,922 | 0.82 |
| Random Forest (tuned) | 14.2 | 3,428 | 0.75 | 16.0 | 72,132 | 0.81 |
| **XGBoost (tuned)** | **13.8** | **3,300** | **0.77** | **15.7** | **68,051** | **0.83** |

Median absolute error of the best model: **≈ 2,050 ₸ per night** and **≈ 32,000 ₸ per month**. 47% (daily) and 45% (monthly) of listings are predicted within ±10%.

### 2.5 Feature ablation (tuned XGBoost, CV MAPE %, ± = fold std)

| features | daily | monthly |
|---|---|---|
| card only | 15.42 ± 0.40 | 16.96 ± 0.86 |
| card + location | 14.09 ± 0.51 | 15.73 ± 0.69 |
| card + location + PM2.5 | 14.07 ± 0.52 | 15.77 ± 0.76 |
| card + location − elevation + PM2.5 | 14.05 ± 0.48 | 15.74 ± 0.62 |
| card + location + winter PM2.5 | 14.06 ± 0.53 | 15.74 ± 0.80 |

Paired test (5 seeds × 5 folds) with vs without PM2.5: daily p = 0.78; monthly p = 0.048 but the difference is 0.06% of log-MAE, MAPE goes the other way and the pairs are not independent → **no real effect**.

### 2.6 What drives the price (mean |SHAP| on the test set)

- daily: area 10%, rooms 9%, building height 3.5%, photos 3%, Bostandyk 2.5%, distance to centre 2.3%, elevation 2%
- monthly: area 24%, distance to centre 7%, Bostandyk 6%, rooms 6%, building height 3%, photos 3%, residential complex 2%

### 2.7 Errors

- 1–2 rooms: 13–14% MAPE; 3 rooms ≈ 20%; 4+ rooms 24% (daily) and 31% (monthly)
- monthly: Medeu 21% and "unknown district" 28%; Alatau, Almaly, Auezov, Turksib 11–13%
- listings geocoded only to the district are *not* worse (12.7% / 15.2%) — the missing indicator + district covers it

### 2.8 Deal verdicts (`data/results/<group>/deals.csv`)

Thresholds come from the model's own out-of-fold residuals (2.5th / 20th / 80th percentile), not a fixed ±10%:

| | suspicious | good deal | fair | overpriced |
|---|---|---|---|---|
| daily | < −30% vs fair price | −30% … −13% | −13% … +14% | > +14% |
| monthly | < −33% | −33% … −14% | −14% … +15% | > +15% |
| daily count | 133 | 787 | 2,647 | 921 |
| monthly count | 125 | 636 | 2,170 | 760 |

The top of the suspicious list is clearly broken data (a "10-room, 100 m²" flat for 3,000 ₸/night) or likely scams/typos; below that are listings worth checking by hand.

---

## 3. Conclusions

1. A fair rent can be predicted to about **14% (daily) and 16% (monthly)** typical error from what a Krisha search card shows plus open location data. That is half the error of a "district median" guess, and about 1.3 pp better than linear regression.
2. **Tuned gradient boosting wins**, but the margin over SVR, Random Forest and even linear regression is small (0.5–1.3 pp). Most of the structure is log-linear: size × location.
3. **Location matters a lot for monthly rent, much less for daily rent.** A nightly flat is priced mostly by size / guests; a long-term flat by where it is.
4. **Clean air is priced in, but cannot be separated from elevation.** Cleaner areas are more expensive (Spearman −0.35 for monthly), PM2.5 and elevation have r ≈ −0.9, and the model is equally good with either one. Yearly vs winter PM2.5 makes no difference (station ranking r = 0.96).
5. **Honest evaluation changes the numbers.** Splitting by building instead of randomly costs ~0.5 pp; without it the model would look better than it is for a new listing.
6. Monthly rent costs **13–20 nights** of daily rent in the same district (20 in Bostandyk / Medeu, 13–15 in Zhetysu / Turksib / Nauryzbay).

---

## 4. Honest evaluation of the project

### Topic
Practical and local, which is its main strength: anyone renting in Almaty has the "is this price fair?" question, and the project answers it with real, current data the author collected. The general topic (predicting housing prices) is one of the most common ML student projects — the Kaggle "House Prices" competition is the classic example — so the topic itself does not stand out; the local data and the deal-checker angle are what make it different.

### Novelty — moderate for a course project, low for research
New compared with a typical student project:
- self-collected, current data for **two markets** (daily and monthly rent), not a ready Kaggle CSV
- open-data enrichment, including **air quality from 158 low-cost sensors**, cleaned and normalised across years
- **building-grouped evaluation**, with an experiment that shows why it matters
- verdict thresholds **calibrated on the model's own error** instead of a fixed ±10%
- an honest **negative result** (PM2.5 adds nothing beyond elevation)

Not new: the method (hedonic price regression with gradient boosting + SHAP) is standard. Almaty housing prices have already been modelled with similar ML methods (for example a 2025 KBTU paper on sale prices and a 2026 National Bank of Kazakhstan working paper on Krisha listings; check these references before citing them). This project differs mostly by being about **rent** (and daily rent), by the air-quality question and by the deal checker, not by new methods.

### Depth — good breadth, the weak point is validation
Strong:
- complete pipeline from raw pages to verdicts, reproducible and in git
- a separate preprocessing study (5 experiments) and 10 models, 5 tuned, one untouched test set
- ablation with fold spread and a paired test instead of a single number
- SHAP and error analysis that say where the model fails (large and luxury flats)

Weak (in order of importance):
1. **The "good deal" claim is not validated.** A listing 20% below the model may be a bargain, or it may be a worse flat in ways the card does not show (old renovation, bad photos, noisy street). With one snapshot this cannot be told apart. The original plan — save the same pages weekly and test whether "good deals" disappear faster — is the single most valuable addition.
2. **Asking prices, not paid prices.** Both the target and the "fair price" are what landlords ask.
3. **Limited quality information.** Only the search card is used: no listing-page details (amenities, guests, year built, exact coordinates), no photos, and the description only through 15 keyword flags. Unexplained quality is probably the largest part of the remaining 14–16% error.
4. **Air-quality question is inconclusive by design.** PM2.5 and elevation carry the same information in Almaty, PM2.5 comes from uncalibrated low-cost sensors interpolated from 5 stations, and the data are cross-sectional, so no causal claim is possible.
5. **Statistics are light.** One train/test split and no confidence intervals on the test scores; the paired test reuses folds. A bootstrap over test buildings would give proper intervals.
6. Small things: HistGradientBoosting was not tuned; 16–24% of listings are only located to the district; large flats (4+ rooms) are poorly predicted (24–31%); data collection by saving pages may conflict with Krisha's terms — it respects the bot check, but it is worth one sentence in the defence.

### Is it good enough?
**For a university ML final project: yes, above the usual level.** Real data the author collected, a careful evaluation that avoids leakage, many models with tuning, and conclusions that admit what did not work.
**As research: not yet.** It needs the time dimension (point 1) or a stronger new question to say something new.

### What would improve it most (cheapest first)
1. Bootstrap 95% intervals for the test MAPE (an hour of work).
2. TF-IDF of the description text as features: cheap, and probably captures renovation / quality.
3. 3–4 weekly re-saves of 2–3 districts and a survival comparison of "good deal" vs "overpriced" listings: this validates the main claim.
4. Listing-page details for a few hundred flats (card model vs card + details) to measure how much the card misses.
5. A small Streamlit app (as in `model_fastapi_and_docker`) that takes a listing and shows the verdict with its SHAP reasons, for the demo.

---

## 5. Files

```
machine_learning_final_project/
├── README.md, REPORT.md, requirements.txt, .env (not in git)
├── collect/            bookmarklet.txt, collect_pages.py, parse_pages.py, geocode.py
├── src/                features.py, air_quality.py, utils.py
├── notebooks/          01_eda.ipynb, 02_preprocessing.ipynb, 03_models.ipynb
└── data/
    ├── raw_pages/      saved html (not in git)
    ├── processed/      daily/, monthly/  parsed + geocoded csv
    ├── external/       OpenStreetMap, elevation, OpenAQ, BNS tables
    ├── features/       daily_2026-11-28.csv, monthly_2026-11-28.csv
    └── results/        cv_default_models.csv, test_scores.csv, ablation.csv, shap_importance.png,
                        daily/ and monthly/: best_params.json, verdict_thresholds.json, deals.csv
```
