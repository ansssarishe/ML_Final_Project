---
title: "RentScope Almaty: Rental Price Evaluation for Residents and Tourists"
subtitle: "Machine Learning — final project report"
author: "KBTU, Machine Learning course"
date: "December 2026"
---

\thispagestyle{empty}

\begin{center}
\vspace*{2cm}
{\Huge\bfseries RentScope Almaty\par}
\vspace{0.4cm}
{\Large Rental price evaluation for residents and tourists\par}
\vspace{1.2cm}
{\large Machine Learning — final project report\par}
\vspace{0.3cm}
{\large Kazakh-British Technical University\par}
\vspace{0.3cm}
{\large December 2026\par}
\vspace{1.5cm}
\includegraphics[width=0.85\textwidth]{../data/results/figures/price_map.png}
\end{center}

\newpage

**Code, notebooks and data:** <https://github.com/ansssarishe/ML_Final_Project>

*How to run:* `docker compose up --build` → app at `localhost:8501`, API at `localhost:8000/docs`
(or `python run.py` without Docker, which also starts MLflow on `localhost:5050`). The notebooks
`01_eda` → `05_text_features` run from start to finish.

# 1. Problem and why it matters

Almaty is the biggest city in Kazakhstan and gets more and more visitors every year. Anyone who rents a
flat here — a tourist for a few nights, a student or a newcomer for a year — has the same question:
**is this price fair?** Krisha.kz, the main listing site, shows thousands of offers, but no price
estimate for rent, and prices of similar flats differ a lot.

RentScope answers this question for a specific listing. From what the listing card shows (rooms, area,
floor, district, address, …) and open data about the location, it predicts a **fair price** and gives a
**verdict**: *good deal*, *fair price*, *overpriced* or *suspicious* (too cheap to be true), with the reasons.
Two markets are modelled separately, because they behave differently:

- **daily rent** (₸ per night) — tourists and business visitors; the main focus of the project,
- **monthly rent** (₸ per month) — residents; also used as a benchmark.

For tourists the app also gives a **0–10 tourist rating** of the location (sights, food, transport,
hotels and nightlife, clean air). For owners it compares renting the same flat by the night or by the month.

**Impact.** A visitor can avoid overpaying or a too-good-to-be-true scam; a newcomer can see which
districts fit the budget; an owner can set a price. The project also answers two research questions:
(1) do tourist amenities (sights, cafés, hotels, transport) improve price prediction beyond plain location?
(2) do people pay for clean air in Almaty, one of the most polluted cities in the region?

# 2. Novelty and related work

House price prediction is a classic ML task, so the method itself (gradient boosting on a hedonic
model, explained with SHAP) is not new. What is new in this project:

- **own, current data for rent** (daily and monthly) in Almaty, collected by hand from Krisha.kz, not a
  ready Kaggle file; earlier local work is about **sale** prices;
- **tourist-oriented location features** from OpenStreetMap and the 2GIS API (sights, Kazakh-cuisine
  places, café and hotel ratings, public-transport travel times) and a tourist rating built from them;
- **air quality** from 158 low-cost PM2.5 sensors (OpenAQ) interpolated to every flat;
- the **listing text** as a feature (TF-IDF + Ridge, stacked into XGBoost without leakage), which turned out to
  be the one addition that clearly improves the model;
- **evaluation by building** (no flat from a test building is seen in training) and **bootstrap
  confidence intervals** for every comparison;
- **verdict thresholds calibrated on the model's own error**, instead of a fixed ±10%;
- a working **app** (FastAPI + Streamlit + Docker) with model versioning in MLflow.

**Related work.** Rakhimzhanov and Caiko (2025) forecast Almaty apartment *sale* prices with linear
models, Random Forest and ensembles and found ensembles best; they name geospatial features as future
work, which is what this project adds. Aitken (2026, National Bank of Kazakhstan working paper) uses
a hedonic regression on Krisha.kz sale listings and finds strong effects of building quality and
location. For short-term rentals, Rezazadeh Kalehbasti et al. (2019) predict New York Airbnb prices
with gradient boosting and SVR on ~50,000 listings, using amenities and review sentiment that Krisha
cards do not have; this is why RentScope uses neighbourhood data instead. Methods: hedonic pricing
(Rosen, 1974), XGBoost (Chen and Guestrin, 2016), SHAP (Lundberg and Lee, 2017), bootstrap
(Efron and Tibshirani, 1993).

The professor suggested Booking.com reviews. They were not used: there is no public API, the terms
forbid scraping, and Krisha listings cannot be matched to Booking properties. 2GIS ratings of cafés
and hotels around each flat are used instead.

# 3. Data

| source | what | size |
|---|---|---|
| Krisha.kz | every Almaty rent listing on 28 Nov 2026, saved page by page | 250 daily + 204 monthly pages → 4,602 + 3,758 cards |
| OSM Nominatim + 2GIS | geocoding of addresses | 96% (daily) / 94% (monthly) to the street or house |
| OpenStreetMap | metro, malls, parks, cafés, sights, nightlife, hotels, landmarks | 8 layers |
| 2GIS API | cafés / Kazakh cuisine / hotels + ratings, travel times (transit, car, walk) | 1 km grid, 342 cells |
| SRTM, OpenAQ | elevation; yearly PM2.5 from 158 sensors (2024–2026) | — |
| BNS (official statistics) | average Almaty rent per m² by year | 2001–2025 |

**Collection.** Krisha blocks automated downloads with a slider bot check. I did **not** try to bypass
it: pages were saved by hand in Safari with a small "Save + next" bookmarklet and parsed offline
(`collect/`). Each card gives rooms, area, floor / total floors, price, district, address, seller type,
number of photos and the description, from which 15 keyword flags are taken (furnished, new
renovation, residential complex, deposit, …).

**Cleaning.** Empty cards, rooms in shared flats, impossible areas (< 8 or > 500 m²) and repeated posts
of the same flat were removed → **4,488 daily and 3,691 monthly listings** in about 2,300 and 2,700
buildings. Listings with extreme price per m² (outside the 1st–99th percentile, mostly typos) are kept for
the deal checker but not used for training.

**Is the sample representative?** The median monthly rent in the sample is 6,000 ₸/m², and the official
BNS average for Almaty in 2025 is 5,965 ₸/m² (Figure 1).

![Check against official statistics: the sample's median monthly rent per m² is at the official level.](../data/results/figures/bns_validation.png){width=58%}

**EDA highlights** (`notebooks/01_eda`): prices are very right-skewed (skew 4.7 and 7.7), log(price) is
almost symmetric → the models predict **log(price)**. Price per m² is highest in the south-east (Medeu,
Bostandyk) and in the centre (title page map). Many listings share a building (up to 92 in one
apart-hotel), so **every split is done by building**. PM2.5 differs 6× across the city and is almost the
mirror image of elevation (r ≈ −0.9 at the listings).

# 4. Preprocessing and features

Each choice was tested in `notebooks/02_preprocessing` with simple models and 5-fold GroupKFold by building:

| step | choice | evidence (CV MAPE) |
|---|---|---|
| split | 80/20 by building + GroupKFold(5) | a random split looks 0.6–0.7 pp better only because of leakage |
| target | log(price) | removes skew, errors become relative |
| skewed columns | log1p | Ridge 18.2 → 17.7%, KNN 21.2 → 20.5% (monthly) |
| missing values | median + missing indicator | 3 methods within 0.5 pp; the indicator keeps "not geocoded" |
| scaling | RobustScaler (linear, KNN, SVR only) | MinMax worst (KNN 27.8%), Robust best (19.4%) |
| district | one-hot | as good as target encoding, only 9 values |

The final model uses **59 features** in six groups: listing card (26), location (coordinates, distances to
the centre / metro / mall / park, cafés within 500 m, elevation), air quality (yearly PM2.5), OSM tourist
features (sights, local food, nightlife, hotels, distance to the top sights, Medeu and the airport), 2GIS
features (café and hotel counts and ratings, travel times) and one **text feature**.

**Text feature** (`src/text.py`, `notebooks/05`). The card keeps only 15 keyword flags from the description.
The whole text goes through TF-IDF of character 3–5-grams (robust to Russian word endings and typos) and a Ridge
regression that predicts log(price) from the text alone; its prediction `text_price` is one more input for
XGBoost (stacking). To avoid leakage, `text_price` of a training listing always comes from a text model that did
not see its building (out-of-fold by building, nested inside every CV fold).

**Tourist rating.** Five parts, each 0–10 = the percentile of the spot among all Almaty listings:
sights & centre (25%), food & local cuisine (20%), getting around (25%), hotels & nightlife (15%),
clean air & nature (15%). The rating is shown to the user; it is not a model input.

# 5. Models and metrics

**Metrics.** MAPE (mean absolute % error; the main one, because users think in "% too expensive"),
MAE and median absolute error in ₸, share of listings within ±10%, and R² on log(price).

**Procedure** (`notebooks/03_models`): 10 models with default settings in 5-fold grouped CV, then
`RandomizedSearchCV` on the same folds for the 5 most promising, then **one** evaluation on the 20% held-out
buildings (1,003 daily listings in 459 buildings, 680 monthly in 532). Finally a cluster bootstrap over test
buildings (2,000 resamples) gives 95% confidence intervals (`notebooks/04`).

| model (CV MAPE %, default) | daily | monthly |
|---|---|---|
| Dummy (median) | 24.4 | 37.7 |
| Linear / Ridge / Lasso | 15.7 | 17.7 |
| KNN | 16.7 | 19.0 |
| Decision Tree | 18.4 | 21.3 |
| SVR (RBF) | 14.6 | 16.8 |
| Random Forest | 14.3 | 16.6 |
| HistGradientBoosting | **14.2** | **15.9** |
| XGBoost | 15.2 | 16.5 |

Tuning helped XGBoost the most (−1.3 / −1.2 pp → 13.9% / 15.3% in CV): learning rate 0.04, 863 trees of depth 5,
66% of rows and 47% of columns per tree. KNN (daily) and SVR (monthly) gained 0.7–0.8 pp; Ridge and Random
Forest less than 0.6 pp.

# 6. Results

**Final test on unseen buildings** (95% bootstrap CI in brackets):

| model | daily MAPE % | monthly MAPE % |
|---|---|---|
| Dummy (median) | 25.7 [23.0–28.4] | 35.6 [32.8–38.6] |
| Linear Regression | 15.0 [14.0–16.0] | 16.7 [15.5–18.0] |
| KNN (tuned) | 16.7 [14.9–18.9] | 17.5 [16.2–19.0] |
| SVR (tuned) | 14.9 [13.8–16.0] | **15.5** [14.2–16.9] |
| Random Forest (tuned) | 14.1 [13.2–15.1] | 15.7 [14.4–17.0] |
| **XGBoost (tuned)** | **13.9** [13.0–14.8] | **15.5** [14.3–16.8] |

This comparison uses the card + location + PM2.5 features of notebook 03. Test scores are close to the
CV scores, so the tuning did not overfit the folds. With all features **and the description text**, the final
XGBoost reaches **13.2% (daily) and 15.0% (monthly)**: a typical error of **≈ 1,900 ₸ per night** and
**≈ 32,000 ₸ per month** (median absolute error), R² on log(price) 0.79 and 0.84, and 49% / 46% of
listings predicted within ±10%.

![Test MAPE with 95% bootstrap intervals.](../data/results/figures/model_comparison_ci.png){width=92%}

**Is XGBoost really the best?** A paired bootstrap (both models scored on the same resampled buildings)
shows that XGBoost is significantly better than the baseline, linear models and KNN on both markets
(e.g. +1.2 pp for linear regression, CI +0.6…+1.8 daily). It is **not** significantly better than Random Forest
(daily) or SVR and Random Forest (monthly): those differences are 0.0–0.2 pp with CIs around zero. XGBoost
is kept because it is never worse, is fast, and gives exact per-feature contributions for the "reasons".

**What drives the price** (mean |SHAP| on the test set): for daily rent, rooms (≈10%) and area (≈9%) — a
nightly flat is priced by "how many guests fit"; then distance to the centre, building height, number of
photos and elevation. For monthly rent, area (≈20%), distance to the centre (≈9%), rooms and Bostandyk
district. **Location matters 2–3× more for residents than for tourists.**

![Mean |SHAP|: average effect of each feature on the fair price.](../data/results/shap_importance.png){width=85%}

**Do tourist amenities help?** No. Adding the OSM tourist features, or OSM + 2GIS, changes test MAPE by at most
0.13 pp, and every bootstrap CI of the difference contains 0 (repeated CV agrees). Replacing coordinates
with amenities gives the same accuracy. The amenities are **already priced in through location**; their
value is the explanation and the tourist rating, not accuracy. This is a negative result, but an honest one.

![Feature-set ablation: CV (blue) and test with 95% CI (red).](../data/results/figures/tourist_ablation.png){width=85%}

**Does the description help?** Yes — the only addition that clearly does. In repeated CV it lowers MAPE by
0.5 pp (daily) and 0.9 pp (monthly) and is better in **15 of 15 folds**. On the test buildings: 13.75% → 13.20%
daily (difference CI −0.95…−0.13 pp, significant) and 15.58% → 15.02% monthly (CI −1.07…+0.04, borderline).
The gain is the same for test listings whose text never appears in training, so it is not memorised agency
copy-paste. The words with the largest effect are **names of premium residential complexes** (Esentai
Apartments, Metropole, 4YOU) and *parking, townhouse, spacious*; cheap listings mention *toilet, shower, fridge,
partly furnished*. So the text adds the exact complex and the class of the flat. It helps typical 1–3-room flats,
not the largest ones.

![Test MAPE by flat size with and without the description text.](../data/results/figures/text_by_rooms.png){width=72%}

**Does clean air matter?** Cleaner areas are more expensive, but PM2.5 adds at most 0.1 pp once location
and elevation are in the model, and replacing elevation with PM2.5 gives the same accuracy. In Almaty
"clean air" and "higher up, near the mountains" are almost the same variable, so this data cannot tell
which one people pay for.

**The tourist rating** ranks Medeu (7.5) and Almaly (7.3) highest, Bostandyk 5.2, and Nauryzbay (2.8) and
Alatau (2.4) lowest. It goes with higher prices per m²: from the worst to the best band +18% per night and
+41% per month. One month of long-term rent costs 14 nights of daily rent in low-rated areas and ~17 in
high-rated ones (13–20 by district). The model's errors do not depend on the rating
(Spearman −0.02, p = 0.25), so verdicts are equally fair in the centre and on the outskirts.

![Tourist rating of every listing and the correlation of its five parts.](../data/results/figures/tourist_rating_map.png){width=88%}

**Where the model fails.** Typical 1–2-room flats are predicted within 13–14%, but 3-room flats ≈ 18% and
4+ rooms 22–25%: big flats are rare and their price depends on renovation and view, which the card does
not show. Monthly errors are highest in Medeu (luxury) and for listings with no district.

![Out-of-fold error by number of rooms and by district.](../data/results/figures/errors_by_rooms_district.png){width=78%}

# 7. From prediction to decision

The model predicts log(fair price). The verdict compares the asking price with it,
$r = \log(\text{asking}) - \log(\text{fair})$, using thresholds taken from the distribution of the
model's own **out-of-fold** residuals (every listing is scored by a model that did not see its building):

| verdict | rule | daily | monthly |
|---|---|---|---|
| suspicious | $r$ below the 2.5th percentile | < −29% | < −32% |
| good deal | 2.5th – 20th percentile | −29 … −13% | −32 … −13% |
| fair price | 20th – 80th percentile | −13 … +14% | −13 … +14% |
| overpriced | above the 80th percentile | > +14% | > +14% |

So "good deal" means *cheaper than about 80% of comparable listings after taking into account everything
the model knows*. A first version used fixed ±10% thresholds and called half of all listings good deals or
overpriced just because of model noise. The fair range shown to the user is the same "fair price" band.
The **reasons** come from XGBoost's exact SHAP contributions, grouped into ~18 readable reasons (size, floor, district, metro, sights nearby, travel time to the
centre, furnishing and renovation, …), each with its effect in % and a short fact about the flat.

![The app's "Check a listing" result for a pasted listing: verdict, price bar, reliability note, reasons and area facts.](../docs/app_check.png){width=62%}

**How sure is it?** Next to every verdict the app shows the model's typical error for similar flats, measured
out-of-fold: about 13% for 1–2-room flats, 17–18% for 3 rooms and 21–25% for 4+ rooms, higher in Medeu and
for unknown districts. A verdict for a big luxury flat is labelled a rough estimate instead of being presented
with false precision.

The top of the "suspicious" list is mostly broken data (a "10-room, 100 m²" flat for 3,000 ₸ a night) or
likely scams; below that are listings worth checking by hand.

**Owner calculator.** For an owner the app predicts both the fair nightly and the fair monthly price for
the same flat and computes the break-even occupancy: daily renting pays more only if the flat is booked on
more than `monthly / (nightly × 30)` of the nights (before cleaning and platform costs).

# 8. System design and production

![System architecture. Solid: built and running; dashed: how it would run in production.](../docs/architecture.png){width=86%}

**What is built.**

- `collect/` and `src/features.py`: parse saved pages → geocode → add open-data features → one CSV per market.
- `src/train.py`: trains the tuned XGBoost per market, computes out-of-fold verdict thresholds, saves
  `models/<market>/` and logs everything to **MLflow** (parameters, test and out-of-fold scores, verdict
  shares, the model files). Each model is registered as a new version; it becomes the **champion** (the
  version the API serves) only if its test MAPE is not worse than the current champion's by more than 0.5 pp
  (about the fold-to-fold spread).
- `api/main.py` (FastAPI): `/evaluate` (address → 2GIS / OSM geocoder → features → fair price, range, verdict,
  reasons, tourist rating, comparable listings), `/evaluate-link`, `/parse-listing`, `/owner`, `/listings`, `/model-info` and
  `/reload` (switch to a new champion without restarting).
- `app/app.py` (Streamlit), four tabs: **Explore the map** (every listing coloured by verdict, tourist rating
  or price per m², filters, "best stays for tourists", click a dot → listing card), **Check a listing**
  (paste the whole listing text — `src/paste.py` reads rooms, area, floor, price, address and description with
  regular expressions — or a link or a form → verdict on a price bar, reasons, a reliability note and area
  facts), **Owner: daily or monthly** (break-even occupancy and suggested asking prices), **How it works**.
- `docker-compose.yml`: two containers (API, app). The API image trains the model while it is built, so the
  model always matches the installed library versions.

**How it would work in production** (a realistic plan for a small project, not built):

1. *Weekly data refresh.* Krisha has no API and a bot check, so the pages are re-saved by hand once a week
   (≈ 30 minutes with the bookmarklet), parsed and geocoded (with cache only new addresses need requests).
   2GIS / OSM data change slowly and are refreshed every few months.
2. *Weekly retraining* with `src/train.py`. The new version is logged in MLflow and promoted only if it is
   not worse than the champion; the API picks it up with `/reload`. Old versions stay in the registry, so a
   rollback is one alias change.
3. *Monitoring.* Each week, before retraining, the current champion is scored on the new week's listings
   (MAPE on new data) and the share of each verdict is compared with the expected 2.5 / 17.5 / 60 / 20%.
   A jump in MAPE or in the share of "good deals" means the market moved (e.g. a seasonal change) and the
   model must be retrained.
4. *Hosting.* The two containers fit on one small cloud server; the API answers in well under a second.

# 9. Limitations and conclusions

**Limitations.**

- **The "good deal" claim is not validated.** A listing 20% below the model may be a real bargain or a worse
  flat in ways the card does not show (old renovation, bad view). With one snapshot this cannot be checked;
  weekly re-saves (do "good deals" disappear faster?) would test it.
- **Asking prices, not paid prices**, and only one date (late November, low tourist season).
- **Only the search card and its text** are used: no photos, amenities or exact year built. Unexplained quality
  is probably most of the remaining 13–15% error, and it is why large flats are predicted badly (the text does
  not help them).
- The air-quality question is inconclusive by design (PM2.5 ≈ elevation; low-cost sensors).
- Saving pages from Krisha by hand respects the bot check, but the data cannot be shared in full.

**Conclusions.**

1. A fair rent in Almaty can be predicted with **≈ 13% (daily) and ≈ 15% (monthly)** typical error from the
   listing card, its text and open location data — about half the error of a median guess. On the same features
   tuned XGBoost is 1.2 pp better than linear regression (significant) and tied with Random Forest and SVR.
2. **Size sets the nightly price; location matters much more for monthly rent.**
3. **Tourist amenities and clean air are priced in through location**: they do not improve accuracy, but
   they make the result explainable and give a useful tourist rating. **What the description says does
   improve it** (−0.5 pp), mostly by naming the exact residential complex and the flat's class.
4. Honest evaluation matters: grouping by building, one untouched test set and confidence intervals changed
   several "winners" into ties.
5. The verdicts are calibrated on the model's own error, which makes "good deal" a statement about the top
   20% of the market, not about model noise.

# References

1. Rakhimzhanov, A., Caiko, J. (2025). Forecast of housing prices in Almaty using machine learning algorithms.
   *Journal of Problems in Computer Science and Information Technologies*. DOI 10.26577/jpcsit2025338.
2. Aitken, B. (2026). Determinants of real estate prices in Kazakhstan. National Bank of Kazakhstan, Working Paper 2026-4.
3. Rezazadeh Kalehbasti, P., Nikolenko, L., Rezaei, H. (2019). Airbnb price prediction using machine learning and
   sentiment analysis. arXiv:1907.12665.
4. Rosen, S. (1974). Hedonic prices and implicit markets. *Journal of Political Economy*, 82(1), 34–55.
5. Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *Proc. KDD 2016*.
6. Lundberg, S., Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 2017*.
7. Efron, B., Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
8. Data: Krisha.kz; OpenStreetMap contributors; 2GIS API; OpenAQ; Bureau of National Statistics of Kazakhstan.
