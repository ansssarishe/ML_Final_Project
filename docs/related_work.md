# Related work — checked references (4 Dec 2026)

Each entry was found online and the title / venue checked. "Use" = what to say about it in the report.

## Almaty / Kazakhstan housing
1. **Rakhimzhanov, A. (KBTU) & Caiko, J. (Riga Technical University) (2025).** *Forecast of Housing Prices in Almaty
   Using Machine Learning Algorithms.* Journal of Problems in Computer Science and Information Technologies (KazNU),
   DOI 10.26577/jpcsit2025338. https://jpcsit.kaznu.kz/index.php/kaznu/en/article/view/209
   - Supervised ML (linear regression, Lasso, Random Forest, ensembles) on Almaty apartment **sale** prices; concludes
     ensembles work best; names geospatial and time features as future work.
   - Use: closest local work. RentScope differs: **rent** (daily + monthly) instead of sale prices; geospatial /
     tourist features (OSM, 2GIS, PM2.5) — the future work they name; building-grouped evaluation; verdicts.
   - Numbers from the paper: best Random Forest R² 0.9158, XGBoost R² 0.8438. Main features: district, area,
     construction year. Vol. 3, No. 3, p. 79–91. Sale prices, so not directly comparable with our rent.

2. **Bolat A. (Bolat Aitken) (2026).** *Determinants of Real Estate Prices in Kazakhstan.* National Bank of Kazakhstan, Working
   Paper 2026-4. https://nationalbank.kz/file/download/122083 (series: https://ideas.repec.org/s/aob/wpaper.html)
   - **Hedonic regression** (not ML) on krisha.kz **sale** listings; building quality and location have strong effects.
   - 29,727 cleaned Almaty flats. District, position relative to Al-Farabi Avenue and distance to the metro matter.
   - Use: same data source and the classic hedonic view; RentScope is the ML / rent / tourist version of the question.

3. *Machine learning for real estate valuation: Astana, Kazakhstan case.* Zenodo, https://zenodo.org/records/14935802
   - ML on krisha.kz secondary-market sale ads in Astana. Authors not checked — cite only after opening the record.

## Short-term rentals (tourist market)
4. **Rezazadeh Kalehbasti, P., Nikolenko, L., Rezaei, H. (2019).** *Airbnb Price Prediction Using Machine Learning and
   Sentiment Analysis.* arXiv:1907.12665. https://arxiv.org/abs/1907.12665
   - ~50k New York Airbnb listings, 96 features incl. review sentiment; feature selection + gradient boosting / SVR.
   - Best SVR: R² 0.6901, MAE of ln(price) 0.2761, MSE 0.1471.
   - Use: the standard NYC Airbnb reference. Their data have amenities and reviews (Inside Airbnb); Krisha search cards
     do not, which is why RentScope adds neighbourhood amenities from 2GIS / OSM instead.

5. *Predicting Airbnb Rental Prices Using Multiple Feature Modalities* (2021). arXiv:2112.06430.
   https://arxiv.org/abs/2112.06430 — geolocation + temporal + image + text features. Use: photos/text are a known
   way to capture quality the card misses (our main limitation). Check the authors before citing.

## Methods
6. Rosen, S. (1974). Hedonic prices and implicit markets. *Journal of Political Economy* 82(1), 34–55.
7. Chen, T. & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD 2016*.
8. Lundberg, S. & Lee, S.-I. (2017). A unified approach to interpreting model predictions (SHAP). *NeurIPS 2017*.
9. Efron, B. & Tibshirani, R. (1993). *An Introduction to the Bootstrap.* Chapman & Hall (cluster bootstrap for CIs).

## Not used
- Booking.com reviews (suggested by the professor): no public API, the terms forbid scraping, and Krisha listings
  cannot be matched to Booking properties → replaced by 2GIS ratings of cafés / hotels around each flat.
