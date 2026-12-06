# shared stuff for the notebooks: feature lists, loading, train/test split by building, preprocessing, metrics
# kept in one place so all notebooks use exactly the same setup
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

PROJECT = Path(__file__).resolve().parent.parent
SNAPSHOT = "2026-11-28"
SEED = 42
GROUPS = ["daily", "monthly"]
UNIT = {"daily": "₸ per night", "monthly": "₸ per month"}

# ---------------------------------------------------------------- feature sets
CARD_NUM = ["rooms", "area_m2", "floor", "total_floors", "floor_ratio", "is_first_floor", "is_last_floor",
            "is_highrise", "n_photos", "desc_len", "listings_in_building"]
CARD_BOOL = ["is_studio", "is_promoted", "has_label", "kw_furnished", "kw_unfurnished", "kw_new_renovation",
             "kw_new_building", "kw_residential_complex", "kw_brick", "kw_panel", "kw_monolith", "kw_deposit",
             "kw_no_commission", "kw_near_metro", "kw_mountain_view"]
CAT = ["district", "seller_type"]
LOCATION = ["lat", "lon", "dist_center_km", "dist_metro_km", "dist_mall_km", "dist_park_km", "n_food_500m",
            "elevation_m"]
AIR = ["pm25_year"]
# tourist features (src/location.py); tourist_score itself is not a model input, it is a summary for people
# TOURIST comes from OpenStreetMap, TWOGIS from the 2GIS API (collect/twogis.py)
TOURIST = ["n_sights_1km", "n_local_food_1km", "n_nightlife_1km", "n_hotels_1km", "dist_top_sight_km",
           "dist_medeu_km", "dist_airport_km"]
TWOGIS = ["tg_food_1km", "tg_food_rating", "tg_food_reviews", "tg_local_food_1km", "tg_hotels_1km",
          "tg_hotels_rating", "pt_center_min", "pt_airport_min", "pt_station_min", "pt_business_min",
          "car_airport_min", "car_medeu_min", "car_business_min", "walk_center_min"]
# not used: rush_business_min / traffic_penalty_min. 2GIS gave the 8:30 trip as faster than the noon one in 75% of
# cells, so the demo API most likely ignored start_time and used live traffic at request time for both

FEATURE_SETS = {
    "card": CARD_NUM + CARD_BOOL,
    "card + location": CARD_NUM + CARD_BOOL + LOCATION,
    "card + location + PM2.5": CARD_NUM + CARD_BOOL + LOCATION + AIR,
    "card + location − elevation + PM2.5": CARD_NUM + CARD_BOOL + [c for c in LOCATION if c != "elevation_m"] + AIR,
    "card + location + winter PM2.5": CARD_NUM + CARD_BOOL + LOCATION + ["pm25_winter"],
    "card + location + PM2.5 + tourist": CARD_NUM + CARD_BOOL + LOCATION + AIR + TOURIST,
    "card + location + PM2.5 + tourist + 2GIS": CARD_NUM + CARD_BOOL + LOCATION + AIR + TOURIST + TWOGIS,
}
# what the final model (src/train.py, the api) uses; columns that are not in the data are skipped
FINAL_FEATURES = "card + location + PM2.5 + tourist + 2GIS"
ALL_NUM = CARD_NUM + CARD_BOOL + LOCATION + AIR


def load(group, snapshot=SNAPSHOT):
    # cleaned listings with features; adds `building` (the CV group) and makes booleans 0/1
    df = pd.read_csv(PROJECT / "data" / "features" / f"{group}_{snapshot}.csv")
    df["building"] = df["street_address"].fillna("?") + "|" + df["district"].fillna("?")
    for c in CARD_BOOL + ["in_training"]:
        df[c] = df[c].astype(bool)
    df[CAT] = df[CAT].fillna("unknown")
    return df


def train_test(df, test_size=0.2):
    # held-out test set: 20% of *buildings* (never seen during model selection or tuning)
    d = df[df["in_training"]].reset_index(drop=True)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED)
                  .split(d, groups=d["building"]))
    return d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True)


def cv_splits(train, k=5):
    return list(GroupKFold(n_splits=k).split(train, groups=train["building"]))


# right-skewed counts and distances: log1p before scaling helps the linear / distance-based models (notebook 02)
SKEWED = ["area_m2", "dist_center_km", "dist_metro_km", "dist_mall_km", "dist_park_km", "n_food_500m",
          "listings_in_building", "n_photos", "n_sights_1km", "n_local_food_1km", "n_nightlife_1km",
          "n_hotels_1km", "dist_top_sight_km", "tg_food_1km", "tg_food_reviews", "tg_local_food_1km",
          "tg_hotels_1km"]


def preprocessor(numeric, scale=True):
    # chosen in notebook 02
    skewed = [c for c in numeric if c in SKEWED]
    other = [c for c in numeric if c not in SKEWED]
    def steps(log):
        s = [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))] if log else []
        s.append(("impute", SimpleImputer(strategy="median", add_indicator=True)))
        if scale:
            s.append(("scale", RobustScaler()))
        return Pipeline(s)
    return ColumnTransformer([
        ("skewed", steps(True), skewed),
        ("num", steps(False), other),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])


def scores(y_log, pred_log):
    # metrics in tenge (after undoing the log) and R² on the log scale
    price, pred = np.exp(y_log), np.exp(pred_log)
    ape = np.abs(pred - price) / price
    return {"MAE ₸": np.abs(pred - price).mean(),
            "MedAE ₸": np.median(np.abs(pred - price)),
            "MAPE %": 100 * ape.mean(),
            "within 10 %": 100 * (ape <= 0.10).mean(),
            "R² (log)": 1 - ((y_log - pred_log) ** 2).sum() / ((y_log - y_log.mean()) ** 2).sum()}


def oof_predict(model, X, y, splits):
    # out-of-fold predictions: each row is predicted by a model that did not see its building
    from sklearn.base import clone
    pred = np.zeros(len(y))
    for tr, va in splits:
        m = clone(model).fit(X.iloc[tr], y[tr])
        pred[va] = m.predict(X.iloc[va])
    return pred
