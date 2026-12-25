# common things for all notebooks and train.py: feature lists, loading, split by building, preprocessing, metrics
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

PROJECT = Path(__file__).resolve().parent.parent
SNAPSHOT = "2026-11-28"        # the day the listings were saved
SEED = 42
GROUPS = ["daily", "monthly"]
UNIT = {"daily": "₸ per night", "monthly": "₸ per month"}

# features from the listing card
CARD_NUM = ["rooms", "area_m2", "floor", "total_floors", "floor_ratio", "is_first_floor", "is_last_floor",
            "is_highrise", "n_photos", "desc_len", "listings_in_building"]
CARD_BOOL = ["is_studio", "is_promoted", "has_label", "kw_furnished", "kw_unfurnished", "kw_new_renovation",
             "kw_new_building", "kw_residential_complex", "kw_brick", "kw_panel", "kw_monolith", "kw_deposit",
             "kw_no_commission", "kw_near_metro", "kw_mountain_view"]
CAT = ["district", "seller_type"]
# features from the coordinates (OpenStreetMap, elevation, air quality)
LOCATION = ["lat", "lon", "dist_center_km", "dist_metro_km", "dist_mall_km", "dist_park_km", "n_food_500m",
            "elevation_m"]
AIR = ["pm25_year"]
TOURIST = ["n_sights_1km", "n_local_food_1km", "n_nightlife_1km", "n_hotels_1km", "dist_top_sight_km",
           "dist_medeu_km", "dist_airport_km"]
# 2GIS: tg = places around, pt = minutes by public transport, car / walk = minutes by car / on foot
TWOGIS = ["tg_food_1km", "tg_food_rating", "tg_food_reviews", "tg_local_food_1km", "tg_hotels_1km",
          "tg_hotels_rating", "pt_center_min", "pt_airport_min", "pt_station_min", "pt_business_min",
          "car_airport_min", "car_medeu_min", "car_business_min", "walk_center_min"]

CARD = CARD_NUM + CARD_BOOL
ALL_NUM = CARD + LOCATION + AIR                # used to compare the models in notebooks 1 and 2
FINAL_NUM = ALL_NUM + TOURIST + TWOGIS         # used in the final model (+ text_price, see src/text.py)

FEATURE_SETS = {
    "card": CARD,
    "card + location": CARD + LOCATION,
    "card + location + PM2.5": ALL_NUM,
    "card + location − elevation + PM2.5": CARD + [c for c in LOCATION if c != "elevation_m"] + AIR,
    "card + location + winter PM2.5": CARD + LOCATION + ["pm25_winter"],
    "card + location + PM2.5 + tourist": ALL_NUM + TOURIST,
    "card + location + PM2.5 + tourist + 2GIS": FINAL_NUM,
}

# very skewed columns, they get a log before scaling (notebook 1)
SKEWED = ["area_m2", "dist_center_km", "dist_metro_km", "dist_mall_km", "dist_park_km", "n_food_500m",
          "listings_in_building", "n_photos", "n_sights_1km", "n_local_food_1km", "n_nightlife_1km",
          "n_hotels_1km", "dist_top_sight_km", "tg_food_1km", "tg_food_reviews", "tg_local_food_1km",
          "tg_hotels_1km"]


def load(group):
    # listings with features (made by src/features.py), group is daily or monthly
    df = pd.read_csv(PROJECT / "data" / "features" / f"{group}_{SNAPSHOT}.csv")
    df["building"] = df["street_address"].fillna("?") + "|" + df["district"].fillna("?")
    for c in CARD_BOOL + ["in_training"]:
        df[c] = df[c].astype(bool)
    df[CAT] = df[CAT].fillna("unknown")
    return df


def train_test(df):
    # 20% of the buildings go to the test set, so one building is never in both parts
    df = df[df["in_training"]].reset_index(drop=True)
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(split.split(df, groups=df["building"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def cv_splits(train, k=5):
    # 5 folds, also by building
    return list(GroupKFold(n_splits=k).split(train, groups=train["building"]))


def preprocessor(numeric, scale=True):
    # log for skewed columns, median for missing values, scaling (not needed for trees), one hot for categories
    log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    skewed_steps = [("log", log), ("impute", SimpleImputer(strategy="median", add_indicator=True))]
    other_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        skewed_steps.append(("scale", RobustScaler()))
        other_steps.append(("scale", RobustScaler()))
    return ColumnTransformer([
        ("skewed", Pipeline(skewed_steps), [c for c in numeric if c in SKEWED]),
        ("num", Pipeline(other_steps), [c for c in numeric if c not in SKEWED]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])


def percent_error(y_log, pred_log):
    # error of every listing in %, the models work with log(price) so exp gives the price back
    price, pred = np.exp(y_log), np.exp(pred_log)
    return np.abs(pred - price) / price * 100


def scores(y_log, pred_log):
    price, pred = np.exp(y_log), np.exp(pred_log)
    error = percent_error(y_log, pred_log)
    mse = ((pred - price) ** 2).mean()
    return {
        "MAE ₸": np.abs(pred - price).mean(),
        "MSE ₸²": mse,
        "RMSE ₸": np.sqrt(mse),
        "MedAE ₸": np.median(np.abs(pred - price)),
        "MAPE %": error.mean(),
        "within 10 %": (error <= 10).mean() * 100,
        "R² (log)": 1 - ((y_log - pred_log) ** 2).sum() / ((y_log - y_log.mean()) ** 2).sum(),
    }


def oof_predict(model, X, y, splits):
    # out-of-fold: every row is predicted by a model that was not trained on its building
    pred = np.zeros(len(y))
    for train_idx, val_idx in splits:
        m = clone(model).fit(X.iloc[train_idx], y[train_idx])
        pred[val_idx] = m.predict(X.iloc[val_idx])
    return pred


def bootstrap_rows(test, n=2000):
    # for confidence intervals: n random samples of the test buildings (with repeats), as row numbers
    rng = np.random.default_rng(SEED)
    codes, buildings = pd.factorize(test["building"])
    rows = [np.flatnonzero(codes == i) for i in range(len(buildings))]
    samples = []
    for _ in range(n):
        chosen = rng.integers(0, len(buildings), len(buildings))
        samples.append(np.concatenate([rows[i] for i in chosen]))
    return samples


def interval(errors, samples):
    # 95% confidence interval of the mean error
    means = [errors[rows].mean() for rows in samples]
    return np.percentile(means, [2.5, 97.5])
