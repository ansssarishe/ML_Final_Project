# trains the final model for daily and monthly rent
# usage: python train.py
#
# saves into models/daily/ and models/monthly/:
#   model.joblib   preprocessing + XGBoost with the best parameters from notebook 03
#   text.joblib    TF-IDF + Ridge for the description
#   listings.csv   all listings with fair price and verdict (for the map)
#   meta.json      features, thresholds and scores
# if the MLflow server is running (run.py starts it), the model is also logged and registered there
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src import tracking
from src.text import add_text_price, oof_predict_text
from src.utils import (CAT, FINAL_NUM, GROUPS, PROJECT, SEED, SNAPSHOT, UNIT, cv_splits, load, percent_error,
                   preprocessor, scores, train_test)

NUM = FINAL_NUM + ["text_price"]
FEATURES = NUM + CAT
# columns for the app that are not features
INFO = ["listing_id", "url", "title", "description", "address", "price", "in_training", "tourist_rating",
        "tr_sights", "tr_food", "tr_transport", "tr_buzz", "tr_nature"]


def find_verdict(r, limits):
    # r = log(asking price / fair price), limits come from the errors of the model
    if r <= limits["suspicious"]:
        return "suspicious"
    if r <= limits["good"]:
        return "good deal"
    if r < limits["overpriced"]:
        return "fair price"
    return "overpriced"


def train_group(group):
    print(f"\n{group}")
    data = load(group)
    params = json.loads((PROJECT / "data" / "results" / group / "best_params.json").read_text())["XGBoost"]

    def make_model():
        return Pipeline([("pre", preprocessor(NUM, scale=False)),
                         ("model", XGBRegressor(n_jobs=-1, random_state=SEED, **params))])

    # 1. score on the test buildings
    train, test = train_test(data)
    train, test, _ = add_text_price(train, test)
    model = make_model().fit(train[FEATURES], train["log_price"])
    test_scores = scores(test["log_price"], model.predict(test[FEATURES]))
    print(f"test MAPE: {test_scores['MAPE %']:.2f}%")

    # 2. fair price of every listing from a model that did not see its building
    normal = data[data["in_training"]].reset_index(drop=True)
    extreme = data[~data["in_training"]].reset_index(drop=True)
    fair_log = oof_predict_text(make_model, FEATURES, normal, cv_splits(normal))

    # 3. verdict limits: the 2.5, 20 and 80 percentiles of log(asking / fair)
    r = normal["log_price"] - fair_log
    limits = {"suspicious": r.quantile(0.025), "good": r.quantile(0.20), "overpriced": r.quantile(0.80)}
    print("limits vs fair price:", {k: f"{(np.exp(v) - 1) * 100:+.0f}%" for k, v in limits.items()})

    # 4. final model on all normal listings
    normal, extreme, text = add_text_price(normal, extreme)
    model = make_model().fit(normal[FEATURES], normal["log_price"])

    # 5. table with verdicts
    normal["fair_log"] = fair_log
    extreme["fair_log"] = model.predict(extreme[FEATURES])
    table = pd.concat([normal, extreme], ignore_index=True)
    r = table["log_price"] - table["fair_log"]
    table["fair_price"] = np.exp(table["fair_log"]).round(-1)
    table["vs_fair_pct"] = ((np.exp(r) - 1) * 100).round(1)
    table["verdict"] = [find_verdict(x, limits) for x in r]

    # typical error for flats of one size and for one district (the app shows how sure the model is)
    error = pd.Series(percent_error(normal["log_price"], fair_log))
    rooms = normal["rooms"].clip(upper=4).astype(int).astype(str).replace("4", "4+")

    meta = {
        "unit": UNIT[group],
        "snapshot": SNAPSHOT,
        "trained_at": str(date.today()),
        "numeric": NUM,
        "n_train": len(normal),
        "n_buildings": normal["building"].nunique(),
        "limits": limits,
        "limits_pct": {k: round((np.exp(v) - 1) * 100, 1) for k, v in limits.items()},
        "test_scores": {k: round(float(v), 4) for k, v in test_scores.items()},
        "error_by_rooms": error.groupby(rooms).mean().round(1).to_dict(),
        "error_by_district": error.groupby(normal["district"]).mean().round(1).to_dict(),
        # used when a new flat does not have these values
        "defaults": normal[["n_photos", "desc_len", "listings_in_building"]].median().to_dict(),
        "districts": sorted(normal["district"].unique()),
    }

    folder = PROJECT / "models" / group
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "model.joblib")
    joblib.dump(text, folder / "text.joblib")
    table[INFO + ["fair_price", "vs_fair_pct", "verdict"] + FEATURES].to_csv(
        folder / "listings.csv", index=False, encoding="utf-8-sig")
    (folder / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved models/{group}/")

    if tracking.is_running():
        tracking.log_model(group, folder, params, meta)
    else:
        print("MLflow server is not running, the model is saved only in models/")


if __name__ == "__main__":
    for group in GROUPS:
        train_group(group)
