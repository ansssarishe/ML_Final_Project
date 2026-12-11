# trains the final fair-price model for each market and saves everything the api needs
# usage: python src/train.py            (add --no-compare to skip the with/without tourist features comparison)
#        --mlflow off   do not log to MLflow (default: log when the MLflow server from run.py is running)
#        --promote yes|no|auto   make the new model the served 'champion' (auto: only if not worse, src/tracking.py)
#
# per market (daily / monthly) -> models/<market>/
#   model.joblib   preprocessing + tuned XGBoost (params from notebook 03), fitted on all clean listings
#   text.joblib    TF-IDF + Ridge on the description -> the text_price feature (notebook 05, src/text.py)
#   meta.json      features, verdict thresholds, scores, training date
#   listings.csv   every listing with its out-of-fold fair price and verdict (map, comparables, link lookup)
# and data/results/tourist_ablation.csv: test-set scores without tourist features, with OSM tourist features,
# and with OSM + 2GIS features (same held-out buildings for all three)
#
# verdict thresholds = percentiles of the out-of-fold residuals log(price / fair), as in notebook 03:
#   below the 2.5th -> suspicious, below the 20th -> good deal, above the 80th -> overpriced, else fair price
import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text import TEXT_FEATURE, oof_predict_text, with_text
from utils import (CAT, FEATURE_SETS, FINAL_FEATURES, GROUPS, PROJECT, SEED, SNAPSHOT, UNIT, cv_splits, load,
                   oof_predict, preprocessor, scores, train_test)

warnings.filterwarnings("ignore")
MODELS = PROJECT / "models"
BASELINE_FEATURES = "card + location + PM2.5"
COMPARE = ["card + location + PM2.5", "card + location + PM2.5 + tourist"]
VERDICT_Q = {"suspicious": 0.025, "good": 0.20, "overpriced": 0.80}
USE_TEXT = True          # the description text as a feature (notebook 05: -0.5 / -0.8 pp test MAPE)
TEXT_NAME = FINAL_FEATURES + " + text"
SHOW = ["listing_id", "url", "title", "description", "district", "address", "rooms", "area_m2", "floor", "total_floors",
        "seller_type", "price", "n_photos", "lat", "lon", "geo_precision", "in_training", "tourist_score",
        "tourist_rating", "tr_sights", "tr_food", "tr_transport", "tr_buzz", "tr_nature"]

try:
    import xgboost as xgb
except ImportError:                      # lets the pipeline run without xgboost (tests); not used for real results
    xgb = None


def make_model(params):
    if xgb is not None:
        reg = xgb.XGBRegressor(n_jobs=-1, random_state=SEED, **params)
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor
        if not getattr(make_model, "warned", False):
            print("  ! xgboost is not installed -> using HistGradientBoosting instead (results not comparable)")
            make_model.warned = True
        reg = HistGradientBoostingRegressor(random_state=SEED)
    return reg


def pipeline(numeric, params):
    return Pipeline([("pre", preprocessor(numeric, scale=False)), ("model", make_model(params))])


def available(feature_set, df):
    cols = FEATURE_SETS[feature_set]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"  ! {len(missing)} features missing from the data ({', '.join(missing[:4])}...): "
              f"run python src/features.py to add them")
    return [c for c in cols if c in df.columns]


def verdicts(resid, q):
    return np.select([resid <= q["suspicious"], resid <= q["good"], resid < q["overpriced"]],
                     ["suspicious", "good deal", "fair price"], "overpriced")


def train_market(g, compare, mlflow_on=False, promote="auto"):
    data = load(g)
    params = json.loads((PROJECT / "data" / "results" / g / "best_params.json").read_text())["XGBoost"]
    numeric = available(FINAL_FEATURES, data) + ([TEXT_FEATURE] if USE_TEXT else [])
    out = MODELS / g
    out.mkdir(parents=True, exist_ok=True)
    print(f"[{g}] {len(data)} listings, {data['in_training'].sum()} used for training, "
          f"{len(numeric) + len(CAT)} features")

    # 1. honest score on held-out buildings (same split as notebook 03), with and without text / tourist features
    train, test = train_test(data)
    (train_t, test_t), _ = with_text(train, train["log_price"].to_numpy(), [test])   # text_price, no leakage
    rows = []
    sets = [(TEXT_NAME, numeric)] if USE_TEXT else []
    sets += [(fs, available(fs, data)) for fs in [FINAL_FEATURES] + (COMPARE if compare else [])]
    for fs, cols in sets:
        a, b = (train_t, test_t) if TEXT_FEATURE in cols else (train, test)
        m = pipeline(cols, params).fit(a[cols + CAT], a["log_price"])
        rows.append({"group": g, "features": fs, "n features": len(cols) + len(CAT),
                     **scores(b["log_price"].to_numpy(), m.predict(b[cols + CAT]))})
        print(f"  test MAPE {rows[-1]['MAPE %']:.2f}%  ({fs})")
    test_scores = rows[0]

    # 2. out-of-fold fair price for every clean listing -> verdict thresholds
    clean = data[data["in_training"]].reset_index(drop=True)
    extreme = data[~data["in_training"]].reset_index(drop=True)
    y = clean["log_price"].to_numpy()
    model = pipeline(numeric, params)
    if USE_TEXT:      # text_price is rebuilt inside every fold, so no listing's text model saw its building
        fair_log = oof_predict_text(lambda: pipeline(numeric, params), numeric + CAT, clean, y, cv_splits(clean))
    else:
        fair_log = oof_predict(model, clean[numeric + CAT], y, cv_splits(clean))
    resid = y - fair_log
    q = {k: float(np.quantile(resid, v)) for k, v in VERDICT_Q.items()}
    oof = scores(y, fair_log)

    # 3. final model on all clean listings (+ the text model for new listings)
    if USE_TEXT:
        (clean, extreme), text_model = with_text(clean, y, [extreme])
        joblib.dump(text_model, out / "text.joblib")
    model.fit(clean[numeric + CAT], y)
    joblib.dump(model, out / "model.joblib")

    # 4. listings table: out-of-fold fair price for clean rows, final model for the extreme ones
    fair_extreme = model.predict(extreme[numeric + CAT]) if len(extreme) else np.array([])
    keep = [c for c in dict.fromkeys(SHOW + numeric + CAT) if c in clean.columns]
    table = pd.concat([clean[keep].assign(fair_log=fair_log), extreme[keep].assign(fair_log=fair_extreme)],
                      ignore_index=True)
    r = np.log(table["price"]) - table["fair_log"]
    table["fair_price"] = np.exp(table["fair_log"]).round(-1)
    table["vs_fair_pct"] = ((np.exp(r) - 1) * 100).round(1)
    table["verdict"] = verdicts(r.to_numpy(), q)
    table.drop(columns="fair_log").to_csv(out / "listings.csv", index=False, encoding="utf-8-sig")

    meta = {
        "market": g, "unit": UNIT[g], "snapshot": SNAPSHOT,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": type(model.named_steps["model"]).__name__, "params": params,
        "numeric": numeric, "categorical": CAT,
        "tourist_features": [c for c in numeric if c in FEATURE_SETS[FINAL_FEATURES]
                             and c not in FEATURE_SETS[BASELINE_FEATURES]],
        "n_train": int(len(clean)), "n_buildings": int(clean["building"].nunique()),
        "thresholds_log": q,
        "thresholds_pct": {k: round((np.exp(v) - 1) * 100, 1) for k, v in q.items()},
        "oof_scores": {k: round(float(v), 4) for k, v in oof.items()},
        "test_scores": {k: round(float(v), 4) for k, v in test_scores.items() if k not in ("group", "features")},
        "verdict_counts": table["verdict"].value_counts().to_dict(),
        # how wrong the model usually is for similar flats (out-of-fold): the app's reliability note
        "oof_mape_by_rooms": {k: round(float(v), 1) for k, v in
                              pd.Series(np.abs(np.exp(fair_log - y) - 1) * 100).groupby(
                                  clean["rooms"].clip(upper=4).fillna(1).astype(int).map(
                                      lambda r: "4+" if r >= 4 else str(r))).mean().items()},
        "oof_mape_by_district": {k: round(float(v), 1) for k, v in
                                 pd.Series(np.abs(np.exp(fair_log - y) - 1) * 100).groupby(clean["district"]).mean().items()},
        "defaults": {c: float(clean[c].median()) for c in ["n_photos", "desc_len", "listings_in_building"]},
        "districts": sorted(clean["district"].dropna().unique().tolist()),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  out-of-fold MAPE {oof['MAPE %']:.2f}%; thresholds vs fair price: "
          + ", ".join(f"{k} {v:+.0f}%" for k, v in meta["thresholds_pct"].items()))
    print(f"  saved models/{g}/ (model.joblib, meta.json, listings.csv with {len(table)} rows)")
    if mlflow_on:
        from tracking import log_market
        print("  " + log_market(g, out, params, meta, rows, clean[numeric + CAT].head(3), model, promote))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=GROUPS)
    ap.add_argument("--no-compare", action="store_true", help="skip the with/without tourist features test")
    ap.add_argument("--mlflow", choices=["auto", "off"], default="auto",
                    help="auto: log to MLflow if the server is running (src/tracking.py)")
    ap.add_argument("--promote", choices=["auto", "yes", "no"], default="auto")
    a = ap.parse_args()
    from tracking import TRACKING_URI, available
    mlflow_on = a.mlflow == "auto" and available()
    print(f"MLflow: logging to {TRACKING_URI}" if mlflow_on else
          "MLflow: off (server not running or mlflow not installed) -> models/ only")
    rows = []
    for g in a.groups:
        rows += train_market(g, compare=not a.no_compare, mlflow_on=mlflow_on, promote=a.promote)
    if not a.no_compare:
        res = pd.DataFrame(rows)
        res.to_csv(PROJECT / "data" / "results" / "tourist_ablation.csv", index=False)
        print("\n" + res[["group", "features", "MAPE %", "MAE ₸", "R² (log)"]].to_string(index=False))


if __name__ == "__main__":
    main()
