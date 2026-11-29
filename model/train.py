"""
Step 4 of the project: fair-price models + a deal verdict for every listing.

Usage (from the project folder):
    python3 model/train.py                       # daily and monthly, snapshot 2026-11-28
    python3 model/train.py --groups daily

Input:  data/features/<group>_<snapshot>.csv   (from model/build_features.py)
Output: data/results/<group>/
          metrics.csv           MAE / MAPE / R² of every model (cross-validated)
          deals.csv             every listing with its fair price, deal score, verdict and top reasons
          shap_importance.png   which features move the price most (mean |SHAP|, XGBoost)

How it is evaluated
- Target is log(price), so errors are relative (a 10% miss counts the same for cheap and expensive flats).
- 5-fold GroupKFold grouped by building: all flats of one building are in the same fold, otherwise the model
  could "remember" a building from training and the score would be too good.
- Every listing's fair price is an out-of-fold prediction: it comes from a model that never saw that listing,
  so a listing cannot make itself look "fair".

Models compared
  0. district × rooms median price per m² × area   (the "common sense" baseline)
  1. Ridge regression on all features                (linear, interpretable)
  2. XGBoost, card features only                     (what the search page tells you)
  3. XGBoost, card + location features               (adds metro, centre, elevation, cafés, parks, malls)

Verdict from deal score = (fair price − asking price) / fair price
  ≥ 30% cheaper   ⚠️ suspicious (typo, scam or a hidden problem)
  10–30% cheaper  good deal
  within ±10%     fair price
  > 10% dearer    overpriced
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT = Path(__file__).resolve().parent.parent

CARD_NUM = ["rooms", "area_m2", "floor", "total_floors", "floor_ratio", "is_first_floor", "is_last_floor",
            "is_highrise", "n_photos", "desc_len", "listings_in_building"]
CARD_BOOL = ["is_studio", "is_promoted", "has_label", "kw_furnished", "kw_unfurnished", "kw_new_renovation",
             "kw_new_building", "kw_residential_complex", "kw_brick", "kw_panel", "kw_monolith", "kw_deposit",
             "kw_no_commission", "kw_near_metro", "kw_mountain_view"]
CAT = ["district", "seller_type"]
LOCATION = ["lat", "lon", "dist_center_km", "dist_metro_km", "dist_mall_km", "dist_park_km", "n_food_500m",
            "elevation_m"]

THRESHOLDS = {"suspicious": 0.30, "good": 0.10, "overpriced": -0.10}
NICE = {"area_m2": "area", "dist_center_km": "distance to centre", "dist_metro_km": "distance to metro",
        "dist_mall_km": "distance to mall", "dist_park_km": "distance to park", "n_food_500m": "cafés nearby",
        "elevation_m": "elevation", "listings_in_building": "listings in same building", "n_photos": "photos",
        "desc_len": "description length", "total_floors": "building height", "floor_ratio": "floor position"}


def design_matrix(df, numeric, columns=None):
    """Numbers + booleans as floats, categories one-hot encoded (same columns for every fold)."""
    X = df[numeric].astype(float)
    dummies = pd.get_dummies(df[CAT].fillna("unknown"), prefix=CAT, dtype=float)
    X = pd.concat([X, dummies], axis=1)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X


def metrics(name, y_log, pred_log):
    price, pred = np.exp(y_log), np.exp(pred_log)
    ape = np.abs(pred - price) / price
    ss_res = ((y_log - pred_log) ** 2).sum()
    ss_tot = ((y_log - y_log.mean()) ** 2).sum()
    return {"model": name, "MAE_tenge": np.abs(pred - price).mean(), "MedAE_tenge": np.median(np.abs(pred - price)),
            "MAPE_pct": 100 * ape.mean(), "within_10pct": 100 * (ape <= 0.10).mean(), "R2_log": 1 - ss_res / ss_tot}


def xgb_model():
    return xgb.XGBRegressor(n_estimators=700, learning_rate=0.04, max_depth=6, min_child_weight=3,
                            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=-1, random_state=42)


def verdict(score):
    if score >= THRESHOLDS["suspicious"]:
        return "suspicious"
    if score >= THRESHOLDS["good"]:
        return "good deal"
    if score >= THRESHOLDS["overpriced"]:
        return "fair price"
    return "overpriced"


def reasons(contrib_row, names, k=3):
    """Top-k features that moved this listing's fair price, as '+12% distance to centre'."""
    order = np.argsort(-np.abs(contrib_row))[:k]
    out = []
    for i in order:
        pct = (np.exp(contrib_row[i]) - 1) * 100
        out.append(f"{pct:+.0f}% {NICE.get(names[i], names[i].replace('kw_', '').replace('_', ' '))}")
    return "; ".join(out)


def run(group, snapshot):
    df = pd.read_csv(PROJECT / "data" / "features" / f"{group}_{snapshot}.csv")
    df["building"] = df["street_address"].fillna("?") + "|" + df["district"].fillna("?")
    for c in CARD_BOOL:
        df[c] = df[c].astype(bool)
    train = df[df["in_training"]].reset_index(drop=True)
    rest = df[~df["in_training"]].reset_index(drop=True)
    y = train["log_price"].to_numpy()
    groups = train["building"].to_numpy()
    folds = list(GroupKFold(n_splits=5).split(train, y, groups))

    card_cols = design_matrix(train, CARD_NUM + CARD_BOOL).columns
    full_cols = design_matrix(train, CARD_NUM + CARD_BOOL + LOCATION).columns
    X_card = design_matrix(train, CARD_NUM + CARD_BOOL, card_cols)
    X_full = design_matrix(train, CARD_NUM + CARD_BOOL + LOCATION, full_cols)
    X_rest = design_matrix(rest, CARD_NUM + CARD_BOOL + LOCATION, full_cols)

    oof = {k: np.zeros(len(train)) for k in ["baseline", "ridge", "xgb_card", "xgb_full"]}
    contribs = np.zeros((len(train), len(full_cols)))
    rest_pred = np.zeros(len(rest))
    rest_contribs = np.zeros((len(rest), len(full_cols)))

    for tr, va in folds:
        t, v = train.iloc[tr], train.iloc[va]
        # 0. district × rooms median price per m²
        rooms_cap = lambda s: s.clip(upper=4)
        med = t.assign(r=rooms_cap(t["rooms"])).groupby(["district", "r"])["price_per_m2"].median()
        med_d = t.groupby("district")["price_per_m2"].median()
        ppm = [med.get((d, r), med_d.get(d, t["price_per_m2"].median()))
               for d, r in zip(v["district"], rooms_cap(v["rooms"]))]
        oof["baseline"][va] = np.log(np.array(ppm) * v["area_m2"].to_numpy())

        # 1. Ridge: impute missing values (with an indicator), scale, log of area
        Xr = X_full.assign(log_area=np.log(X_full["area_m2"]))
        ridge = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                              RidgeCV(alphas=np.logspace(-2, 3, 20)))
        ridge.fit(Xr.iloc[tr], y[tr])
        oof["ridge"][va] = ridge.predict(Xr.iloc[va])

        # 2./3. XGBoost (handles missing values itself)
        m_card = xgb_model().fit(X_card.iloc[tr], y[tr])
        oof["xgb_card"][va] = m_card.predict(X_card.iloc[va])
        m_full = xgb_model().fit(X_full.iloc[tr], y[tr])
        oof["xgb_full"][va] = m_full.predict(X_full.iloc[va])
        booster = m_full.get_booster()
        contribs[va] = booster.predict(xgb.DMatrix(X_full.iloc[va]), pred_contribs=True)[:, :-1]
        if len(rest):
            rest_pred += m_full.predict(X_rest) / len(folds)
            rest_contribs += booster.predict(xgb.DMatrix(X_rest), pred_contribs=True)[:, :-1] / len(folds)

    # ---------------------------------------------------------------- metrics
    names = {"baseline": "0. district×rooms median", "ridge": "1. Ridge regression",
             "xgb_card": "2. XGBoost, card features", "xgb_full": "3. XGBoost, card + location"}
    table = pd.DataFrame([metrics(names[k], y, p) for k, p in oof.items()])
    out_dir = PROJECT / "data" / "results" / group
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "metrics.csv", index=False)

    # ---------------------------------------------------------------- SHAP importance
    imp = pd.Series(np.abs(contribs).mean(axis=0), index=full_cols).sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = [NICE.get(c, c.replace("kw_", "").replace("_", " ")) for c in imp.index[::-1]]
    ax.barh(labels, (np.exp(imp.values[::-1]) - 1) * 100, color="#4C72B0")
    ax.set_xlabel("average effect on the fair price (%)")
    ax.set_title(f"What drives {group} rent prices in Almaty\n(mean |SHAP| of XGBoost)")
    fig.tight_layout()
    fig.savefig(out_dir / "shap_importance.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- deals
    keep = ["listing_id", "url", "title", "district", "address", "rooms", "area_m2", "floor", "total_floors",
            "seller_type", "price"]
    a = train[keep].copy()
    a["fair_price"] = np.exp(oof["xgb_full"])
    a["reasons"] = [reasons(c, full_cols) for c in contribs]
    a["in_training"] = True
    b = rest[keep].copy()
    b["fair_price"] = np.exp(rest_pred)
    b["reasons"] = [reasons(c, full_cols) for c in rest_contribs] if len(rest) else []
    b["in_training"] = False
    deals = pd.concat([a, b], ignore_index=True)
    deals["fair_price"] = deals["fair_price"].round(-2)
    deals["deal_score"] = ((deals["fair_price"] - deals["price"]) / deals["fair_price"]).round(3)
    deals["verdict"] = deals["deal_score"].map(verdict)
    deals = deals.sort_values("deal_score", ascending=False)
    deals.to_csv(out_dir / "deals.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------------- print summary
    unit = "per night" if group == "daily" else "per month"
    print(f"\n=== {group} rent ({len(train)} listings for training, {len(rest)} extreme prices only scored) ===")
    with pd.option_context("display.float_format", "{:,.2f}".format, "display.width", 140):
        print(table.to_string(index=False))
    print(f"\nprices in ₸ {unit}. Top features (mean |SHAP|): "
          + ", ".join(f"{NICE.get(c, c)} {(np.exp(v) - 1) * 100:.0f}%" for c, v in imp.head(8).items()))
    print("\nverdicts:", deals["verdict"].value_counts().to_dict())
    return table, deals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="2026-11-28")
    ap.add_argument("--groups", nargs="+", default=["daily", "monthly"])
    a = ap.parse_args()
    for g in a.groups:
        run(g, a.snapshot)


if __name__ == "__main__":
    main()
