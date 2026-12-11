# the decision engine behind the api: fair price, verdict, reasons, area facts, comparable listings
# loads models/<market>/ (made by src/train.py) and the cached open data in data/external/
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from .location import EARTH_KM, LANDMARKS, RATING_COLS, RATING_GROUPS, location_features, tourist_rating

PROJECT = Path(__file__).resolve().parent.parent
MODELS = PROJECT / "models"
MARKETS = ["daily", "monthly"]

FLAGS = ["is_studio", "kw_furnished", "kw_unfurnished", "kw_new_renovation", "kw_new_building",
         "kw_residential_complex", "kw_brick", "kw_panel", "kw_monolith", "kw_deposit", "kw_no_commission",
         "kw_near_metro", "kw_mountain_view"]

# model features -> one reason a person understands; effects of a group are added up (log scale)
REASONS = {
    "Size": ["area_m2", "rooms", "is_studio"],
    "Floor": ["floor", "total_floors", "floor_ratio", "is_first_floor", "is_last_floor", "is_highrise"],
    "District": ["district"],
    "Position in the city": ["lat", "lon", "dist_center_km", "elevation_m"],
    "Metro": ["dist_metro_km"],
    "Cafés and local food": ["n_food_500m", "n_local_food_1km", "tg_food_1km", "tg_local_food_1km",
                             "tg_food_reviews"],
    "Restaurant ratings nearby": ["tg_food_rating"],
    "Sights nearby": ["n_sights_1km", "dist_top_sight_km"],
    "Tourist area (hotels, bars)": ["n_hotels_1km", "n_nightlife_1km", "tg_hotels_1km", "tg_hotels_rating"],
    "Malls and parks": ["dist_mall_km", "dist_park_km"],
    "Air quality": ["pm25_year"],
    "Airport": ["dist_airport_km", "pt_airport_min", "car_airport_min"],
    "Travel time to the centre": ["pt_center_min", "walk_center_min"],
    "Mountains (Medeu)": ["dist_medeu_km", "car_medeu_min"],
    "Railway station": ["pt_station_min"],
    "Commute to the business centre": ["pt_business_min", "car_business_min"],
    "Furnishing and renovation": ["kw_furnished", "kw_unfurnished", "kw_new_renovation", "kw_new_building",
                                  "kw_residential_complex", "kw_brick", "kw_panel", "kw_monolith",
                                  "kw_mountain_view", "kw_near_metro"],
    "What the description says": ["text_price"],
    "Listing and seller": ["n_photos", "desc_len", "seller_type", "is_promoted", "has_label",
                           "listings_in_building", "kw_deposit", "kw_no_commission"],
}
FEATURE_TO_REASON = {f: r for r, fs in REASONS.items() for f in fs}


def _clean(v):
    # json-friendly: numpy -> python, nan -> None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


class Market:
    def __init__(self, name, d=None, source="models/"):
        d = Path(d) if d else MODELS / name           # models/<market>/ or a champion downloaded from MLflow
        self.name = name
        self.source = source
        self.model = joblib.load(d / "model.joblib")
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.listings = pd.read_csv(d / "listings.csv")
        # description -> text_price (notebook 05); older models have no text.joblib and no text_price feature
        self.text = (joblib.load(d / "text.joblib")
                     if (d / "text.joblib").exists() and "text_price" in self.meta["numeric"] else None)
        self.features = self.meta["numeric"] + self.meta["categorical"]
        self.q = self.meta["thresholds_log"]
        geo = self.listings.dropna(subset=["lat", "lon"]).reset_index(drop=True)
        self.geo = geo
        self.tree = BallTree(np.radians(geo[["lat", "lon"]].to_numpy()), metric="haversine")
        # reference values for the model-agnostic explanation (only used if the model is not xgboost)
        train = self.listings[self.listings["in_training"]]
        self.reference = {c: (train[c].median() if c not in self.meta["categorical"] else train[c].mode()[0])
                          for c in self.features}

    # ---------------------------------------------------------------- building a model row for a new listing
    def nearest(self, lat, lon, k):
        d, idx = self.tree.query(np.radians([[lat, lon]]), k=min(k, len(self.geo)))
        return self.geo.iloc[idx[0]].assign(distance_km=d[0] * EARTH_KM)

    def make_row(self, inp):
        lat, lon = float(inp["lat"]), float(inp["lon"])
        row = {c: np.nan for c in self.meta["numeric"]}
        row.update({c: inp.get(c) for c in ["rooms", "area_m2", "floor", "total_floors"]})
        for c in FLAGS:
            row[c] = bool(inp.get(c, False))
        row["is_promoted"], row["has_label"] = False, False
        for c, v in self.meta["defaults"].items():
            row[c] = inp.get(c) if inp.get(c) is not None else v
        fl, tf = row["floor"], row["total_floors"]
        fl = np.nan if fl is None else float(fl)
        tf = np.nan if tf is None else float(tf)
        row["floor"], row["total_floors"] = fl, tf
        row["floor_ratio"] = fl / tf if tf and not np.isnan(tf) else np.nan
        row["is_first_floor"] = float(fl == 1) if not np.isnan(fl) else np.nan
        row["is_last_floor"] = float(fl == tf) if not np.isnan(tf) else np.nan
        row["is_highrise"] = float(tf >= 9) if not np.isnan(tf) else np.nan
        row["lat"], row["lon"] = lat, lon
        loc = location_features([lat], [lon], tourist=any(c.startswith(("n_sights", "dist_top")) for c in
                                                          self.meta["numeric"]))
        for c in loc.columns:
            row[c] = loc[c].iloc[0]
        near = self.nearest(lat, lon, 8)
        # elevation: inverse-distance mean of the 8 nearest listings (no internet needed at request time)
        e = near.dropna(subset=["elevation_m"])
        if len(e):
            w = 1 / np.maximum(e["distance_km"].to_numpy(), 0.05) ** 2
            row["elevation_m"] = float((w * e["elevation_m"]).sum() / w.sum())
        desc = (inp.get("description") or "").strip()
        if desc:
            row["desc_len"] = len(desc)
        if self.text is not None:
            # no description given -> missing -> the model uses the typical value (median imputation)
            row["text_price"] = float(self.text.predict([desc])[0]) if desc else np.nan
        row["district"] = inp.get("district") or near["district"].mode()[0]
        row["seller_type"] = inp.get("seller_type") or "owner"
        df = pd.DataFrame([row])
        rating = tourist_rating(df)
        for col in rating.columns:
            df[col] = rating[col]
        df["tourist_score"] = df["tourist_rating"] * 10
        return df

    # ---------------------------------------------------------------- prediction and explanation
    def fair_log(self, df):
        return self.model.predict(df[self.features])

    def verdict(self, price, fair):
        r = np.log(price / fair)
        q = self.q
        if r <= q["suspicious"]:
            return "suspicious"
        if r <= q["good"]:
            return "good deal"
        return "fair price" if r < q["overpriced"] else "overpriced"

    def contributions(self, df):
        # per-feature effect on log price. xgboost: exact tree shap (pred_contribs), else replace-with-typical
        pre, reg = self.model.named_steps["pre"], self.model.named_steps["model"]
        try:
            import xgboost as xgb
            if isinstance(reg, xgb.XGBRegressor):
                xt = pre.transform(df[self.features])
                c = reg.get_booster().predict(xgb.DMatrix(xt), pred_contribs=True)[0, :-1]
                out = {}
                for name, v in zip(pre.get_feature_names_out(), c):
                    f = name.split("__", 1)[1].replace("missingindicator_", "")
                    f = next((cat for cat in self.meta["categorical"] if f.startswith(cat + "_")), f)
                    out[f] = out.get(f, 0.0) + float(v)
                return out
        except ImportError:
            pass
        base = self.fair_log(df)[0]
        out = {}
        for f in self.features:
            alt = df.copy()
            alt[f] = self.reference[f]
            out[f] = float(base - self.fair_log(alt)[0])
        return out

    def reasons(self, df, top=6):
        contrib = self.contributions(df)
        r = df.iloc[0]
        grouped = {}
        for f, v in contrib.items():
            key = FEATURE_TO_REASON.get(f, "Other")
            grouped[key] = grouped.get(key, 0.0) + v
        detail = {
            "Size": f"{r['area_m2']:.0f} m², {r['rooms']:.0f} room(s)",
            "Floor": (f"floor {r['floor']:.0f} of {r['total_floors']:.0f}"
                      if pd.notna(r["floor"]) and pd.notna(r["total_floors"]) else "floor unknown"),
            "District": str(r["district"]),
            "Position in the city": f"{r['dist_center_km']:.1f} km from the centre",
            "Metro": f"nearest station {r['dist_metro_km']:.1f} km",
            "Cafés and local food": self._food_detail(r),
            "Restaurant ratings nearby": (f"{r['tg_food_rating']:.1f} ★ average of the 10 nearest (2GIS)"
                                          if pd.notna(r.get("tg_food_rating")) else ""),
            "Sights nearby": (f"{r['n_sights_1km']:.0f} within 1 km, main sights {r['dist_top_sight_km']:.1f} km"
                              if "n_sights_1km" in r and pd.notna(r["n_sights_1km"]) else ""),
            "Tourist area (hotels, bars)": self._hotel_detail(r),
            "Air quality": f"PM2.5 ≈ {r['pm25_year']:.0f} µg/m³ (yearly)" if pd.notna(r.get("pm25_year")) else "",
            "Airport": (f"{r['car_airport_min']:.0f} min by car, {r['pt_airport_min']:.0f} min by public transport"
                        if pd.notna(r.get("car_airport_min")) and pd.notna(r.get("pt_airport_min"))
                        else f"{r['dist_airport_km']:.0f} km" if pd.notna(r.get("dist_airport_km")) else ""),
            "Travel time to the centre": (f"{r['pt_center_min']:.0f} min by public transport"
                                          + (f", {r['walk_center_min']:.0f} min walk"
                                             if pd.notna(r.get("walk_center_min")) else "")
                                          if pd.notna(r.get("pt_center_min")) else ""),
            "Railway station": (f"Almaty-2: {r['pt_station_min']:.0f} min by public transport"
                                if pd.notna(r.get("pt_station_min")) else ""),
            "Commute to the business centre": (
                f"Al-Farabi / Esentai: {r['car_business_min']:.0f} min by car, "
                f"{r['pt_business_min']:.0f} min by public transport"
                if all(pd.notna(r.get(c)) for c in ["car_business_min", "pt_business_min"]) else ""),
            "Mountains (Medeu)": (f"{r['car_medeu_min']:.0f} min by car" if pd.notna(r.get("car_medeu_min"))
                                  else f"{r['dist_medeu_km']:.0f} km" if pd.notna(r.get("dist_medeu_km")) else ""),
            "Malls and parks": f"mall {r['dist_mall_km']:.1f} km, park {r['dist_park_km']:.1f} km"
                               if pd.notna(r.get("dist_mall_km")) else "",
            "Furnishing and renovation": ", ".join(
                label for col, label in [("kw_furnished", "furnished"), ("kw_new_renovation", "new renovation"),
                                         ("kw_new_building", "new building"),
                                         ("kw_residential_complex", "residential complex"),
                                         ("kw_mountain_view", "mountain view"), ("kw_unfurnished", "unfurnished")]
                if bool(r.get(col, False))) or "nothing special mentioned",
            "What the description says": ("renovation, furniture, view, rules … as written in the listing"
                                          if pd.notna(r.get("text_price")) else
                                          "no description given: a typical one is assumed"),
            "Listing and seller": f"{r['n_photos']:.0f} photos, seller: {r['seller_type']}",
        }
        items = sorted(grouped.items(), key=lambda kv: -abs(kv[1]))[:top]
        return [{"reason": k, "detail": detail.get(k, ""), "effect_pct": round((np.exp(v) - 1) * 100, 1)}
                for k, v in items]

    @staticmethod
    def _food_detail(r):
        if pd.notna(r.get("tg_food_1km")):
            return (f"{r['tg_food_1km']:.0f} cafés and restaurants within 1 km, "
                    f"{r.get('tg_local_food_1km', 0):.0f} with Kazakh cuisine (2GIS)")
        txt = f"{r['n_food_500m']:.0f} cafés within 500 m" if pd.notna(r.get("n_food_500m")) else ""
        if pd.notna(r.get("n_local_food_1km")):
            txt += f", {r['n_local_food_1km']:.0f} with local cuisine within 1 km"
        return txt

    @staticmethod
    def _hotel_detail(r):
        if pd.notna(r.get("tg_hotels_1km")):
            bars = f", {r['n_nightlife_1km']:.0f} bars" if pd.notna(r.get("n_nightlife_1km")) else ""
            return f"{r['tg_hotels_1km']:.0f} hotels within 1 km (2GIS){bars}"
        if pd.notna(r.get("n_hotels_1km")):
            return f"{r['n_hotels_1km']:.0f} hotels, {r['n_nightlife_1km']:.0f} bars within 1 km"
        return ""

    # ---------------------------------------------------------------- context for the user
    def area(self, df):
        r = df.iloc[0]
        cols = RATING_COLS + ["tourist_score", "dist_center_km", "dist_metro_km", "n_food_500m", "n_local_food_1km",
                "n_sights_1km", "n_nightlife_1km", "n_hotels_1km", "dist_top_sight_km", "dist_airport_km",
                "pm25_year", "elevation_m", "district", "tg_food_1km", "tg_food_rating", "tg_local_food_1km",
                "tg_hotels_1km", "tg_hotels_rating", "pt_center_min", "pt_airport_min", "car_airport_min",
                "car_medeu_min", "walk_center_min", "pt_station_min", "pt_business_min",
                "car_business_min"]
        return {c: r[c] for c in cols if c in r}

    def comparables(self, lat, lon, rooms, exclude_id=None, k=5):
        near = self.nearest(lat, lon, 300)
        near = near[near["in_training"] & (near["listing_id"] != exclude_id)]
        same = near[near["rooms"] == rooms]
        pick = (same if len(same[same["distance_km"] < 3]) >= k else
                near[(near["rooms"] - rooms).abs() <= 1]).head(k)
        cols = ["listing_id", "url", "title", "district", "address", "price", "fair_price", "vs_fair_pct",
                "verdict", "distance_km", "lat", "lon"]
        return pick[cols].to_dict("records")

    def range(self, fair):
        return fair * np.exp(self.q["good"]), fair * np.exp(self.q["overpriced"])

    def bands(self, fair):
        # asking prices where the verdict changes (for the price bar in the app)
        return {k: round(float(fair * np.exp(v)), -1) for k, v in self.q.items()}

    def reliability(self, r, has_text):
        # typical error for similar flats, measured out-of-fold in src/train.py, plus what is missing
        by_rooms = self.meta.get("oof_mape_by_rooms", {})
        by_district = self.meta.get("oof_mape_by_district", {})
        rooms = r.get("rooms")
        key = "4+" if pd.notna(rooms) and rooms >= 4 else str(int(rooms)) if pd.notna(rooms) else "1"
        err = by_rooms.get(key, self.meta["test_scores"]["MAPE %"])
        notes = []
        if key in ("3", "4+"):
            notes.append(f"Big flats are harder to price: for {'3-room' if key == '3' else '4+ room'} flats the model is off by about "
                         f"{err:.0f}% on average.")
        d_err = by_district.get(str(r.get("district")))
        if d_err and d_err > err + 3:
            notes.append(f"In this district ({r.get('district')}) the typical error is higher: about {d_err:.0f}%.")
            err = max(err, d_err)
        if str(r.get("district")) == "unknown":
            notes.append("The district is unknown, so the location is less certain.")
        if r.get("geo_precision") == "district":
            notes.append("The address was only found to the district, not the building.")
        if not has_text and self.text is not None:
            notes.append("No description given: adding the listing text makes the estimate a bit more accurate.")
        level = "high" if err <= 15 else "medium" if err <= 22 else "low"
        return {"level": level, "typical_error_pct": round(float(err), 1), "notes": notes}


class Engine:
    def __init__(self, dirs=None):
        # dirs: {market: (folder, mlflow version)} from src/tracking.fetch_champions; other markets use models/
        dirs = dirs or {}
        self.markets = {}
        for m in MARKETS:
            if m in dirs:
                self.markets[m] = Market(m, dirs[m][0], source=f"MLflow {m} v{dirs[m][1]}")
            elif (MODELS / m / "model.joblib").exists():
                self.markets[m] = Market(m)
        if not self.markets:
            raise RuntimeError("No models found in models/. Run: python src/train.py")

    def info(self):
        keep = ["unit", "snapshot", "trained_at", "model", "n_train", "n_buildings", "thresholds_pct",
                "test_scores", "oof_scores", "verdict_counts", "tourist_features", "districts"]
        out = {m: {k: mk.meta.get(k) for k in keep} for m, mk in self.markets.items()}
        for m, mk in self.markets.items():
            out[m]["price_range"] = [float(mk.listings["price"].quantile(q)) for q in (0.02, 0.98)]
            out[m]["source"] = mk.source
        out["rating_parts"] = {k: {"label": RATING_LABELS[k], "weight": RATING_WEIGHTS[k]} for k in RATING_LABELS}
        return _clean(out)

    def find_listing(self, url_or_id):
        m = re.search(r"(\d{6,})", str(url_or_id))
        if not m:
            return None, None
        lid = int(m.group(1))
        for name, mk in self.markets.items():
            hit = mk.listings[mk.listings["listing_id"] == lid]
            if len(hit):
                return name, hit.iloc[[0]].reset_index(drop=True)
        return None, None

    def evaluate(self, market, inp=None, listing=None):
        # inp: dict from the form (needs lat, lon); listing: a row from listings.csv (link lookup)
        mk = self.markets[market]
        known = listing is not None
        df = listing.copy() if known else mk.make_row(inp)
        if known:
            if "tourist_rating" not in df.columns or df["tourist_rating"].isna().all():
                rating = tourist_rating(df)
                for col in rating.columns:
                    df[col] = rating[col]
            fair = float(df["fair_price"].iloc[0])           # out-of-fold: the model never saw this listing
            price = float(df["price"].iloc[0])
        else:
            fair = float(np.exp(mk.fair_log(df)[0]))
            price = inp.get("price")
        lo, hi = mk.range(fair)
        r0 = df.iloc[0]
        has_text = (pd.notna(r0.get("text_price")) if known else bool((inp.get("description") or "").strip()))
        res = {
            "market": market, "unit": mk.meta["unit"],
            "fair_price": round(fair, -1), "fair_range": [round(lo, -1), round(hi, -1)],
            "bands": mk.bands(fair),
            "reliability": mk.reliability(r0, has_text),
            "price": price,
            "verdict": mk.verdict(price, fair) if price else None,
            "vs_fair_pct": round((price / fair - 1) * 100, 1) if price else None,
            "reasons": mk.reasons(df),
            "area": mk.area(df),
            "comparables": (mk.comparables(r0["lat"], r0["lon"], r0["rooms"],
                                           exclude_id=r0.get("listing_id")) if pd.notna(r0["lat"]) else []),
            "listing": ({c: r0[c] for c in ["listing_id", "url", "title", "address"] if c in r0} if known else None),
        }
        # the same flat in the other market: how many nights of daily rent equal one month of monthly rent
        other = "monthly" if market == "daily" else "daily"
        if other in self.markets and pd.notna(r0["lat"]):
            om = self.markets[other]
            o_inp = {c: r0[c] for c in ["lat", "lon", "rooms", "area_m2", "floor", "total_floors", "district"]}
            o_inp.update({c: bool(r0[c]) for c in FLAGS if c in r0})
            if isinstance(r0.get("description"), str):
                o_inp["description"] = r0["description"]
            o_fair = float(np.exp(om.fair_log(om.make_row(o_inp))[0]))
            nightly, monthly = (fair, o_fair) if market == "daily" else (o_fair, fair)
            res["other_market"] = {"market": other, "fair_price": round(o_fair, -1),
                                   "nights_to_match_month": round(monthly / nightly, 1)}
        return _clean(res)

    def owner(self, inp, occupancy=0.6, nights_per_month=30):
        # daily vs monthly for an owner: expected daily income at an occupancy vs the fair monthly rent
        d = self.markets["daily"]
        m = self.markets["monthly"]
        nightly = float(np.exp(d.fair_log(d.make_row(inp))[0]))
        monthly = float(np.exp(m.fair_log(m.make_row(inp))[0]))
        daily_income = nightly * nights_per_month * occupancy
        return _clean({
            "fair_nightly": round(nightly, -1), "fair_monthly": round(monthly, -1),
            "occupancy": occupancy, "daily_income_month": round(daily_income, -1),
            "break_even_occupancy": round(monthly / (nightly * nights_per_month), 3),
            # what to ask: below the "good deal" line it books fast, above "overpriced" it looks expensive
            "ask_nightly": d.bands(nightly), "ask_monthly": m.bands(monthly),
            "better": "daily" if daily_income > monthly else "monthly",
            "difference_month": round(daily_income - monthly, -1),
            "note": "Daily income is before cleaning, utilities, platform fees and the owner's time.",
        })

    def map_points(self, market, verdict=None, limit=10000):
        df = self.markets[market].listings.dropna(subset=["lat", "lon"])
        if verdict:
            df = df[df["verdict"] == verdict]
        cols = ["listing_id", "url", "title", "district", "address", "price", "fair_price", "vs_fair_pct", "verdict",
                "lat", "lon", "rooms", "area_m2", "floor", "total_floors", "n_photos"] + RATING_COLS
        return _clean(df[[c for c in cols if c in df.columns]].head(limit).to_dict("records"))


LANDMARK_NAMES = {k: v[0] for k, v in LANDMARKS.items()}
RATING_LABELS = {f"tr_{g}": spec["label"] for g, spec in RATING_GROUPS.items()}
RATING_WEIGHTS = {f"tr_{g}": spec["weight"] for g, spec in RATING_GROUPS.items()}
