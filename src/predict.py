# everything the api needs for one flat: fair price, verdict, reasons, facts about the area, similar listings
import json
import re

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from .location import EARTH_KM, PROJECT, RATING, RATING_COLS, location_features, make_tree, tourist_rating
from .tracking import download_champion

CAT = ["district", "seller_type"]
FLAGS = ["is_studio", "kw_furnished", "kw_unfurnished", "kw_new_renovation", "kw_new_building",
         "kw_residential_complex", "kw_brick", "kw_panel", "kw_monolith", "kw_deposit", "kw_no_commission",
         "kw_near_metro", "kw_mountain_view"]

# 59 features are too many to show, so they are joined into reasons that a person understands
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
    "Business centre": ["pt_business_min", "car_business_min"],
    "Furnishing and renovation": ["kw_furnished", "kw_unfurnished", "kw_new_renovation", "kw_new_building",
                                  "kw_residential_complex", "kw_brick", "kw_panel", "kw_monolith",
                                  "kw_mountain_view", "kw_near_metro"],
    "What the description says": ["text_price"],
    "Listing and seller": ["n_photos", "desc_len", "seller_type", "is_promoted", "has_label",
                           "listings_in_building", "kw_deposit", "kw_no_commission"],
}
FLAG_NAMES = {"kw_furnished": "furnished", "kw_unfurnished": "unfurnished", "kw_new_renovation": "new renovation",
              "kw_new_building": "new building", "kw_residential_complex": "residential complex",
              "kw_mountain_view": "mountain view"}
AREA = RATING_COLS + ["district", "dist_center_km", "dist_metro_km", "dist_top_sight_km", "dist_airport_km",
                      "n_sights_1km", "n_nightlife_1km", "tg_food_1km", "tg_food_rating", "tg_local_food_1km",
                      "tg_hotels_1km", "pt_center_min", "pt_station_min", "walk_center_min", "car_airport_min",
                      "car_medeu_min", "pm25_year"]


def show(text, *values):
    # puts the values into the text, empty if some value is unknown
    return "" if any(pd.isna(v) for v in values) else text.format(*values)


def reason_details(flat):
    # a short fact about the flat for every reason
    flags = [name for col, name in FLAG_NAMES.items() if flat[col]]
    return {
        "Size": show("{:.0f} m², {:.0f} room(s)", flat["area_m2"], flat["rooms"]),
        "Floor": show("floor {:.0f} of {:.0f}", flat["floor"], flat["total_floors"]) or "floor unknown",
        "District": flat["district"],
        "Position in the city": show("{:.1f} km from the centre", flat["dist_center_km"]),
        "Metro": show("nearest station {:.1f} km", flat["dist_metro_km"]),
        "Cafés and local food": show("{:.0f} cafés and restaurants within 1 km, {:.0f} with Kazakh cuisine",
                                     flat["tg_food_1km"], flat["tg_local_food_1km"]),
        "Restaurant ratings nearby": show("{:.1f} ★ on average in 2GIS", flat["tg_food_rating"]),
        "Sights nearby": show("{:.0f} within 1 km, main sights {:.1f} km", flat["n_sights_1km"],
                              flat["dist_top_sight_km"]),
        "Tourist area (hotels, bars)": show("{:.0f} hotels and {:.0f} bars within 1 km", flat["tg_hotels_1km"],
                                            flat["n_nightlife_1km"]),
        "Malls and parks": show("mall {:.1f} km, park {:.1f} km", flat["dist_mall_km"], flat["dist_park_km"]),
        "Air quality": show("PM2.5 ≈ {:.0f} µg/m³ (yearly)", flat["pm25_year"]),
        "Airport": show("{:.0f} min by car", flat["car_airport_min"]),
        "Travel time to the centre": show("{:.0f} min by public transport", flat["pt_center_min"]),
        "Mountains (Medeu)": show("{:.0f} min by car", flat["car_medeu_min"]),
        "Railway station": show("{:.0f} min by public transport", flat["pt_station_min"]),
        "Business centre": show("Esentai: {:.0f} min by car", flat["car_business_min"]),
        "Furnishing and renovation": ", ".join(flags) or "nothing special mentioned",
        "What the description says": "words from the listing text" if pd.notna(flat["text_price"])
                                     else "no description, a typical one is assumed",
        "Listing and seller": show("{:.0f} photos, seller: {}", flat["n_photos"], flat["seller_type"]),
    }


class Market:
    # the model and the listings of one market (daily or monthly)
    def __init__(self, name):
        champion = download_champion(name)
        if champion:
            folder, version = champion
            self.source = f"MLflow, version {version}"
        else:
            folder, self.source = PROJECT / "models" / name, "models folder"
        self.model = joblib.load(folder / "model.joblib")
        self.text = joblib.load(folder / "text.joblib")
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.listings = pd.read_csv(folder / "listings.csv")
        self.on_map = self.listings.dropna(subset=["lat", "lon"]).reset_index(drop=True)
        self.tree = make_tree(self.on_map)

    def nearest(self, lat, lon, k):
        dist, idx = self.tree.query(np.radians([[lat, lon]]), k=k)
        return self.on_map.iloc[idx[0]].assign(distance_km=dist[0] * EARTH_KM)

    def make_flat(self, inp):
        # one row with all model features for a new flat
        flat = {c: inp.get(c) for c in ["lat", "lon", "rooms", "area_m2", "floor", "total_floors"]}
        flat = {c: np.nan if v is None else float(v) for c, v in flat.items()}
        floor, total = flat["floor"], flat["total_floors"]
        flat["floor_ratio"] = floor / total
        flat["is_first_floor"] = np.nan if np.isnan(floor) else float(floor == 1)
        flat["is_last_floor"] = np.nan if np.isnan(total) else float(floor == total)
        flat["is_highrise"] = np.nan if np.isnan(total) else float(total >= 9)
        flat.update({c: bool(inp.get(c)) for c in FLAGS})
        flat.update(is_promoted=False, has_label=False)
        flat.update(self.meta["defaults"])

        description = (inp.get("description") or "").strip()
        flat["text_price"] = np.nan
        if description:
            flat["desc_len"] = len(description)
            flat["text_price"] = self.text.predict([description])[0]

        flat.update(location_features([flat["lat"]], [flat["lon"]]).iloc[0])
        # elevation and district are taken from the closest listings
        near = self.nearest(flat["lat"], flat["lon"], 8)
        weight = 1 / np.maximum(near["distance_km"], 0.05) ** 2
        flat["elevation_m"] = (weight * near["elevation_m"]).sum() / weight.sum()
        flat["district"] = inp.get("district") or near["district"].mode()[0]
        flat["seller_type"] = inp.get("seller_type") or "owner"

        df = pd.DataFrame([flat])
        return df.join(tourist_rating(df))

    def fair_price(self, df):
        return float(np.exp(self.model.predict(df[self.meta["numeric"] + CAT])[0]))

    def price_limits(self, fair):
        # asking prices where the verdict changes
        return {name: round(fair * np.exp(limit), -1) for name, limit in self.meta["limits"].items()}

    def verdict(self, price, fair):
        r, limits = np.log(price / fair), self.meta["limits"]
        if r <= limits["suspicious"]:
            return "suspicious"
        if r <= limits["good"]:
            return "good deal"
        return "fair price" if r < limits["overpriced"] else "overpriced"

    def reasons(self, df, top=6):
        # SHAP values from XGBoost: how much every feature moves log(price)
        pre, model = self.model.named_steps["pre"], self.model.named_steps["model"]
        X = pre.transform(df[self.meta["numeric"] + CAT])
        shap = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0, :-1]

        effect = dict.fromkeys(REASONS, 0)
        for column, value in zip(pre.get_feature_names_out(), shap):
            # "num__missingindicator_floor" -> "floor", "cat__district_Медеуский" -> "district"
            name = column.split("__")[1].replace("missingindicator_", "")
            for cat in CAT:
                if name.startswith(cat):
                    name = cat
            for reason, features in REASONS.items():
                if name in features:
                    effect[reason] += value

        details = reason_details(df.iloc[0])
        biggest = sorted(effect, key=lambda reason: abs(effect[reason]), reverse=True)[:top]
        return [{"reason": reason, "detail": details[reason],
                 "effect_pct": round((np.exp(effect[reason]) - 1) * 100, 1)} for reason in biggest]

    def similar(self, flat, k=5):
        # the closest listings with the same number of rooms
        near = self.nearest(flat["lat"], flat["lon"], 300)
        near = near[near["in_training"] & (near["listing_id"] != flat.get("listing_id"))]
        same_rooms = near[(near["rooms"] == flat["rooms"]) & (near["distance_km"] < 3)]
        if len(same_rooms) < k:
            same_rooms = near[(near["rooms"] - flat["rooms"]).abs() <= 1]
        cols = ["url", "title", "price", "fair_price", "verdict", "distance_km"]
        return same_rooms.head(k)[cols].to_dict("records")

    def how_sure(self, flat):
        # the usual error for flats like this one
        rooms = "4+" if flat["rooms"] >= 4 else str(int(flat["rooms"]))
        error = self.meta["error_by_rooms"][rooms]
        notes = []
        if flat["rooms"] >= 3:
            notes.append("Big flats are harder to price.")
        district_error = self.meta["error_by_district"].get(flat["district"], 0)
        if district_error > error + 3:
            error = district_error
            notes.append(f"In this district ({flat['district']}) the error is higher than usual.")
        if pd.isna(flat["text_price"]):
            notes.append("With the listing text the estimate would be more accurate.")
        level = "high" if error <= 15 else "medium" if error <= 22 else "low"
        return {"level": level, "typical_error_pct": error, "notes": notes}


class Engine:
    def __init__(self):
        self.markets = {name: Market(name) for name in ["daily", "monthly"]}

    def info(self):
        out = {}
        for name, market in self.markets.items():
            keys = ["unit", "snapshot", "trained_at", "n_train", "n_buildings", "limits_pct", "test_scores",
                    "districts"]
            out[name] = {k: market.meta[k] for k in keys}
            out[name]["price_range"] = market.listings["price"].quantile([0.02, 0.98]).tolist()
            out[name]["source"] = market.source
        out["rating_parts"] = {part: {"label": label, "weight": weight}
                               for part, (label, weight, features) in RATING.items()}
        return out

    def find_listing(self, url):
        # a listing from our dataset by its link or id
        number = re.search(r"\d{6,}", str(url))
        for name, market in self.markets.items():
            if number:
                row = market.listings[market.listings["listing_id"] == int(number.group())]
                if len(row):
                    return name, row
        return None, None

    def evaluate(self, market, inp):
        # a new flat from the form or from pasted text
        m = self.markets[market]
        df = m.make_flat(inp)
        return self.result(market, df, m.fair_price(df), inp.get("price"))

    def evaluate_listing(self, market, row):
        # a listing from the dataset: its fair price was calculated without this building (src/train.py)
        flat = row.iloc[0]
        res = self.result(market, row, flat["fair_price"], flat["price"])
        res["listing"] = {c: flat[c] for c in ["url", "title", "address"]}
        return res

    def result(self, market, df, fair, price):
        m = self.markets[market]
        flat = df.iloc[0]
        res = {
            "market": market,
            "fair_price": round(fair, -1),
            "limits": m.price_limits(fair),
            "price": price,
            "verdict": m.verdict(price, fair) if price else None,
            "vs_fair_pct": round((price / fair - 1) * 100, 1) if price else None,
            "how_sure": m.how_sure(flat),
            "reasons": m.reasons(df),
            "area": {c: flat[c] for c in AREA},
            "similar": [],
        }
        if pd.notna(flat["lat"]):
            res["similar"] = m.similar(flat)
            # the same flat in the other market
            other = "monthly" if market == "daily" else "daily"
            other_market = self.markets[other]
            same = {c: v for c, v in flat.items() if pd.notna(v) and c in
                    ["lat", "lon", "rooms", "area_m2", "floor", "total_floors", "district", "description"] + FLAGS}
            other_fair = other_market.fair_price(other_market.make_flat(same))
            nightly, monthly = (fair, other_fair) if market == "daily" else (other_fair, fair)
            res["other_market"] = {"market": other, "fair_price": round(other_fair, -1),
                                   "nights_in_month_price": round(monthly / nightly, 1)}
        return res

    def owner(self, inp, occupancy):
        # what is better for an owner: rent by the night or by the month
        daily, monthly = self.markets["daily"], self.markets["monthly"]
        night_price = daily.fair_price(daily.make_flat(inp))
        month_price = monthly.fair_price(monthly.make_flat(inp))
        daily_income = night_price * 30 * occupancy
        return {
            "fair_nightly": round(night_price, -1),
            "fair_monthly": round(month_price, -1),
            "daily_income": round(daily_income, -1),
            "better": "daily" if daily_income > month_price else "monthly",
            "difference": round(abs(daily_income - month_price), -1),
            "break_even": round(month_price / (night_price * 30), 3),
            "limits_nightly": daily.price_limits(night_price),
            "limits_monthly": monthly.price_limits(month_price),
        }

    def map_points(self, market):
        cols = ["url", "title", "district", "price", "fair_price", "vs_fair_pct", "verdict", "lat", "lon", "rooms",
                "area_m2", "tourist_rating"]
        return self.markets[market].on_map[cols].to_dict("records")
