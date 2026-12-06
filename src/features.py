# cleans the geocoded listings and adds location features
# usage: python src/features.py   ->  data/features/<daily|monthly>_<date>.csv
#
# cleaning: drop empty rows, rooms in a flat / dorms, weird areas, the same flat posted twice.
# extreme price per m2 (outside 1-99 percentile) stays in the file with in_training = False,
# so the model is not trained on typos but they still get scored (that is how "suspicious" works)
#
# location features (open data, downloaded once into data/external/):
#   dist_center_km, dist_metro_km, dist_mall_km, dist_park_km, n_food_500m  (openstreetmap)
#   elevation_m (srtm 30m), pm25_year / pm25_winter (openaq, idw of 5 nearest stations)
# tourist features (src/location.py): sights, local-cuisine places, nightlife and hotels within 1 km,
#   distance to the main sights / Medeu / the airport, and a 0-100 tourist_score
# 2GIS (if collect/twogis.py was run): better coordinates for district-level addresses, and per 1 km cell
#   cafés/restaurants + rating, Kazakh-cuisine places, hotels + rating (tg_* columns)
# listings geocoded only to the district centre get NaN here, their coordinates are not real
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from location import (TOURIST_COLS, apply_twogis_geocodes, elevations, fit_score_reference, layer_counts,
                      location_features, tourist_rating)

PROJECT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- cleaning
def clean(df, group):
    n0 = len(df)
    df = df.dropna(subset=["price", "area_m2", "rooms"]).copy()
    df = df[~df["kw_dorm_or_room"].astype(bool)]
    df = df[(df["area_m2"] >= 8) & (df["area_m2"] <= 500)]
    n1 = len(df)
    # the same flat posted by several agents: identical building, rooms, area, floor and price
    df = df.drop_duplicates(subset=["street_address", "district", "rooms", "area_m2", "floor", "price"])
    n2 = len(df)
    # floor above the number of floors is a typo
    bad = df["total_floors"].notna() & (df["floor"] > df["total_floors"])
    df.loc[bad, ["floor", "total_floors"]] = np.nan

    ppm = df["price"] / df["area_m2"]
    lo, hi = ppm.quantile([0.01, 0.99])
    df["in_training"] = ppm.between(lo, hi)
    print(f"[{group}] {n0} rows -> {n1} after dropping empty/room/dorm/odd-area -> {n2} after removing "
          f"repeat posts; {(~df['in_training']).sum()} extreme prices kept but excluded from training "
          f"(price per m² outside {lo:,.0f}–{hi:,.0f} ₸)")
    return df


# ---------------------------------------------------------------- features
def add_features(df):
    df = df.copy()
    df["price_per_m2"] = df["price"] / df["area_m2"]
    df["log_price"] = np.log(df["price"])
    df["floor_ratio"] = df["floor"] / df["total_floors"]
    df["is_first_floor"] = (df["floor"] == 1).astype(float).where(df["floor"].notna())
    df["is_last_floor"] = (df["floor"] == df["total_floors"]).astype(float).where(df["total_floors"].notna())
    df["is_highrise"] = (df["total_floors"] >= 9).astype(float).where(df["total_floors"].notna())
    df["desc_len"] = df["description"].fillna("").str.len()
    df["has_label"] = df["label"].notna()
    # how many listings sit in the same building (big residential complexes / apartment-hotels)
    df["listings_in_building"] = df.groupby(["street_address", "district"], dropna=False)["listing_id"] \
                                   .transform("count")

    precise = df["geo_precision"].isin(["house", "street"]).to_numpy()
    lat = np.where(precise, df["lat"], 0.0)
    lon = np.where(precise, df["lon"], 0.0)
    feats = location_features(lat, lon)
    feats["elevation_m"] = elevations(zip(lat, lon))
    for name in feats.columns:
        df[name] = np.where(precise, feats[name].to_numpy(), np.nan)
    df.loc[~precise, ["lat", "lon"]] = np.nan
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="2026-11-28")
    ap.add_argument("--groups", nargs="+", default=["daily", "monthly"])
    a = ap.parse_args()
    out_dir = PROJECT / "data" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("  open data:", ", ".join(f"{n} {name}" for name, n in layer_counts().items()))
    frames = {}
    for group in a.groups:
        src = PROJECT / "data" / "processed" / group / f"listings_{a.snapshot}_geo.csv"
        frames[group] = add_features(clean(apply_twogis_geocodes(pd.read_csv(src)), group))
    # tourist rating: percentiles over the listings of all groups, so daily and monthly use the same scale
    ref = fit_score_reference(pd.concat(frames.values(), ignore_index=True))
    print("  tourist rating inputs:", {g: cols for g, cols in ref["groups"].items()})
    for group, df in frames.items():
        rating = tourist_rating(df, ref)
        for col in rating.columns:
            df[col] = rating[col]
        df["tourist_score"] = df["tourist_rating"] * 10     # older name, 0-100
        out = out_dir / f"{group}_{a.snapshot}.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"  [{group}] tourist features filled for {df[TOURIST_COLS[0]].notna().sum()} rows, "
              f"median tourist rating {df['tourist_rating'].median():.1f} / 10")
        print(f"  saved {len(df)} rows -> {out.relative_to(PROJECT)}\n")


if __name__ == "__main__":
    main()
