# cleans the listings and adds the features -> data/features/daily_<date>.csv and monthly_<date>.csv
# usage: python src/features.py
import json

import numpy as np
import pandas as pd

from location import EXTERNAL, PROJECT, elevations, location_features, save_rating_percentiles, tourist_rating

SNAPSHOT = "2026-11-28"


def better_addresses(df):
    # OpenStreetMap found some addresses only as "somewhere in the district", 2GIS knew most of them
    found = json.loads((EXTERNAL / "twogis_geocode.json").read_text(encoding="utf-8"))
    keys = df["street_address"].fillna("") + "|" + df["district"].fillna("")
    for i in df.index[~df["geo_precision"].isin(["house", "street"])]:
        hit = found.get(keys[i])
        if hit and hit["lat"]:
            df.loc[i, ["lat", "lon", "geo_precision"]] = [hit["lat"], hit["lon"], hit["geo_precision"]]
    return df


def clean(df):
    n = len(df)
    df = df.dropna(subset=["price", "area_m2", "rooms"])
    df = df[~df["kw_dorm_or_room"].astype(bool)]             # one room in a flat is another product
    df = df[df["area_m2"].between(8, 500)]
    # one flat is often posted by several agents
    df = df.drop_duplicates(subset=["street_address", "district", "rooms", "area_m2", "floor", "price"]).copy()
    df.loc[df["floor"] > df["total_floors"], ["floor", "total_floors"]] = np.nan      # typo

    # very low and very high prices per m2 are mostly typos: not used for training, but still get a verdict
    price_m2 = df["price"] / df["area_m2"]
    df["in_training"] = price_m2.between(*price_m2.quantile([0.01, 0.99]))
    print(f"{n} listings -> {len(df)} after cleaning, {(~df['in_training']).sum()} with extreme prices")
    return df


def add_features(df):
    df["price_per_m2"] = df["price"] / df["area_m2"]
    df["log_price"] = np.log(df["price"])
    df["floor_ratio"] = df["floor"] / df["total_floors"]
    df["is_first_floor"] = (df["floor"] == 1).astype(float).where(df["floor"].notna())
    df["is_last_floor"] = (df["floor"] == df["total_floors"]).astype(float).where(df["total_floors"].notna())
    df["is_highrise"] = (df["total_floors"] >= 9).astype(float).where(df["total_floors"].notna())
    df["desc_len"] = df["description"].fillna("").str.len()
    df["has_label"] = df["label"].notna()
    same_building = df.groupby(["street_address", "district"], dropna=False)["listing_id"]
    df["listings_in_building"] = same_building.transform("count")

    # if only the district is known, the coordinates are not real, so location features stay empty
    exact = df["geo_precision"].isin(["house", "street"])
    df.loc[~exact, ["lat", "lon"]] = np.nan
    places = location_features(df.loc[exact, "lat"], df.loc[exact, "lon"])
    places["elevation_m"] = elevations(zip(df.loc[exact, "lat"], df.loc[exact, "lon"]))
    places.index = df.index[exact]
    return df.join(places)


data = {}
for group in ["daily", "monthly"]:
    print(group)
    raw = pd.read_csv(PROJECT / "data" / "processed" / group / f"listings_{SNAPSHOT}_geo.csv")
    data[group] = add_features(clean(better_addresses(raw)))

# daily and monthly listings together, so both use the same scale
save_rating_percentiles(pd.concat(data.values()))

for group, df in data.items():
    df = df.join(tourist_rating(df))
    df.to_csv(PROJECT / "data" / "features" / f"{group}_{SNAPSHOT}.csv", index=False, encoding="utf-8-sig")
    print(f"saved {len(df)} {group} listings, median tourist rating {df['tourist_rating'].median():.1f}")
