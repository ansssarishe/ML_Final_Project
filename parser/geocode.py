"""
Add latitude/longitude to the parsed Krisha CSV using OpenStreetMap's free Nominatim service.

Usage:
    python geocode.py listings.csv listings_geo.csv

- Nominatim's rules: max 1 request per second and a real User-Agent. The script follows them,
  so ~2,000 unique addresses take about 35 minutes. Put your email in USER_AGENT below.
- Results are cached in geocode_cache.json, so re-runs (and next week's snapshot) only look up
  new addresses.
- If a full address isn't found, it retries with just the street name + district,
  and marks how precise the match was in the column `geo_precision`.
"""
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

USER_AGENT = "almaty-housing-student-project (ansar.anas.2005@gmail.com)"   # <- change this
CACHE_FILE = Path("geocode_cache.json")
URL = "https://nominatim.openstreetmap.org/search"
# rough box around Almaty, so results from other cities are rejected
ALMATY_BOX = dict(lat_min=43.10, lat_max=43.45, lon_min=76.70, lon_max=77.15)


def normalise(addr):
    a = addr or ""
    a = re.sub(r"\bмкр\.?\s*№?\s*", "микрорайон ", a)
    a = re.sub(r"\bул\.?\s*", "", a)
    a = re.sub(r"\s+к\.?\s*\d+\b|к\d+\b", "", a, flags=re.IGNORECASE)   # drop корпус suffixes like "К. 5"
    return a.strip(" ,")


def query(q, session):
    r = session.get(URL, params={"q": q, "format": "json", "limit": 1,
                                 "countrycodes": "kz", "accept-language": "ru"}, timeout=20)
    time.sleep(1.1)
    if r.status_code != 200 or not r.json():
        return None
    lat, lon = float(r.json()[0]["lat"]), float(r.json()[0]["lon"])
    b = ALMATY_BOX
    if not (b["lat_min"] <= lat <= b["lat_max"] and b["lon_min"] <= lon <= b["lon_max"]):
        return None
    return lat, lon


def geocode(street_address, district, session, cache):
    key = f"{street_address}|{district}"
    if key in cache:
        return cache[key]
    addr = normalise(street_address)
    street_only = re.sub(r"\s+\d+\S*$", "", addr)       # "Розыбакиева 320" -> "Розыбакиева"
    attempts = [(f"{addr}, Алматы", "house"),
                (f"{street_only}, {district} район, Алматы", "street"),
                (f"{district} район, Алматы", "district")]
    result = {"lat": None, "lon": None, "geo_precision": None}
    for q, precision in attempts:
        if not q.strip(", ").replace("Алматы", "").strip(" ,"):
            continue
        hit = query(q, session)
        if hit:
            result = {"lat": hit[0], "lon": hit[1], "geo_precision": precision}
            break
    cache[key] = result
    return result


def main(inp, out):
    df = pd.read_csv(inp)
    cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    pairs = df[["street_address", "district"]].drop_duplicates().fillna("")
    for n, (addr, dist) in enumerate(pairs.itertuples(index=False), 1):
        geocode(addr, dist, session, cache)
        if n % 25 == 0:
            CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(f"{n}/{len(pairs)} addresses done")
    CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    geo = df.apply(lambda r: pd.Series(cache.get(f"{r['street_address'] if pd.notna(r['street_address']) else ''}|"
                                                 f"{r['district'] if pd.notna(r['district']) else ''}", {})), axis=1)
    df = pd.concat([df, geo], axis=1)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(df["geo_precision"].value_counts(dropna=False))
    print(f"Saved {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
