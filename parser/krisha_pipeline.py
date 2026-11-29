"""
Krisha.kz pipeline: parse saved search-result pages -> CSV -> add coordinates (OpenStreetMap Nominatim).

Usage (from the project folder):
    python parser/krisha_pipeline.py data/raw_pages/2026-11-28 data/processed/listings_2026-11-28.csv --snapshot 2026-11-28
    python parser/krisha_pipeline.py ... --no-geocode      # parse only, skip coordinates

Steps:
1. Parse every saved .html page in the folder (rent and sale; section and page are read from the page),
   drop promoted listings that repeat across pages.
2. Geocode each unique (street address, district) via Nominatim: max 1 request/second, results cached in
   geocode_cache.json in the project folder, so re-runs and next week's snapshot only look up new addresses.
   Adds lat, lon and geo_precision (house / street / district).
3. Save one CSV (utf-8-sig, so Excel shows Cyrillic correctly).
"""
import argparse
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

PROJECT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- settings
USER_AGENT = "almaty-housing-student-project (ansar.anas.2005@gmail.com)"
CACHE_FILE = PROJECT / "geocode_cache.json"

# ================================================================ 1. PARSING
MONTHS = {"янв": 1, "фев": 2, "мар": 3, "апр": 4, "мая": 5, "май": 5, "июн": 6,
          "июл": 7, "авг": 8, "сен": 9, "окт": 10, "ноя": 11, "дек": 12}

# keyword flags from the description text (lower-case, Russian)
TEXT_FLAGS = {
    "furnished":      r"меблир|с мебелью",
    "unfurnished":    r"без мебели",
    "new_renovation": r"евроремонт|свеж\w* ремонт|нов\w* ремонт|дизайнерск",
    "new_building":   r"новостро|нов\w* дом|сдан\w* в 20[12]\d",
    "residential_complex": r"\bжк\b|жил\w* комплекс",
    "brick":          r"кирпич",
    "panel":          r"панел",
    "monolith":       r"монолит",
    "dorm_or_room":   r"общежит|подселен|комнат\w* в квартире|сдается комната|сдаю комнату",
    "deposit":        r"депозит|залог",
    "no_commission":  r"без комисси|от хозя|собственник",
    "near_metro":     r"метро",
    "mountain_view":  r"вид на горы",
}

TITLE_RE = re.compile(
    r"(?:(?P<rooms>\d+)-комнатн\w*|(?P<studio>студи\w*))?.*?"
    r"(?P<area>\d+(?:[.,]\d+)?)\s*м²"
    r"(?:.*?(?P<floor>\d+)(?:/(?P<floors>\d+))?\s*этаж)?",
    re.IGNORECASE,
)


def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


def parse_number(text):
    digits = re.sub(r"[^\d]", "", text or "")
    return int(digits) if digits else None


def parse_date(text, snapshot):
    m = re.search(r"(\d{1,2})\s+([а-я]+)", (text or "").lower())
    if not m:
        return None
    day, mon = int(m.group(1)), MONTHS.get(m.group(2)[:3])
    if not mon:
        return None
    year = snapshot.year if mon <= snapshot.month else snapshot.year - 1
    return date(year, mon, day)


def rent_period(html, section):
    """'day' for посуточно pages, 'month' for помесячно, None for sale pages."""
    if section != "arenda":
        return None
    m = re.search(r"<title>(.*?)</title>", html, re.S)
    title = (m.group(1) if m else "").lower()
    if "посуточ" in title:
        return "day"
    if "помесяч" in title:
        return "month"
    return None          # unknown -> each card falls back to its price text ("за сутки" / "за месяц")


def page_meta(html):
    """Read the JSON Krisha embeds in the page: section, page number, promoted ids."""
    i = html.find("window.data = ")
    if i < 0:
        return {}
    try:
        data, _ = json.JSONDecoder().raw_decode(html[i + len("window.data = "):])
    except ValueError:
        return {}
    s = data.get("search", {})
    hot_ids = s.get("analytics", {}).get("hot", {}).get("ids", [])
    section = s.get("parameters", {}).get("section")
    return {
        "section": section,                                       # arenda / prodazha
        "rent_period": rent_period(html, section),                # day / month / None
        "category": s.get("parameters", {}).get("category"),     # kvartiry / doma ...
        "page": s.get("currentPage"),
        "hot_ids": {str(x) for x in hot_ids},
    }


def parse_card(card, meta, snapshot):
    row = {"listing_id": card.get("data-id")}
    row["url"] = f"https://krisha.kz/a/show/{row['listing_id']}"

    title = clean(card.select_one(".a-card__title").get_text()) if card.select_one(".a-card__title") else ""
    row["title"] = title
    m = TITLE_RE.search(title)
    if m:
        row["rooms"] = 1 if m.group("studio") else (int(m.group("rooms")) if m.group("rooms") else None)
        row["is_studio"] = bool(m.group("studio"))
        row["area_m2"] = float(m.group("area").replace(",", "."))
        row["floor"] = int(m.group("floor")) if m.group("floor") else None
        row["total_floors"] = int(m.group("floors")) if m.group("floors") else None

    price_el = card.select_one(".a-card__price")
    price_text = clean(price_el.get_text(" ")) if price_el else ""
    row["price"] = parse_number(price_text.split("за")[0])
    row["currency"] = "KZT" if "₸" in price_text else ("USD" if "$" in price_text else None)
    row["price_period"] = ("day" if "сутки" in price_text else
                           "month" if "месяц" in price_text else None)

    sub = card.select_one(".a-card__subtitle")
    subtitle = clean(sub.get_text()) if sub else ""
    row["location_text"] = subtitle
    dm = re.search(r"([А-ЯЁа-яё]+)\s+р-н", subtitle)
    row["district"] = dm.group(1) if dm else None
    # address = everything after the district part
    row["address"] = clean(re.sub(r"^[А-ЯЁа-яё]+\s+р-н,?", "", subtitle)) or None
    # "Абая 160/5 — Тургут Озала": street + house before the dash, cross-street/landmark after
    parts = re.split(r"\s+—\s+", row["address"] or "", maxsplit=1)
    row["street_address"] = parts[0] or None
    row["landmark"] = parts[1] if len(parts) > 1 else None

    desc_el = card.select_one(".a-card__text-preview")
    desc = clean(desc_el.get_text()) if desc_el else ""
    row["description"] = desc

    footer = card.select_one(".a-card__footer")
    fclass = " ".join(footer.get("class", [])) if footer else ""
    row["seller_type"] = ("owner" if "user-owner" in fclass else
                          "specialist" if "user-specialist" in fclass else
                          "company" if "user-company" in fclass else None)

    stats = [clean(x.get_text()) for x in card.select(".a-card__stats-item")]
    row["city"] = stats[0] if stats else None
    row["posted_date"] = parse_date(stats[1] if len(stats) > 1 else "", snapshot)

    img = card.select_one(".a-card__image")
    row["n_photos"] = int(img["data-nb"]) if img and img.get("data-nb", "").isdigit() else 0
    label = card.select_one(".a-card__label")
    row["label"] = clean(label.get_text()) if label else None   # e.g. "Срочно, торг"
    row["is_promoted"] = row["listing_id"] in meta.get("hot_ids", set()) or "tm-click-checked-hot-adv" in str(img)

    low = (title + " " + desc).lower()
    for name, pattern in TEXT_FLAGS.items():
        row[f"kw_{name}"] = bool(re.search(pattern, low))

    row["section"] = meta.get("section")
    row["rent_period"] = meta.get("rent_period") or row.get("price_period")
    row["category"] = meta.get("category")
    row["page"] = meta.get("page")
    row["snapshot_date"] = snapshot
    return row


def parse_folder(folder, snapshot):
    rows = []
    files = sorted(Path(folder).glob("*.htm*"))
    if not files:
        sys.exit(f"No .html files found in {folder}")
    for f in files:
        html = f.read_text(encoding="utf-8", errors="ignore")
        meta = page_meta(html)
        soup = BeautifulSoup(html, "lxml")
        cards = soup.select("div.a-card[data-id]")
        for card in cards:
            r = parse_card(card, meta, snapshot)
            r["source_file"] = f.name
            rows.append(r)
        print(f"{f.name}: {len(cards)} cards (section={meta.get('section')}, period={meta.get('rent_period')}, page={meta.get('page')})")
    df = pd.DataFrame(rows)
    before = len(df)
    # promoted cards repeat on every page -> keep one row per listing per snapshot
    df = df.drop_duplicates(subset=["listing_id", "section", "rent_period", "snapshot_date"])
    print(f"\n{before} cards -> {len(df)} unique listings")
    return df


# ================================================================ 2. GEOCODING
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


def add_coordinates(df):
    cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    pairs = df[["street_address", "district"]].fillna("").drop_duplicates()
    todo = [(a, d) for a, d in pairs.itertuples(index=False) if f"{a}|{d}" not in cache]
    print(f"\nGeocoding: {len(pairs)} unique addresses, {len(todo)} new "
          f"(~{len(todo) * 1.2 / 60:.0f} min at most), rest from cache")
    for n, (addr, dist) in enumerate(todo, 1):
        geocode(addr, dist, session, cache)
        if n % 25 == 0:
            CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(f"  {n}/{len(todo)} done")
    CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    keys = df["street_address"].fillna("") + "|" + df["district"].fillna("")
    geo = pd.DataFrame([cache.get(k, {"lat": None, "lon": None, "geo_precision": None}) for k in keys],
                       index=df.index)
    df = pd.concat([df.drop(columns=["lat", "lon", "geo_precision"], errors="ignore"), geo], axis=1)
    print(df["geo_precision"].value_counts(dropna=False).to_string())
    return df


# ================================================================ 3. RUN
def main():
    ap = argparse.ArgumentParser(description="Parse saved Krisha pages and add coordinates.")
    ap.add_argument("folder", help="folder with saved .html pages of one snapshot")
    ap.add_argument("output", help="output CSV path")
    ap.add_argument("--snapshot", default=str(date.today()), help="date the pages were saved (YYYY-MM-DD)")
    ap.add_argument("--no-geocode", action="store_true", help="skip the coordinates step")
    a = ap.parse_args()

    df = parse_folder(a.folder, date.fromisoformat(a.snapshot))
    print(df[["rooms", "area_m2", "floor", "total_floors", "price", "district", "seller_type"]]
          .notna().sum().rename("non-empty").to_string())
    if not a.no_geocode:
        if "example.com" in USER_AGENT:
            sys.exit("Put your email in USER_AGENT at the top of this file first (Nominatim's rule).")
        df = add_coordinates(df)

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.output, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(df)} rows -> {a.output}")


if __name__ == "__main__":
    main()
