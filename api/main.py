# RentScope Almaty api: fair price + verdict for a rental listing (daily or monthly)
# run: uvicorn api.main:app --reload     docs: http://localhost:8000/docs
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Literal, Optional

import requests
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.paste import parse_listing
from src.predict import Engine, MARKETS
from src.tracking import fetch_champions

engine: Optional[Engine] = None
Market = Literal["daily", "monthly"]
ALMATY_BOX = (43.10, 43.45, 76.70, 77.15)          # lat_min, lat_max, lon_min, lon_max


@asynccontextmanager
async def lifespan(app):
    load_engine()
    yield


def load_engine():
    # champion models from the MLflow registry when the server runs (run.py), else models/<market>/
    global engine
    try:
        dirs = fetch_champions(MARKETS)
    except Exception as e:                           # registry broken / unreachable: still serve models/
        print("MLflow: could not load champions:", e)
        dirs = {}
    engine = Engine(dirs)
    print("models:", {m: mk.source for m, mk in engine.markets.items()})
    return {m: mk.source for m, mk in engine.markets.items()}


app = FastAPI(title="RentScope Almaty API",
              description="Is this Almaty rental fairly priced? Fair price, verdict and reasons for daily "
                          "(tourist) and monthly (resident) rentals, trained on Krisha.kz listings.",
              version="1.0", lifespan=lifespan)


class Flat(BaseModel):
    lat: Optional[float] = Field(None, description="latitude; or give `address` instead")
    lon: Optional[float] = None
    address: Optional[str] = Field(None, examples=["Абая 150"], description="street and house number in Almaty")
    rooms: float = Field(..., ge=1, le=10)
    area_m2: float = Field(..., ge=8, le=500)
    floor: Optional[float] = Field(None, ge=1)
    total_floors: Optional[float] = Field(None, ge=1)
    district: Optional[str] = Field(None, description="Krisha district name; guessed from neighbours if empty")
    seller_type: Optional[Literal["owner", "specialist", "company"]] = None
    n_photos: Optional[float] = None
    is_studio: bool = False
    kw_furnished: bool = False
    kw_new_renovation: bool = False
    kw_new_building: bool = False
    kw_residential_complex: bool = False
    kw_mountain_view: bool = False
    # more description flags (set by the "paste the listing" mode; the form only shows the ones above)
    kw_unfurnished: bool = False
    kw_brick: bool = False
    kw_panel: bool = False
    kw_monolith: bool = False
    kw_deposit: bool = False
    kw_no_commission: bool = False
    kw_near_metro: bool = False
    description: Optional[str] = Field(None, max_length=10000,
                                       description="the listing text (optional, Russian as on Krisha); "
                                                   "makes the estimate more accurate")


class EvaluateRequest(Flat):
    market: Market = "daily"
    price: Optional[float] = Field(None, gt=0, description="asking price: ₸ per night (daily) or per month")


class LinkRequest(BaseModel):
    url: str = Field(..., examples=["https://krisha.kz/a/show/1013206947"])


class PasteRequest(BaseModel):
    text: str = Field(..., min_length=20, max_length=20000,
                      description="the text of a Krisha listing, copied from the browser (select all, copy)")


class OwnerRequest(Flat):
    occupancy: float = Field(0.6, gt=0, le=1, description="share of nights booked when renting daily")


def in_almaty(lat, lon):
    a, b, c, d = ALMATY_BOX
    return a <= lat <= b and c <= lon <= d


def geocode_2gis(address):
    # 2GIS knows Almaty addresses better (microdistricts); only used when TWOGIS_API_KEY is set
    key = os.environ.get("TWOGIS_API_KEY")
    if not key:
        return None
    try:
        r = requests.get("https://catalog.api.2gis.com/3.0/items/geocode", timeout=15,
                         params={"q": address, "fields": "items.point", "point": "76.945,43.238",
                                 "radius": 40000, "page_size": 1, "key": key})
        for it in (r.json().get("result") or {}).get("items") or []:
            p = it.get("point") or {}
            if p and in_almaty(p["lat"], p["lon"]):
                return p["lat"], p["lon"]
    except (requests.RequestException, ValueError, KeyError):
        pass
    return None


def geocode_osm(address):
    try:
        r = requests.get("https://nominatim.openstreetmap.org/search", timeout=20,
                         headers={"User-Agent": "rentscope-almaty-student-project"},
                         params={"q": f"{address}, Алматы", "format": "json", "limit": 1, "countrycodes": "kz"})
        hits = r.json()
    except (requests.RequestException, ValueError):
        return None
    if hits:
        lat, lon = float(hits[0]["lat"]), float(hits[0]["lon"])
        if in_almaty(lat, lon):
            return lat, lon
    return None


@lru_cache(maxsize=2000)
def geocode(address):
    # 2GIS first, then OpenStreetMap; the same address is looked up only once while the api runs
    hit = geocode_2gis(address) or geocode_osm(address)
    if hit is None:
        raise HTTPException(404, f"Could not find '{address}' in Almaty. Try 'street house', e.g. 'Абая 150'.")
    return hit


def flat_dict(req: Flat):
    d = req.model_dump()
    if d["lat"] is None or d["lon"] is None:
        if not d.get("address"):
            raise HTTPException(422, "Give lat/lon or an address.")
        d["lat"], d["lon"] = geocode(d["address"])
    if d["district"] and engine is not None:
        known = set(engine.info()["monthly" if "monthly" in engine.markets else "daily"]["districts"] or [])
        if d["district"] not in known:
            d["district"] = None
    return d


@app.get("/")
def root():
    return {"service": "RentScope Almaty", "status": "ok", "docs": "/docs",
            "markets": list(engine.markets) if engine else [],
            "models": {m: mk.source for m, mk in engine.markets.items()} if engine else {}}


@app.post("/reload")
def reload():
    """Load the current champion models (after a retrain) without restarting the api."""
    return {"loaded": load_engine()}


@app.get("/model-info")
def model_info():
    return engine.info()


@app.post("/evaluate")
def evaluate(req: EvaluateRequest):
    """Fair price, fair range, verdict (good deal / fair price / overpriced / suspicious), the reasons behind
    the price, the area for a visitor, 5 comparable listings and the same flat in the other market."""
    if req.market not in engine.markets:
        raise HTTPException(404, f"No model for {req.market}")
    return engine.evaluate(req.market, inp=flat_dict(req))


@app.post("/evaluate-link")
def evaluate_link(req: LinkRequest):
    """Verdict for a Krisha listing that is in the dataset (out-of-fold fair price: the model never saw it)."""
    market, row = engine.find_listing(req.url)
    if row is None:
        raise HTTPException(404, "This listing is not in the dataset. Enter its details instead.")
    return engine.evaluate(market, listing=row)


@app.post("/parse-listing")
def parse(req: PasteRequest):
    """Read a pasted Krisha listing: market, rooms, area, floor, price, district, address, description and the
    keyword flags. `missing` lists what could not be found. Nothing is downloaded."""
    return parse_listing(req.text)


@app.post("/owner")
def owner(req: OwnerRequest):
    """For a flat owner: expected income renting daily (at the given occupancy) vs fair monthly rent."""
    if not {"daily", "monthly"} <= set(engine.markets):
        raise HTTPException(404, "Both daily and monthly models are needed.")
    return engine.owner(flat_dict(req), occupancy=req.occupancy)


@app.get("/listings")
def listings(market: Market = "daily",
             verdict: Optional[Literal["good deal", "fair price", "overpriced", "suspicious"]] = None,
             limit: int = Query(10000, ge=1, le=10000)):
    """All scored listings with coordinates (for the map)."""
    return engine.map_points(market, verdict, limit)
