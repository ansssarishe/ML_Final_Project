# RentScope Almaty: web app for tourists, newcomers and owners (talks to the api)
# run: streamlit run app/app.py      (the api must be running: uvicorn api.main:app)
import os

import altair as alt
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
VERDICT_STYLE = {   # colour, icon, one-line advice
    "good deal": ("#1a9850", "✅", "Cheaper than comparable flats. Check the photos and the host before booking."),
    "fair price": ("#4575b4", "👍", "In line with comparable flats nearby."),
    "overpriced": ("#d73027", "⚠️", "More expensive than comparable flats. Negotiate or look at the alternatives below."),
    "suspicious": ("#7b3294", "🚩", "Far below comparable flats: often a typo, a hidden problem or a scam. Be careful."),
}
MARKET_LABEL = {"daily": "Tourist stay (per night)", "monthly": "Long-term rent (per month)"}
UNIT = {"daily": " / night", "monthly": " / month"}
PARTS = ["tr_sights", "tr_food", "tr_transport", "tr_buzz", "tr_nature"]

st.set_page_config(page_title="RentScope Almaty", page_icon="🏙️", layout="wide")


# ---------------------------------------------------------------- api helpers
def call(method, path, **kw):
    try:
        r = requests.request(method, f"{API}{path}", timeout=60, **kw)
    except requests.RequestException:
        st.error(f"Cannot reach the RentScope API at {API}. Is it running?")
        st.stop()
    if r.status_code != 200:
        detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") \
            else r.text
        st.error(detail if isinstance(detail, str) else str(detail))
        return None
    return r.json()


@st.cache_data(ttl=600)
def model_info():
    return call("GET", "/model-info")


@st.cache_data(ttl=600)
def map_points(market):
    return pd.DataFrame(call("GET", "/listings", params={"market": market}))


@st.cache_data(ttl=600, show_spinner=False)
def listing_card(url):
    return call("POST", "/evaluate-link", json={"url": url})


def tenge(x, unit=""):
    return "—" if x is None or pd.isna(x) else f"{x:,.0f} ₸{unit}".replace(",", " ")


def hex_rgb(h, alpha=200):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [alpha]


def rating_rgb(x, alpha=200):
    # 0 -> red, 5 -> yellow, 10 -> green (same colours as the rating bars)
    if x is None or pd.isna(x):
        return [150, 150, 150, 120]
    red, yellow, green = (215, 48, 39), (254, 224, 139), (26, 152, 80)
    t = max(0.0, min(1.0, x / 10)) * 2
    a, b = (red, yellow) if t <= 1 else (yellow, green)
    t = t if t <= 1 else t - 1
    return [int(a[i] + (b[i] - a[i]) * t) for i in range(3)] + [alpha]


def pick(source, url):
    # remember which listing to open; a new click (map or table) always wins over an older one
    if url and st.session_state.get(f"_last_{source}") != url:
        st.session_state[f"_last_{source}"] = url
        st.session_state["selected_url"] = url


def rating_label(x):
    return "—" if x is None or pd.isna(x) else f"{x:.1f} / 10"


# ---------------------------------------------------------------- pieces of the listing card
def show_rating(a):
    info = model_info()["rating_parts"]
    st.markdown(f"#### ⭐ Tourist rating: **{rating_label(a.get('tourist_rating'))}**")
    rows = [{"part": info[p]["label"], "score": a.get(p)} for p in PARTS if a.get(p) is not None]
    if rows:
        df = pd.DataFrame(rows)
        bars = alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("score:Q", scale=alt.Scale(domain=[0, 10]), title=None),
            y=alt.Y("part:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
            color=alt.Color("score:Q", scale=alt.Scale(domain=[0, 5, 10], range=["#d73027", "#fee08b", "#1a9850"]),
                            legend=None),
            tooltip=["part", "score"])
        text = bars.mark_text(align="left", dx=4).encode(text=alt.Text("score:Q", format=".1f"),
                                                         color=alt.value("#444"))
        st.altair_chart((bars + text).properties(height=170))
        st.caption("Each part: 10 = best in Almaty, 5 = typical. Based on sights, restaurants and their 2GIS ratings, "
                   "Kazakh cuisine, metro and travel times, hotels and bars, air quality, parks and the mountains.")


def fmt(x, pattern="{:.0f}"):
    # None / NaN -> None (row hidden); 0 is a real value and is shown with its unit
    return None if x is None or pd.isna(x) else pattern.format(x)


def show_area_facts(a):
    g = a.get
    metro = g("dist_metro_km")
    facts = {
        "District": g("district"),
        "To the centre": fmt(g("dist_center_km"), "{:.1f} km"),
        "Nearest metro": ("next to a station" if metro is not None and metro < 0.1
                          else fmt(metro, "{:.1f} km")),
        "To the centre by public transport": fmt(g("pt_center_min"), "{:.0f} min"),
        "Walk to the centre": fmt(g("walk_center_min"), "{:.0f} min"),
        "Main sights": fmt(g("dist_top_sight_km"), "{:.1f} km"),
        "Sights within 1 km": fmt(g("n_sights_1km")),
        "Cafés & restaurants within 1 km": fmt(g("tg_food_1km")),
        "Their rating (10 nearest)": fmt(g("tg_food_rating"), "{:.1f} ★"),
        "Kazakh cuisine within 1 km": fmt(g("tg_local_food_1km")),
        "Hotels within 1 km": fmt(g("tg_hotels_1km")),
        "Bars within 1 km": fmt(g("n_nightlife_1km")),
        "Railway station Almaty-2": fmt(g("pt_station_min"), "{:.0f} min by public transport"),
        "Airport": fmt(g("car_airport_min"), "{:.0f} min by car") or fmt(g("dist_airport_km"), "{:.0f} km"),
        "Medeu (mountains)": fmt(g("car_medeu_min"), "{:.0f} min by car"),
        "Air (PM2.5, yearly)": fmt(g("pm25_year"), "{:.0f} µg/m³"),
    }
    rows = [(k, str(x)) for k, x in facts.items() if x is not None]
    st.table(pd.DataFrame(rows, columns=["", " "]).set_index(""))


def show_result(res):
    unit = UNIT[res["market"]]
    v = res.get("verdict")
    if res.get("listing"):
        st.markdown(f"### [{res['listing']['title']}]({res['listing']['url']})")
        st.caption(res["listing"].get("address") or "")
    if v:
        color, icon, advice = VERDICT_STYLE[v]
        st.markdown(
            f"<div style='background:{color}1a;border-left:6px solid {color};padding:14px 18px;border-radius:8px'>"
            f"<div style='font-size:28px;font-weight:700;color:{color}'>{icon} {v.capitalize()}</div>"
            f"<div style='font-size:16px'>Asking price is <b>{res['vs_fair_pct']:+.0f}%</b> vs the fair price. "
            f"{advice}</div></div>", unsafe_allow_html=True)
        st.write("")
    # units go in the label so the big numbers fit in narrow columns
    c1, c2, c3, c4 = st.columns(4)
    if res.get("price"):
        c1.metric(f"Asking price, ₸{unit}", tenge(res["price"]).replace(" ₸", ""))
    c2.metric(f"Fair price, ₸{unit}", tenge(res["fair_price"]).replace(" ₸", ""))
    lo, hi = res["fair_range"]
    c3.metric("Fair range", f"{lo / 1000:,.0f}k – {hi / 1000:,.0f}k".replace(",", " "),
              help=f"{tenge(lo)} – {tenge(hi)}{unit}: where the true price is likely to be")
    c4.metric("Tourist rating", rating_label(res["area"].get("tourist_rating")))
    if res.get("other_market"):
        om = res["other_market"]
        if om["market"] == "monthly":
            st.caption(f"The same flat rented long-term: about {tenge(om['fair_price'], ' / month')}, "
                       f"which equals {om['nights_to_match_month']:.0f} nights at the fair nightly price.")
        else:
            st.caption(f"The same flat as a tourist stay: about {tenge(om['fair_price'], ' / night')}; "
                       f"one month of rent equals {om['nights_to_match_month']:.0f} nights.")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### Why this fair price")
        r = pd.DataFrame(res["reasons"])
        r["detail"] = r["detail"].fillna("")
        r["txt"] = r["effect_pct"].map(lambda x: f"{x:+.0f}%")
        base = alt.Chart(r).encode(
            y=alt.Y("reason:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
            tooltip=["reason", "detail", alt.Tooltip("effect_pct:Q", title="effect, %")])
        bars = base.mark_bar(cornerRadius=2).encode(
            x=alt.X("effect_pct:Q", title="effect on fair price, %"),
            color=alt.condition("datum.effect_pct > 0", alt.value("#d73027"), alt.value("#1a9850")))
        st.altair_chart(bars.properties(height=34 * len(r) + 40))
        st.markdown("\n".join(f"- **{x.reason}** ({x.txt}): {x.detail}" for x in r.itertuples()))
        st.caption("Compared with an average flat in the data: red raises the fair price, green lowers it.")
        show_rating(res["area"])
    with right:
        st.markdown("#### The area for a visitor")
        show_area_facts(res["area"])

    if res.get("comparables"):
        st.markdown("#### Comparable listings nearby")
        comp = pd.DataFrame(res["comparables"])
        comp["distance"] = (comp["distance_km"] * 1000).round(-1).astype(int).astype(str) + " m"
        st.dataframe(comp[["title", "price", "fair_price", "verdict", "distance", "url"]], hide_index=True,
                     column_config={"url": st.column_config.LinkColumn("Krisha", display_text="open"),
                                    "price": st.column_config.NumberColumn("price, ₸", format="%d"),
                                    "fair_price": st.column_config.NumberColumn("fair, ₸", format="%d")})


# ---------------------------------------------------------------- explore: map + filters + best stays
def explore():
    info = model_info()
    c1, c2, c3 = st.columns([2, 2, 3])
    market = c1.radio("Market", list(MARKET_LABEL), format_func=MARKET_LABEL.get, key="ex_market")
    color_by = c2.radio("Colour dots by", ["Verdict", "Tourist rating"], key="ex_color")
    verdicts = c3.multiselect("Show verdicts", list(VERDICT_STYLE), default=list(VERDICT_STYLE), key="ex_verdicts")

    pts = map_points(market)
    lo, hi = (int(x) for x in info[market]["price_range"])
    step = 1000 if market == "daily" else 10000
    c1, c2, c3 = st.columns([3, 2, 2])
    price = c1.slider(f"Price, ₸{UNIT[market]}", lo, hi, (lo, hi), step=step, key=f"ex_price_{market}",
                      help="At the ends the slider is open: the lowest value also shows cheaper listings, "
                           "the highest also shows dearer ones.")
    rooms = c2.multiselect("Rooms", [1, 2, 3, "4+"], default=[1, 2, 3, "4+"], key="ex_rooms")
    min_rating = c3.slider("Minimum tourist rating", 0.0, 10.0, 0.0, 0.5, key="ex_rating")

    room_ok = pts["rooms"].clip(upper=4).map(lambda r: "4+" if r >= 4 else int(r)).isin(rooms)
    p_lo = -float("inf") if price[0] <= lo else price[0]       # slider ends = no limit
    p_hi = float("inf") if price[1] >= hi else price[1]
    shown = pts[pts["verdict"].isin(verdicts) & pts["price"].between(p_lo, p_hi) & room_ok
                & (pts["tourist_rating"].fillna(0) >= min_rating)].copy()
    st.caption(f"{len(shown):,} of {len(pts):,} listings · click a dot to open the listing below")

    shown["color"] = (shown["verdict"].map(lambda v: hex_rgb(VERDICT_STYLE[v][0])) if color_by == "Verdict"
                      else shown["tourist_rating"].map(rating_rgb))
    shown["price_txt"] = shown["price"].map(lambda x: tenge(x, UNIT[market]))
    shown["fair_txt"] = shown["fair_price"].map(lambda x: tenge(x))
    shown["rating_txt"] = shown["tourist_rating"].map(rating_label)
    shown["vs_txt"] = shown["vs_fair_pct"].map(lambda x: f"{x:+.0f}%")
    cols = ["listing_id", "url", "title", "district", "lat", "lon", "color", "verdict", "price_txt", "fair_txt",
            "rating_txt", "vs_txt"]
    data = shown[cols].fillna({"district": "", "title": ""})

    layer = pdk.Layer("ScatterplotLayer", data=data, id="listings", get_position="[lon, lat]",
                      get_fill_color="color", get_radius=40, radius_min_pixels=3, radius_max_pixels=14,
                      pickable=True, auto_highlight=True, stroked=True, get_line_color=[255, 255, 255, 160],
                      line_width_min_pixels=0.5)
    # scrollZoom off: the mouse wheel scrolls the page instead of zooming the map (zoom with +/-, double click)
    view = pdk.View(type="MapView", controller={"scrollZoom": False, "doubleClickZoom": True, "dragPan": True,
                                                "touchZoom": True})
    deck = pdk.Deck(layers=[layer], views=[view], map_provider="carto", map_style="light",
                    initial_view_state=pdk.ViewState(latitude=43.245, longitude=76.92, zoom=11.2),
                    tooltip={"html": "<b>{title}</b><br/>{district}<br/>{price_txt} · fair {fair_txt} ({vs_txt})"
                                     "<br/>{verdict} · tourist rating {rating_txt}",
                             "style": {"fontSize": "12px"}})
    try:
        event = st.pydeck_chart(deck, on_select="rerun", selection_mode="single-object", key=f"map_{market}")
        picked = (event.selection.get("objects", {}) or {}).get("listings", []) if event else []
        pick("map", picked[0]["url"] if picked else None)
    except TypeError:                      # older streamlit without map selections: use the table below
        st.pydeck_chart(deck)

    if color_by == "Verdict":
        st.caption(" · ".join(f"<span style='color:{c}'>●</span> {v}" for v, (c, _, _) in VERDICT_STYLE.items()),
                   unsafe_allow_html=True)
    else:
        st.caption("<span style='color:#d73027'>●</span> low · <span style='color:#d0a020'>●</span> average · "
                   "<span style='color:#1a9850'>●</span> high tourist rating", unsafe_allow_html=True)

    # best stays: cheaper than comparable flats, in a good area for visitors
    st.markdown("#### 🏆 Best stays for tourists" if market == "daily" else "#### 🏆 Best value listings")
    best = shown[shown["verdict"].isin(["good deal", "fair price"]) & (shown["tourist_rating"] >= 7)].copy()
    best["value"] = best["tourist_rating"] - best["vs_fair_pct"] / 10   # high rating, below fair price
    best = best.sort_values("value", ascending=False).head(25).reset_index(drop=True)
    st.caption("Good deal or fair price, tourist rating 7+ · ranked by rating and how far below the fair price. "
               "Click a row to open it.")
    table = best[["title", "district", "price", "fair_price", "vs_fair_pct", "tourist_rating", "verdict", "url"]]
    try:
        ev = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row",
                          key=f"best_{market}", column_config={
                              "url": st.column_config.LinkColumn("Krisha", display_text="open"),
                              "price": st.column_config.NumberColumn("price, ₸", format="%d"),
                              "fair_price": st.column_config.NumberColumn("fair, ₸", format="%d"),
                              "vs_fair_pct": st.column_config.NumberColumn("vs fair, %", format="%.0f"),
                              "tourist_rating": st.column_config.ProgressColumn("tourist rating", min_value=0,
                                                                                max_value=10, format="%.1f")})
        if ev and ev.selection.rows:
            pick("table", best.loc[ev.selection.rows[0], "url"])
    except TypeError:
        st.dataframe(table, hide_index=True)

    url = st.session_state.get("selected_url")
    if url and url in set(pts["url"]):
        st.divider()
        res = listing_card(url)
        if res:
            show_result(res)
    elif not len(best):
        st.info("No listing matches these filters with a tourist rating of 7+. Loosen the filters to see more.")


# ---------------------------------------------------------------- check a listing
def flat_form(key, with_price=True, market="daily"):
    c1, c2 = st.columns([2, 1])
    address = c1.text_input("Address in Almaty", "Абая 150", key=f"{key}_addr",
                            help="Street and house number, e.g. «Абая 150» or «мкр Самал-2 43»")
    district = c2.selectbox("District", ["guess from address"] + model_info()[market]["districts"],
                            key=f"{key}_district")
    c1, c2, c3, c4 = st.columns(4)
    rooms = c1.number_input("Rooms", 1, 10, 1, key=f"{key}_rooms")
    area = c2.number_input("Area, m²", 8, 500, 40, key=f"{key}_area")
    floor = c3.number_input("Floor", 1, 50, 5, key=f"{key}_floor")
    total = c4.number_input("Floors in building", 1, 50, 9, key=f"{key}_total")
    c1, c2, c3, c4 = st.columns(4)
    flags = {"kw_furnished": c1.checkbox("Furnished", True, key=f"{key}_furn"),
             "kw_new_renovation": c2.checkbox("New renovation", key=f"{key}_reno"),
             "kw_residential_complex": c3.checkbox("Residential complex (ЖК)", key=f"{key}_rc"),
             "kw_mountain_view": c4.checkbox("Mountain view", key=f"{key}_view")}
    body = {"address": address, "rooms": rooms, "area_m2": area, "floor": floor, "total_floors": total,
            "district": None if district == "guess from address" else district, **flags}
    if with_price:
        default = 20000 if market == "daily" else 300000
        body["price"] = st.number_input(f"Asking price, ₸ {'per night' if market == 'daily' else 'per month'}",
                                        1000, 10_000_000, default, step=1000 if market == "daily" else 10000,
                                        key=f"{key}_price")
    return body


def check():
    market = st.radio("What are you renting?", list(MARKET_LABEL), format_func=MARKET_LABEL.get,
                      horizontal=True, key="check_market")
    mode = st.radio("Listing", ["Enter details", "Krisha link"], horizontal=True, key="check_mode")
    if mode == "Krisha link":
        url = st.text_input("Krisha.kz link", "https://krisha.kz/a/show/1013206947")
        st.caption("Works for listings in the RentScope dataset (collected 28 Nov 2026).")
        if st.button("Check", type="primary"):
            res = call("POST", "/evaluate-link", json={"url": url})
            if res:
                show_result(res)
    else:
        with st.form("check"):
            body = flat_form("check", market=market)
            go = st.form_submit_button("Check the price", type="primary")
        if go:
            res = call("POST", "/evaluate", json={**body, "market": market})
            if res:
                show_result(res)


# ---------------------------------------------------------------- owner
def owner():
    st.write("Rent your flat to tourists by the night, or to residents by the month? Enter the flat and how "
             "often it would be booked.")
    with st.form("owner"):
        body = flat_form("owner", with_price=False, market="monthly")
        occ = st.slider("Expected occupancy for daily rent", 0.2, 1.0, 0.6, 0.05,
                        help="Share of nights booked. Unknown from the data: this is your assumption.")
        go = st.form_submit_button("Compare", type="primary")
    if go:
        res = call("POST", "/owner", json={**body, "occupancy": occ})
        if res:
            better = "daily (tourists)" if res["better"] == "daily" else "monthly (residents)"
            st.success(f"At {occ:.0%} occupancy, renting **{better}** earns more: "
                       f"{tenge(abs(res['difference_month']))} per month difference.")
            c1, c2, c3 = st.columns(3)
            num = lambda x: tenge(x).replace(" ₸", "")          # units go in the label so numbers fit
            c1.metric("Fair nightly price, ₸ / night", num(res["fair_nightly"]))
            c2.metric("Daily rent income, ₸ / month", num(res["daily_income_month"]))
            c3.metric("Fair monthly rent, ₸ / month", num(res["fair_monthly"]))
            curve = pd.DataFrame({"occupancy": [x / 100 for x in range(20, 101, 5)]})
            curve["daily rent"] = curve["occupancy"] * res["fair_nightly"] * 30
            curve["monthly rent"] = res["fair_monthly"]
            long = curve.melt("occupancy", var_name="option", value_name="₸ per month")
            st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("occupancy:Q", axis=alt.Axis(format="%")), y="₸ per month:Q",
                color=alt.Color("option:N", scale=alt.Scale(domain=["daily rent", "monthly rent"],
                                                            range=["#e8743b", "#4575b4"]))))
            st.caption(f"Break-even occupancy: {res['break_even_occupancy']:.0%}. {res['note']}")


# ---------------------------------------------------------------- about
def about():
    info = model_info()
    st.subheader("How it works")
    st.markdown(
        "1. **Data**: rental listings saved from Krisha.kz on 28 Nov 2026, geocoded with OpenStreetMap and 2GIS, "
        "plus metro, sights, bars, elevation and air quality (OpenStreetMap, OpenAQ) and cafés, Kazakh-cuisine "
        "places, hotels and their ratings, and travel times by public transport, car and on foot (2GIS).\n"
        "2. **Model**: gradient boosting (XGBoost) predicts the fair price of a flat from its size, floor, location "
        "and surroundings. One model per market.\n"
        "3. **Verdict**: the asking price is compared with the fair price. The cut-offs come from the model's own "
        "errors on listings it did not see: the cheapest 2.5% are *suspicious*, the next 17.5% *good deals*, the "
        "most expensive 20% *overpriced*.\n"
        "4. **Tourist rating**: five parts, each 0–10 = where the spot ranks among all Almaty listings "
        "(10 = best in the city). The overall rating is their weighted mean.\n"
        "5. **Limits**: prices are asking prices, not paid prices; the model only knows what the listing card says "
        "(no photos, no amenities), so a *good deal* can also be a worse flat. Always check the listing.")
    parts = info["rating_parts"]
    inputs = {"tr_sights": "sights within 1 km, distance to the main sights, walk to the centre",
              "tr_food": "cafés & restaurants within 1 km, their 2GIS rating, Kazakh-cuisine places",
              "tr_transport": "nearest metro, public transport to the centre and the railway station, car to the airport",
              "tr_buzz": "hotels and bars within 1 km",
              "tr_nature": "air quality (PM2.5), nearest park, drive to Medeu"}
    st.dataframe(pd.DataFrame([{"part": parts[p]["label"], "weight": f"{parts[p]['weight']:.0%}",
                                "based on": inputs[p]} for p in PARTS]), hide_index=True)
    rows = []
    for m in ["daily", "monthly"]:
        i = info[m]
        rows.append({"market": MARKET_LABEL[m], "served model": i.get("source", "models/"),
                     "listings used": i["n_train"], "buildings": i["n_buildings"],
                     "test error (MAPE)": f"{i['test_scores']['MAPE %']:.1f}%",
                     "within ±10%": f"{i['test_scores']['within 10 %']:.0f}%",
                     "good deal below": f"{i['thresholds_pct']['good']:+.0f}%",
                     "overpriced above": f"{i['thresholds_pct']['overpriced']:+.0f}%",
                     "model": i["model"], "trained": i["trained_at"][:10]})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(f"API: {API} · docs at {API}/docs")


# ---------------------------------------------------------------- page
st.title("🏙️ RentScope Almaty")
st.caption("Is this Almaty rental fairly priced, and is it a good place to stay? Fair prices for tourist stays and "
           "long-term rent, learned from 8,000+ Krisha.kz listings, with a tourist rating from 2GIS and "
           "OpenStreetMap data.")
model_info()
tab_map, tab_check, tab_owner, tab_about = st.tabs(["🗺️ Explore the map", "🔎 Check a listing",
                                                    "🏠 Owner: daily or monthly?", "ℹ️ How it works"])
with tab_map:
    explore()
with tab_check:
    check()
with tab_owner:
    owner()
with tab_about:
    about()
