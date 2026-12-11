# reads a Krisha listing that a user copied from the browser (select all → copy → paste into the app)
# and pulls out what the model needs. Works with the text of a listing page or of a search-result card.
# Plain regular expressions, no downloading: RentScope never fetches pages from Krisha.
import re

# same keyword patterns as collect/parse_pages.py (description flags)
TEXT_FLAGS = {
    "furnished": r"меблир|с мебелью",
    "unfurnished": r"без мебели",
    "new_renovation": r"евроремонт|свеж\w* ремонт|нов\w* ремонт|дизайнерск",
    "new_building": r"новостро|нов\w* дом|сдан\w* в 20[12]\d",
    "residential_complex": r"\bжк\b|жил\w* комплекс",
    "brick": r"кирпич",
    "panel": r"панел",
    "monolith": r"монолит",
    "deposit": r"депозит|залог",
    "no_commission": r"без комисси|от хозя|собственник",
    "near_metro": r"метро",
    "mountain_view": r"вид на горы",
}
DISTRICTS = ["Алатауский", "Алмалинский", "Ауэзовский", "Бостандыкский", "Жетысуский", "Медеуский",
             "Наурызбайский", "Турксибский"]
NUM = r"(\d+(?:[.,]\d+)?)"


def _number(s):
    d = re.sub(r"[^\d]", "", s or "")
    return float(d) if d else None


def parse_listing(text):
    t = re.sub(r"[ \t  ]+", " ", text or "")
    low = t.lower()
    out = {}

    # market: per night or per month
    if re.search(r"за сутки|посуточн|за ночь|в сутки", low):
        out["market"] = "daily"
    elif re.search(r"в месяц|помесячн|за месяц|долгосроч", low):
        out["market"] = "monthly"

    # rooms / studio
    if re.search(r"студи", low):
        out["rooms"], out["is_studio"] = 1, True
    m = re.search(r"(\d+)\s*-?\s*комнатн", low) or re.search(r"количество комнат\D{0,5}(\d+)", low)
    if m:
        out["rooms"] = int(m.group(1))

    # area: "55 м²", "55 м2", "Площадь, м² 55", "площадь 55 кв"
    m = (re.search(NUM + r"\s*(?:м²|м2|кв\.?\s*м)", low) or re.search(r"площадь[^\d\n]{0,20}" + NUM, low))
    if m:
        out["area_m2"] = float(m.group(1).replace(",", "."))

    # floor: "7/12 этаж", "этаж 7 из 12"
    m = re.search(r"(\d+)\s*/\s*(\d+)\s*этаж", low) or re.search(r"этаж\D{0,5}(\d+)\s*из\s*(\d+)", low)
    if m:
        out["floor"], out["total_floors"] = float(m.group(1)), float(m.group(2))
    else:
        m = re.search(r"(\d+)\s*этаж", low)
        if m:
            out["floor"] = float(m.group(1))

    # price: the first "25 000 〒" / "25 000 ₸" / "25 000 тг"
    m = re.search(r"(\d[\d ]{2,12})\s*(?:〒|₸|тг|тенге)", t)
    if m:
        out["price"] = _number(m.group(1))

    # district and address: "Алматы, Бостандыкский р-н, Абая 150 — Ауэзова"
    m = re.search(r"([А-ЯЁ][а-яё]+)\s+р-н[ ,]*([^\n]*)", t)
    if m:
        name = next((d for d in DISTRICTS if d.lower().startswith(m.group(1).lower()[:5])), None)
        if name:
            out["district"] = name
        addr = re.split(r"\s+—\s+|показать на карте", m.group(2))[0].strip(" ,")
        if addr:
            out["address"] = addr
    if "address" not in out:     # listing page title: "… 7/12 этаж посуточно, Абая 150 — Ауэзова"
        m = re.search(r"этаж(?:\s+(?:посуточно|помесячно))?,\s*([^\n—]*?\d+[^\n—,]*)", t)
        if m:
            out["address"] = m.group(1).strip()
    if "address" not in out:     # a line that looks like "Розыбакиева 343 — Ескараева"
        for line in t.splitlines():
            line = line.strip()
            if re.search(r"м²|м2|〒|₸|этаж|комнат", line, re.I):
                continue
            m = re.match(r"((?:мкр\.?\s*)?[А-ЯЁA-Z][^\n·,]{1,40}?\s\d+[А-Яа-яA-Za-z]?(?:/\d+)?)(?:\s+—.*)?$", line)
            if m:
                out["address"] = m.group(1).strip()
                break
    if "address" not in out:
        m = re.search(r"(?:адрес|улица|ул\.)\s*:?\s*([^\n,]{3,60}\d+[а-яa-z/]*)", t, re.I)
        if m:
            out["address"] = m.group(1).strip()

    # description: the text after "Описание" if there is one, else the longest line
    m = re.search(r"описание\s*\n(.+?)(?:\n\s*\n|показать полностью|$)", t, re.I | re.S)
    lines = [x.strip() for x in t.splitlines() if x.strip()]
    desc = m.group(1).strip() if m else (max(lines, key=len) if lines else "")
    if len(desc) >= 30:
        out["description"] = desc[:5000]

    for name, pattern in TEXT_FLAGS.items():
        out[f"kw_{name}"] = bool(re.search(pattern, low))
    out["missing"] = [k for k in ["area_m2", "address", "price", "rooms"] if k not in out]
    return out
