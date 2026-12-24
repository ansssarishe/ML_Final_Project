# moves the Krisha pages saved in Safari from ~/Downloads into data/raw_pages/ and parses them
# usage: python collect/collect_pages.py
import json
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DOWNLOADS = Path.home() / "Downloads"
TODAY = str(date.today())


def page_info(html):
    # every search page has a json with the page number inside
    start = html.find("window.data = ")
    if start == -1:
        return None
    try:
        data, _ = json.JSONDecoder().raw_decode(html[start + len("window.data = "):])
        page = int(data["search"]["currentPage"])
    except (ValueError, KeyError):
        return None                                     # some other page
    title = re.search(r"<title>(.*?)</title>", html, re.S)
    is_daily = "посуточ" in title.group(1).lower() if title else "за сутки" in html
    return "daily" if is_daily else "monthly", page


for file in DOWNLOADS.glob("*.htm*"):
    info = page_info(file.read_text(encoding="utf-8", errors="ignore"))
    if info is None:
        continue
    group, page = info
    folder = PROJECT / "data" / "raw_pages" / group / TODAY
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"krisha_arenda_p{page}.html"
    if not target.exists():
        shutil.move(file, target)

for group in ["daily", "monthly"]:
    folder = PROJECT / "data" / "raw_pages" / group / TODAY
    pages = {int(re.search(r"p(\d+)", f.name).group(1)) for f in folder.glob("krisha_*.html")}
    if not pages:
        print(group, "no pages")
        continue
    missing = sorted(set(range(1, max(pages) + 1)) - pages)
    print(group, len(pages), "pages, missing:", missing or "none")
    out = PROJECT / "data" / "processed" / group / f"listings_{TODAY}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "collect/parse_pages.py", str(folder), str(out), "--snapshot", TODAY],
                   cwd=PROJECT, check=True)
