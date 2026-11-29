"""
Collect the pages you saved with the "Save + next" button, file them, and parse them in one go.

Usage (from the project folder):
    python tools/collect_pages.py            # snapshot = today
    python tools/collect_pages.py --snapshot 2026-12-05
    python tools/collect_pages.py --watch    # keep running while you click; files are moved as they arrive

What it does:
1. Moves every saved Krisha results page from ~/Downloads into data/raw_pages/<group>/<snapshot>/ and names it
   krisha_<section>_p<page>.html. <group> is read from the page: daily (посуточно), monthly (помесячно)
   or sale (prodazha), so daily and monthly pages never mix. Works with the "Save + next" button AND with plain Cmd+S saves
   ("Страница 2 | Аренда квартир ... – объявления на Крыше.html"): section and page are read from inside the file.
   If a page is already there, the extra copy is left in Downloads.
2. Reports which page numbers you have and which are missing for each section (arenda / prodazha),
   so you know where to continue.
3. Runs the parser for each group and writes data/processed/<group>/listings_<snapshot>.csv.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DOWNLOADS = Path.home() / "Downloads"
NAME_RE = re.compile(r"^krisha_(?P<section>[a-z-]+)_p(?P<page>\d+)(?P<dup> \(\d+\))?\.html?$")


GROUPS = ("daily", "monthly", "sale")


def group_of(section, html):
    if section != "arenda":
        return "sale"
    m = re.search(r"<title>(.*?)</title>", html, re.S)
    title = (m.group(1) if m else "").lower()
    if "посуточ" in title:
        return "daily"
    if "помесяч" in title:
        return "monthly"
    return "daily" if "за сутки" in html else "monthly"


def page_id(path):
    """Return (group, section, page) for a saved Krisha search page, or None if it isn't one."""
    try:
        html = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    i = html.find("window.data = ")
    if i < 0 or "krisha" not in html[:5000].lower() + html[i:i + 200].lower():
        return None
    try:
        data, _ = json.JSONDecoder().raw_decode(html[i + len("window.data = "):])
        s = data["search"]
        section = s["parameters"]["section"]
        return group_of(section, html), section, int(s["currentPage"])
    except (ValueError, KeyError, TypeError):
        return None


def file_into(f, raw_root, snapshot):
    """Move or rename one saved page to raw_root/<group>/<snapshot>/krisha_<section>_p<page>.html.
    Returns 'moved', 'dup' or None."""
    pid = page_id(f)
    if not pid:
        return None
    group, section, page = pid
    dest = raw_root / group / snapshot
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"krisha_{section}_p{page}.html"
    if target.resolve() == f.resolve():
        return None
    if target.exists():
        return "dup"
    shutil.move(str(f), target)
    return "moved"


def move_new_files(raw_root, snapshot):
    moved, skipped = 0, 0
    # pages already in a snapshot folder under Safari's title names -> rename them
    candidates = [f for g in GROUPS for f in (raw_root / g / snapshot).glob("*.htm*") if not NAME_RE.match(f.name)]
    # new pages in Downloads: only recent .html files (last 2 days), so old downloads aren't opened
    recent = time.time() - 2 * 86400
    candidates += [f for f in DOWNLOADS.glob("*.htm*") if f.stat().st_mtime > recent]
    for f in sorted(candidates, key=lambda x: x.name):
        result = file_into(f, raw_root, snapshot)
        if result == "moved":
            moved += 1
        elif result == "dup":
            skipped += 1
            if raw_root in f.parents:   # an identical page inside the project: keep it aside, never delete
                (f.parent / "_duplicates").mkdir(exist_ok=True)
                shutil.move(str(f), f.parent / "_duplicates" / f.name)
    return moved, skipped


START_URL = {"daily": "https://krisha.kz/arenda/kvartiry/almaty/  (switch to «Посуточно» on the page)",
             "monthly": "https://krisha.kz/arenda/kvartiry/almaty/",
             "sale": "https://krisha.kz/prodazha/kvartiry/almaty/"}


def report(group, dest):
    pages = defaultdict(set)
    for f in dest.glob("krisha_*.html"):
        m = NAME_RE.match(f.name)
        if m:
            pages[m["section"]].add(int(m["page"]))
    if not pages:
        print(f"{group}: no pages yet.")
    for section, got in sorted(pages.items()):
        missing = sorted(set(range(1, max(got) + 1)) - got)
        print(f"  {group}: {len(got)} pages (~{len(got) * 20} listings), last page {max(got)}"
              + (f", missing: {missing}" if missing else ""))
        print(f"    continue at page {max(got) + 1}: {START_URL[group]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=str(date.today()))
    ap.add_argument("--watch", action="store_true", help="keep moving files as they arrive (Ctrl+C to stop)")
    a = ap.parse_args()
    raw_root = PROJECT / "data" / "raw_pages"

    if a.watch:
        print(f"Watching {DOWNLOADS} -> {raw_root}/<daily|monthly|sale>/{a.snapshot}  (Ctrl+C to stop and parse)")
        total = 0
        try:
            while True:
                moved, _ = move_new_files(raw_root, a.snapshot)
                if moved:
                    total += moved
                    print(f"  +{moved} (total {total})")
                time.sleep(2)
        except KeyboardInterrupt:
            print()
    else:
        moved, skipped = move_new_files(raw_root, a.snapshot)
        print(f"Moved {moved} new page(s), skipped {skipped} duplicate(s).")

    for group in GROUPS:
        dest = raw_root / group / a.snapshot
        if not any(dest.glob("*.html")):
            continue
        report(group, dest)
        out = PROJECT / "data" / "processed" / group / f"listings_{a.snapshot}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(PROJECT / "parser" / "krisha_parser.py"),
                        str(dest), str(out), "--snapshot", a.snapshot], check=False)


if __name__ == "__main__":
    main()
