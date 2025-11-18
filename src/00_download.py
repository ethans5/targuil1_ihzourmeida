import re, os, argparse, time
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from utils import ensure_dir

BASE = "https://www.theyworkforyou.com/pwdata/scrapedxml/debates/"

def list_xmls(since_date:str):
    # Crawl directory listing; get all links of debates*.xml
    resp = requests.get(BASE, timeout=60)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")
    links = [a.get("href") for a in soup.select("a[href]")]
    # Only debates*.xml and >= since_date
    out = []
    for href in links:
        if not href.lower().endswith(".xml"):
            continue
        if not href.startswith("debates"):
            continue
        # Filter by date
        m = re.search(r"debates(\d{4}-\d{2}-\d{2})", href)
        if not m:
            continue
        d = m.group(1)
        if d >= since_date:
            out.append(href)
    out.sort()
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", type=str, default="2023-06-28", help="Start date inclusive (YYYY-MM-DD)")
    ap.add_argument("--out", type=str, default="data/raw")
    ap.add_argument("--limit", type=int, default=0, help="Optional max files to download (0 = no limit)")
    args = ap.parse_args()

    ensure_dir(args.out)
    files = list_xmls(args.since)
    if args.limit:
        files = files[:args.limit]

    for i, fn in enumerate(files, 1):
        url = urljoin(BASE, fn)
        dest = os.path.join(args.out, fn)
        if os.path.exists(dest):
            print(f"[{i}/{len(files)}] exists: {fn}")
            continue
        print(f"[{i}/{len(files)}] downloading: {fn}")
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        with open(dest, "wb") as f:
            f.write(r.content)
        time.sleep(0.2)

if __name__ == "__main__":
    main()
