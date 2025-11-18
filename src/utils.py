import re, os, json, math, gzip, pathlib, logging
from typing import List, Iterable, Tuple, Dict, Any
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

PUNCT_TO_SEPARATE = r"""!"#$%&'()*+,\-./:;<=>?@\[\]^_`{|}~—–“”‘’"""
# Keep hyphens separated but preserve things like "IDF" and acronym patterns by later rules if needed.

def ensure_dir(p:str):
    pathlib.Path(p).mkdir(parents=True, exist_ok=True)

def extract_date_from_filename(name:str) -> str:
    # Expected: debatesYYYY-MM-DD?.xml (suffix letter optional like 'd')
    m = re.search(r"debates(\d{4}-\d{2}-\d{2})", name)
    if m:
        return m.group(1)
    # fallback: try ANY yyyy-mm-dd
    m = re.search(r"(\d{4}-\d{2}-\d{2})", name)
    return m.group(1) if m else "unknown"

def tokenize_with_punct_separated(text:str) -> List[str]:
    # Separate punctuation as standalone tokens while preserving internal apostrophes in words like don't
    # Strategy: Use regex to add spaces around "punct" except apostrophe in middle of word.
    # Then split on whitespace.
    punct = PUNCT_TO_SEPARATE.replace("'", "")  # handle apostrophe separately
    text = re.sub(f"([{re.escape(punct)}])", r" \1 ", text)
    # Handle apostrophes: split only if not between letters
    text = re.sub(r"(\A|[^A-Za-z])'|'([^A-Za-z]|\Z)", r" \1' \2", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()

def save_jsonl(path:str, rows:Iterable[Dict[str,Any]]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def iter_files(root:str, ext=(".xml", ".txt")):
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if fn.lower().endswith(ext):
                yield os.path.join(dirpath, fn)
