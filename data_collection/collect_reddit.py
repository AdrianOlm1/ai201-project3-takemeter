"""
collect_reddit.py — collect real public r/Games comments for TakeMeter.

Source: HuggingFaceGECLM/REDDIT_comments (public dataset of real Reddit
comments, served as parquet via the HuggingFace datasets-server API).
We page the `Games` split across spread-out offsets so the sample spans many
different threads/topics rather than one conversation, then clean and dedupe.

Output: data/raw_candidates.csv  (text, score, permalink, created_utc)

No GPU, no torch — just the standard library. Run:
    python3 data_collection/collect_reddit.py
"""

import csv
import json
import os
import re
import time
import urllib.request

DATASET = "HuggingFaceGECLM/REDDIT_comments"
SPLIT = "Games"
BASE = "https://datasets-server.huggingface.co/rows"
HEADERS = {"User-Agent": "Mozilla/5.0 takemeter-research"}

# Spread offsets across the 23M-row split so we sample many different threads.
OFFSETS = [o * 1000 for o in (3, 90, 250, 600, 1100, 1900, 2800, 4000,
                              5500, 7200, 9000, 11000, 13500, 16000, 19000)]
PAGE = 100  # max the API allows per request

MIN_LEN, MAX_LEN = 80, 480
DROP = {"[deleted]", "[removed]", ""}


def fetch(offset):
    url = f"{BASE}?dataset={DATASET}&config=default&split={SPLIT}&offset={offset}&length={PAGE}"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["rows"]


def clean(body):
    body = body.replace("&amp;", "&").replace("&gt;", ">").replace("&lt;", "<")
    body = re.sub(r"\s+", " ", body).strip()
    return body


def usable(body):
    if body in DROP or not (MIN_LEN <= len(body) <= MAX_LEN):
        return False
    if body.startswith(">") or "http" in body.lower():   # quote-replies / link dumps
        return False
    if body.count("\n") > 6:
        return False
    letters = sum(c.isalpha() for c in body)
    return letters / max(len(body), 1) > 0.6              # mostly prose, not emoji/markup


def main():
    seen, rows = set(), []
    for off in OFFSETS:
        try:
            page = fetch(off)
        except Exception as e:
            print(f"  offset {off}: error {e}")
            continue
        kept = 0
        for rw in page:
            r = rw["row"]
            body = clean(str(r.get("body") or ""))
            key = body[:60].lower()
            if usable(body) and key not in seen:
                seen.add(key)
                rows.append({
                    "text": body,
                    "score": r.get("score"),
                    "permalink": r.get("permalink"),
                    "created_utc": r.get("created_utc"),
                })
                kept += 1
        print(f"  offset {off:>6}: kept {kept}")
        time.sleep(0.3)

    out = os.path.join(os.path.dirname(__file__), "..", "data", "raw_candidates.csv")
    out = os.path.abspath(out)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["text", "score", "permalink", "created_utc"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nCollected {len(rows)} unique candidate comments → {out}")


if __name__ == "__main__":
    main()
