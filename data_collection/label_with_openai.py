"""
label_with_openai.py — pre-label real r/Games comments with the TakeMeter taxonomy.

Uses OpenAI gpt-4o-mini (fast, high rate limits) via the REST API (stdlib only,
no SDK install). Batched at 12 comments/request. The assignment permits LLM
pre-labeling with review + disclosure (see README → AI usage).

Reads the key from ~/Desktop/Projects/.llmkey (any VAR=sk-... line).

Run:
    python3 data_collection/label_with_openai.py
"""

import csv
import json
import os
import random
import re
import time
import urllib.request

N_TO_LABEL = 300
BATCH = 12
MODEL = "gpt-4o-mini"
GAP = 0.6

# ── load key ─────────────────────────────────────────────────────────────────
KEY = None
keyfile = os.path.expanduser("~/Desktop/Projects/.llmkey")
for line in open(keyfile):
    if "=" in line:
        val = line.split("=", 1)[1].strip()
        if val.startswith("sk-"):
            KEY = val
            break
assert KEY, "No sk-... key found in ~/Desktop/Projects/.llmkey"

ENDPOINT = "https://api.openai.com/v1/chat/completions"

SYSTEM_PROMPT = """You classify comments from r/Games (a video-game discussion subreddit) by DISCOURSE QUALITY. For EACH numbered comment, assign exactly one label.

analysis: a reasoned argument backed by specific, verifiable evidence — game mechanics, design comparisons, concrete examples, sales/spec numbers, or cause-and-effect reasoning. Explains WHY, not just what.
hot_take: a bold, confident evaluative claim or prediction with little or no support — rankings, "X is dead/overrated/the best", sweeping judgments asserted rather than argued.
reaction: an immediate emotional or personal response — excitement, disappointment, jokes, nostalgia, relatability. A feeling in the moment, not an argument.

Output ONE line per comment in the exact form:
<number>. <label>
where <label> is exactly one of: analysis, hot_take, reaction. No other text."""

LABELS = {"analysis", "hot_take", "reaction"}
LINE_RE = re.compile(r"^\s*(\d+)\s*[.):-]\s*([a-z_]+)", re.I)


def call_openai(messages, max_tokens):
    body = json.dumps({
        "model": MODEL, "messages": messages,
        "temperature": 0, "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        ENDPOINT, data=body,
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def classify_batch(texts):
    numbered = "\n\n".join(f"{i+1}. {t}" for i, t in enumerate(texts))
    for attempt in range(4):
        try:
            out = call_openai(
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": f"Classify these {len(texts)} comments:\n\n{numbered}"}],
                max_tokens=BATCH * 8,
            )
            break
        except Exception as e:
            if attempt < 3:
                print(f"    error {str(e)[:90]} — retry in 5s", flush=True)
                time.sleep(5)
                continue
            raise
    labels = {}
    for line in out.splitlines():
        m = LINE_RE.match(line)
        if m:
            idx = int(m.group(1)) - 1
            lab = m.group(2).lower().replace("-", "_")
            if lab in LABELS and 0 <= idx < len(texts):
                labels[idx] = lab
    return [labels.get(i) for i in range(len(texts))]


def main():
    here = os.path.dirname(__file__)
    raw_path = os.path.abspath(os.path.join(here, "..", "data", "raw_candidates.csv"))
    out_path = os.path.abspath(os.path.join(here, "..", "data", "labeled_prelim.csv"))

    rows = list(csv.DictReader(open(raw_path, encoding="utf-8")))
    random.seed(42)
    random.shuffle(rows)
    rows = rows[:N_TO_LABEL]

    counts = {"analysis": 0, "hot_take": 0, "reaction": 0}
    written = 0
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["text", "label", "groq_raw", "score", "permalink"])
        w.writeheader(); f.flush()
        for start in range(0, len(rows), BATCH):
            batch = rows[start:start + BATCH]
            try:
                labs = classify_batch([r["text"] for r in batch])
            except Exception as e:
                print(f"  batch {start}: failed ({str(e)[:80]}), skipping", flush=True)
                continue
            for r, lab in zip(batch, labs):
                if lab:
                    counts[lab] += 1; written += 1
                    w.writerow({"text": r["text"], "label": lab, "groq_raw": lab,
                                "score": r["score"], "permalink": r["permalink"]})
            f.flush()
            print(f"  {min(start+BATCH, len(rows))}/{len(rows)}  written={written}  {counts}", flush=True)
            time.sleep(GAP)

    print(f"\nDone. Labeled {written}/{len(rows)} → {out_path}", flush=True)
    print("Distribution:", counts, flush=True)


if __name__ == "__main__":
    main()
