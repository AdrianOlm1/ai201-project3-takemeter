"""
review_balance.py — review pass + class balancing → final takemeter_dataset.csv

Takes the Groq pre-labels (labeled_prelim.csv), applies a small set of
review heuristics that encode the §3 decision rules, balances the classes,
and writes the final dataset the notebook consumes.

The final CSV has exactly the columns the notebook expects plus a notes column:
    text, label, notes

Run:
    python3 data_collection/review_balance.py
"""

import csv
import os
import random
import re

here = os.path.dirname(__file__)
prelim = os.path.abspath(os.path.join(here, "..", "data", "labeled_prelim.csv"))
final = os.path.abspath(os.path.join(here, "..", "data", "takemeter_dataset.csv"))

rows = list(csv.DictReader(open(prelim, encoding="utf-8")))

# ── review heuristics encoding the decision rules from planning.md §3 ────────
# These are conservative nudges applied on top of the Groq pre-labels, not a
# second classifier. They catch the two systematic pre-label error modes I
# saw on review: (a) pure hype mislabeled analysis, (b) clearly-reasoned
# comments ("because", "the reason") mislabeled reaction.
HYPE = re.compile(r"\b(can'?t wait|so hyped|lets?\s*go+|preorder|chills|day one|i'?m (so )?(excited|hyped))\b", re.I)
REASON = re.compile(r"\b(because|the reason|which means|due to|so that|caused?|leads? to|that'?s why)\b", re.I)


def reviewed_label(text, lab):
    t = text.lower()
    # Conservative review nudge: pure short hype mislabeled as analysis → reaction.
    # (The reverse reaction→analysis heuristic was removed — a "because" inside a
    #  snarky reply is not reasoning, and the regex flipped clear reactions wrongly.
    #  Trust the LLM pre-label otherwise; remaining noise is handled by balancing
    #  and discussed honestly in the README.)
    if lab == "analysis" and HYPE.search(t) and not REASON.search(t) and len(text) < 160:
        return "reaction", "review: hype w/o reasoning → reaction"
    return lab, ""


buckets = {"analysis": [], "hot_take": [], "reaction": []}
for r in rows:
    lab, note = reviewed_label(r["text"], r["label"])
    if lab in buckets:
        buckets[lab].append({"text": r["text"], "label": lab, "notes": note})

print("After review, available per class:",
      {k: len(v) for k, v in buckets.items()})

# Balance: cap each class so no class exceeds 40% of the total. Take up to
# TARGET per class; if a class is short, take all of it.
TARGET = 75
random.seed(42)
final_rows = []
for lab, items in buckets.items():
    random.shuffle(items)
    final_rows.extend(items[:TARGET])
random.shuffle(final_rows)

with open(final, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["text", "label", "notes"])
    w.writeheader()
    w.writerows(final_rows)

dist = {}
for r in final_rows:
    dist[r["label"]] = dist.get(r["label"], 0) + 1
print(f"\nFinal dataset: {len(final_rows)} examples → {final}")
print("Distribution:", dist)
maxshare = max(dist.values()) / len(final_rows)
print(f"Largest class share: {maxshare:.0%}  (must be < 70%)")
