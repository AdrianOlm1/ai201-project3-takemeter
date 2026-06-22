# TakeMeter — planning.md

> Written before annotating the dataset. This is my design thinking: the community,
> the label taxonomy, the edge-case rules, the data plan, the metrics, and how I'll
> use AI tools. The polished results live in README.md.

---

## 1. Community

**Community:** [r/Games](https://www.reddit.com/r/Games/) — a video-game discussion subreddit (distinct from r/gaming, which is meme-focused). r/Games is moderated toward substantive discussion, but in practice the comments span the full quality range: genuine design analysis, confident hot takes with no backing, and pure emotional reactions all sit side by side under the same thread.

**Why it's a good fit for a classification task:** Discourse quality is something r/Games users *actively* talk about — top comments are often praised as "great write-up" while others get dismissed as "low-effort hot take." That means the distinction I'm modeling is real to the community, not invented by me. The discourse is also genuinely varied: a thread about a new release will have a reasoned breakdown of why the combat loop works, a sweeping "this franchise is dead" claim, and a "DAY ONE, let's gooo" reaction, all within a few comments. That variety is what makes the classification interesting rather than trivial.

---

## 2. Labels

Three mutually exclusive labels capturing *how* a comment engages, not *what* it says or whether I agree.

| Label | id | One-sentence definition |
|-------|----|--------------------------|
| `analysis` | 0 | A reasoned argument backed by specific, verifiable evidence — game mechanics, design comparisons, concrete examples, or cause-and-effect reasoning that explains **why**. |
| `hot_take` | 1 | A bold, confident evaluative claim or prediction stated with little or no support — rankings, "X is dead/overrated/the best", sweeping judgments **asserted** rather than argued. |
| `reaction` | 2 | An immediate emotional or personal response — hype, disappointment, jokes, nostalgia, relatability — that expresses a **feeling in the moment**, not an argument. |

**`analysis` — examples**
- "The reason the crafting feels tedious is that every recipe sends you back to a bench, so the game punishes the exact experimentation it's built around."
- "Reviews undersold how much the new parry window changes encounters — bosses that were DPS races in the beta are now about reading tells, which is why the difficulty complaints dropped."

**`hot_take` — examples**
- "Single-player games are basically a dead genre at this point, publishers just don't care anymore."
- "This is going to be the best game of the decade, no contest."

**`reaction` — examples**
- "oh man I've been waiting YEARS for this, instantly preordering lol"
- "watching this trailer gave me actual chills, I'm not okay"

The boundary stated in one sentence: **does the comment give you a reason you could check (`analysis`), assert a judgment without one (`hot_take`), or just express a feeling (`reaction`)?**

---

## 3. Hard edge cases

The genuinely ambiguous case is the **one-reason hot take**: a bold claim with a single thin piece of evidence stapled on — enough to *sound* like analysis but not actually reasoning.

> "Nintendo hasn't innovated in a decade — they're still selling the same Mario every year."

This *cites* something ("same Mario every year"), so it flirts with `analysis`, but the framing is a sweeping verdict and the "evidence" is decorative and cherry-picked, not an argument.

**Decision rule (locked before annotating):** If you removed the opinion framing and the remaining evidence would still *support* the claim through actual reasoning, label it `analysis`. If the evidence is vague, cherry-picked, or just decorative — present to sound credible but not doing real work — label it `hot_take`. The Nintendo example → **`hot_take`**.

**Second recurring edge case — analysis vs. reaction for "informed feelings":** a comment can be emotional *and* reasoned ("I'm so hyped because the devs finally fixed netcode, which killed the last game"). Rule: if the comment contains a checkable reason, it's `analysis` even when emotional; pure feeling with no reason is `reaction`.

Three concrete difficult cases I hit during annotation are documented in the README (Data → difficult examples).

---

## 4. Data collection plan

**Source:** Real, public r/Games comments from the `Games` split of the public HuggingFace dataset [`HuggingFaceGECLM/REDDIT_comments`](https://huggingface.co/datasets/HuggingFaceGECLM/REDDIT_comments) (a parquet mirror of real Reddit comments). I page the datasets-server API across 15 widely-spread offsets so the sample spans many different threads and topics rather than one conversation. Collection script: [`data_collection/collect_reddit.py`](data_collection/collect_reddit.py).

**Cleaning:** drop `[deleted]`/`[removed]`, keep comments 80–480 characters (long enough to carry an argument, short enough to label cleanly), drop quote-replies and link dumps, dedupe. This yielded ~730 clean candidates; I labeled a 480-comment random subset and balanced down to the final set.

**Target per label:** roughly balanced, ~70 per label (≥200 total), no label above ~40% of the set. r/Games skews toward reactions and hot takes, so if `analysis` came up short after the first pass I planned to keep pulling more candidate pages and label until `analysis` reached ~70 — analysis is the rarest and most important class to get enough of.

**Annotation:** LLM pre-label (Groq `llama-3.3-70b-versatile`) with the taxonomy above, followed by a human review/correction and balancing pass. Pre-labeling is disclosed in the README AI-usage section. Difficult cases are logged with the decision made.

---

## 5. Evaluation metrics

Accuracy alone is not enough because the classes are only roughly balanced and the three boundaries are not equally hard — a model can post a decent accuracy while completely failing one class. I'll report:

- **Overall accuracy** — headline comparison number for both models on the same locked test set.
- **Per-class precision, recall, and F1** — the real story. `analysis` is the class I most care about getting right (it's the rare, valuable one), and recall on `analysis` tells me whether the model actually finds reasoned comments or just defaults to the easier classes. F1 per class is the single best summary.
- **Confusion matrix** — to see the *direction* of errors. My hypothesis is the model confuses `analysis ↔ hot_take` (both are opinionated and topical; the difference is whether real evidence is present), and that's exactly the boundary the confusion matrix will expose.

Both the Groq zero-shot baseline and the fine-tuned DistilBERT are scored on the identical test split.

---

## 6. Definition of success

A classifier is genuinely useful here if it can **reliably separate reasoned analysis from confident-but-empty hot takes**, since that's the distinction a "surface the good takes" community tool would rely on. Concretely, my success criteria are:

- **Beat the zero-shot baseline** on overall accuracy by a meaningful margin (≥ 5 points). If fine-tuning doesn't beat a general model with no training, it added nothing.
- **Per-class F1 ≥ 0.60 on all three classes**, and specifically **recall on `analysis` ≥ 0.60** — a tool that misses most real analysis isn't useful, no matter its accuracy.
- **No class collapses** (no F1 ≈ 0), which would mean the model never learned that boundary.

"Good enough for deployment" in a real community tool would be all per-class F1 ≥ 0.70 with calibrated confidence, so a moderator could auto-surface high-confidence `analysis`. I'm treating ≥ 0.60 as the bar for *this* 200-example project and ≥ 0.70 as the aspirational deployment bar.

---

## AI Tool Plan

There's no implementation code to generate in this project, so AI tools help in three specific places:

**Label stress-testing.** Before annotating, I gave the three definitions + the edge-case description to an LLM and asked it to generate 8 comments that sit on the `analysis`/`hot_take` boundary. The ones I couldn't classify cleanly told me my boundary was fuzzy, which is what produced the "remove the framing — does real evidence remain?" decision rule in §3.

**Annotation assistance.** I use Groq `llama-3.3-70b-versatile` to pre-label the candidate comments ([`data_collection/label_with_groq.py`](data_collection/label_with_groq.py)), then review and correct. I track which examples were model-pre-labeled (all of them) and disclose this in the README. The review pass specifically re-checks every `analysis` label, since that's the class the model is most likely to over-assign.

**Failure analysis.** After fine-tuning, I'll paste the fine-tuned model's wrong predictions into an LLM and ask it to find a systematic pattern (a confused label pair, an effect of comment length, sarcasm) before I write the evaluation. I'll then re-read those examples myself to confirm or discard the pattern — the model's suggestion is a lead, not a conclusion.

---

## Notebook / training plan

- **Base model:** `distilbert-base-uncased`, classification head with 3 labels.
- **Pipeline:** the provided Colab notebook (Sections 1–6) on a T4 GPU. Fill in `LABEL_MAP` (analysis=0, hot_take=1, reaction=2), upload `data/takemeter_dataset.csv`, write the Groq baseline prompt (same taxonomy as the labeler), run baseline → fine-tune → compare → export.
- **Hyperparameter decision to document:** *(Planned)* start from the defaults (3 epochs, lr 2e-5, batch 16) and rely on `load_best_model_at_end`. *(Diverged — see README.)* The defaults silently broke training: with ~145 train examples at batch 16, 3 epochs ≈ 30 steps but `warmup_steps=50`, so the LR never finished ramping and the model never learned (hot_take F1 = 0). Fixed to 10 epochs / warmup 10 / lr 3e-5 so total steps exceed warmup.
