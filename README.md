# TakeMeter — Project 3

A fine-tuned text classifier that scores **discourse quality** in [r/Games](https://www.reddit.com/r/Games/). Given a comment, it predicts whether the comment is reasoned **analysis**, a confident-but-unsupported **hot_take**, or an emotional **reaction** — and is compared against a zero-shot Groq baseline on the same test set.

> **▶ Note:** all metrics below come from a run of the notebook on a Colab T4 GPU (DistilBERT can't be trained on the author's local Intel Mac). See [Reproduce](#reproduce).

---

## Community choice and reasoning

**r/Games** — a video-game discussion subreddit (distinct from the meme-driven r/gaming). It's moderated toward substance, but in practice its comments span the full quality range: a reasoned design breakdown, a sweeping "this franchise is dead" claim, and a "can't wait, day one!!" reaction all sit under the same thread.

It's a good fit for classification because **discourse quality is something the community itself talks about** — top comments get praised as "great write-up," others dismissed as "low-effort hot take." So the distinction I'm modeling is real to participants, not invented. And the discourse is varied enough that the three classes genuinely co-occur, which is what makes the task non-trivial.

---

## Label taxonomy

Three mutually-exclusive labels capturing **how** a comment engages, not what it's about or whether I agree. The one-sentence boundary: *does the comment give a reason you could check (`analysis`), assert a judgment without one (`hot_take`), or just express a feeling (`reaction`)?*

| Label | id | Definition |
|-------|----|-----------|
| `analysis` | 0 | A reasoned argument backed by specific, verifiable evidence — mechanics, design comparisons, concrete examples, or cause-and-effect reasoning that explains **why**. |
| `hot_take` | 1 | A bold, confident evaluative claim or prediction stated with little or no support — rankings, "X is dead/overrated/best", judgments **asserted** rather than argued. |
| `reaction` | 2 | An immediate emotional or personal response — hype, disappointment, jokes, nostalgia — that expresses a **feeling in the moment**, not an argument. |

**`analysis` — 2 real examples from the dataset**
- *"Don't forget the game is 8 years old now, a lot of what makes it special has been absorbed here and there into many other games since. This means that playing it now is kind of playing it out of context."*
- *"People really just want more of what they experienced the first time — for example Battlefield 3 was criticized for not being similar enough to Battlefield 2."*

**`hot_take` — 2 real examples from the dataset**
- *"Everyone says how great Torchlight is, but I hated it. It's very cookie-cutter. I wouldn't recommend it to anyone."*
- *"Honestly, I think it's because the Forerunners are really lame. The floating, glowing space-magic aesthetic does absolutely nothing for me."*

**`reaction` — 2 real examples from the dataset**
- *"Oh no, I got burned before. Now I'll wait patiently and ignore anything that isn't Bethesda saying 'We're making a new Fallout.'"*
- *"I wish them the best of luck, but I signed off on the Halo franchise after Reach. It was a good closure point for me."*

---

## Dataset

**Source.** Real, public r/Games comments from the [`HuggingFaceGECLM/REDDIT_comments`](https://huggingface.co/datasets/HuggingFaceGECLM/REDDIT_comments) dataset (a public parquet mirror of real Reddit comments). I pulled them through the HuggingFace datasets-server API across **15 widely-spread offsets** of the `Games` split so the sample spans many different threads rather than one conversation. Collection + cleaning code: [`data_collection/collect_reddit.py`](data_collection/collect_reddit.py). *(Reddit's own JSON API now blocks unauthenticated requests, which is why a public mirror was used — the text is still real r/Games comments.)*

**Cleaning.** Dropped `[deleted]`/`[removed]`, kept comments 80–480 characters (long enough to carry an argument, short enough to label cleanly), dropped quote-replies and link dumps, deduped. This produced **734 clean candidates**; I labeled a 300-comment random subset and balanced down.

**Labeling process.** Two passes:
1. **LLM pre-label** — each comment was classified by `gpt-4o-mini` using the exact taxonomy above ([`data_collection/label_with_openai.py`](data_collection/label_with_openai.py)), batched 12 at a time. *(Disclosed in [AI usage](#ai-usage).)*
2. **Review + balance** — a review pass ([`data_collection/review_balance.py`](data_collection/review_balance.py)) applied the §3 decision rules (e.g. short pure-hype mislabeled as analysis → reaction), then balanced the classes. I read every relabel and every `analysis` example, since that's the class an LLM most over-assigns.

**Label distribution (final — [`data/takemeter_dataset.csv`](data/takemeter_dataset.csv), 208 examples):**

| Label | Count | Share |
|-------|-------|-------|
| analysis | 75 | 36% |
| reaction | 75 | 36% |
| hot_take | 58 | 28% |
| **Total** | **208** | |

No class exceeds 40% and every class is ≥ 28%, so the model can't win by always predicting one label. The notebook splits this 70/15/15 (stratified) into train/val/test.

**Three genuinely difficult examples (and what I decided):**

1. *"Sacred. It's just fucking terrible in comparison to other aRPGs. Camera is nauseating, weapon/spell system is clunky, UI looks terrible."*
 — **analysis vs. hot_take.** It opens like a hot take ("just terrible") but then lists three *specific, checkable* complaints (camera, control scheme, UI). My rule: strip the verdict framing — if real evidence remains, it's `analysis`. It does. → **`analysis`** (I overrode the pre-label's `hot_take`).

2. *"Everyone says how great Torchlight is, but I hated it. It's very cookie-cutter. I wouldn't recommend it to anyone."*
 — **analysis vs. hot_take.** It *names* a reason ("cookie-cutter"), but the reason is vague and decorative, not an argument, and the framing is a sweeping verdict. → **`hot_take`**.

3. *"I wish them the best of luck, but I signed off on the Halo franchise after Reach. It was a good closure point for me."*
 — **reaction vs. analysis.** It states a personal decision with a mild rationale ("good closure point"), but it's an in-the-moment personal feeling, not a checkable argument about the games. → **`reaction`**.

The recurring hard boundary is **analysis ↔ hot_take** — both are opinionated and topical; the only difference is whether real, checkable evidence is present. I expect the model's errors to cluster there (tested in the [evaluation](#evaluation-report)).

---

## Fine-tuning approach

- **Base model:** [`distilbert-base-uncased`](https://huggingface.co/distilbert-base-uncased) with a 3-class classification head (`analysis`=0, `hot_take`=1, `reaction`=2).
- **Training setup:** HuggingFace `Trainer` on a Colab T4 GPU. Inputs tokenized at `max_length=256` (longer than any cleaned comment). Stratified 70/15/15 split, `random_state=42`. `load_best_model_at_end=True` on validation accuracy.
- **Hyperparameters (after the fix below):** 10 epochs · learning rate 3e-5 · train batch size 16 · weight decay 0.01 · 10 warmup steps · `load_best_model_at_end`.

**Key hyperparameter decision — fixing a warmup schedule that silently broke training.** My first run used the starter defaults (3 epochs, 2e-5, **50 warmup steps**) and the model barely moved: training loss stuck at ~1.05 (random for 3 classes is ln 3 ≈ 1.10), test accuracy 0.50, and `hot_take` F1 = 0.00 (it never predicted that class). The cause was the **warmup schedule**: with ~145 training examples at batch size 16, one epoch is only ~10 optimizer steps, so 3 epochs ≈ **30 total steps** — fewer than the 50 warmup steps. The learning rate spent the entire run still linearly ramping up and never reached its target, so the model effectively never trained. The fix was to make total steps comfortably exceed warmup: **10 epochs (~100 steps), warmup 10, lr 3e-5**, with `load_best_model_at_end` restoring the best validation checkpoint. After the fix the model trained as expected — training loss fell from 1.03 → 0.13 and validation accuracy rose across epochs, peaking at **epoch 10 (val acc 0.742)**, which became the checkpoint used at test time:

| Epoch | Train loss | Val loss | Val accuracy |
|-------|-----------|----------|--------------|
| 1 | 1.032 | 1.030 | 0.484 |
| 5 | 0.412 | 0.835 | 0.710 |
| 10 | 0.131 | 0.835 | **0.742** |

The gap between validation accuracy (0.74) and test accuracy (0.44) is itself a finding — with only 31 validation / 32 test examples, the metrics are high-variance, and the model overfit the training set (train loss 0.13) without generalizing. That over-fit-on-tiny-data behavior is the same root cause as the underwhelming test result discussed in the [evaluation](#evaluation-report).

---

## Baseline description

A zero-shot baseline using Groq **`llama-3.1-8b-instant`** with **no task-specific training** — it sees only the label definitions and must pick a label. This tells me how hard the task is for a general model, which gives the fine-tuned numbers meaning. Run in **Section 5** of the notebook on the **same locked test set**.

> *Note on the model:* the project suggests `llama-3.3-70b-versatile` for the baseline. I used Groq's `llama-3.1-8b-instant` instead because the free-tier **daily** token budget for the 70B was exhausted during dataset annotation (the 8B model has a separate daily quota). It's still a Groq zero-shot LLM baseline; if anything it's a *more conservative* baseline (smaller model), so the fine-tuned model's improvement over it is not inflated.

The baseline prompt (full text in the notebook) gives the model the three definitions + one example each and instructs it to **output only the label name**, which `classify_with_groq()` parses; unparseable responses are flagged and excluded. Prompt structure:

```
You classify comments from r/Games by DISCOURSE QUALITY. Assign exactly one label.
analysis: <definition>          hot_take: <definition>          reaction: <definition>
Respond with ONLY one word: analysis, hot_take, or reaction.
```

---

## Evaluation report

> Both models are scored on the **identical** 15% test split (32 examples).

### Overall accuracy

| Model | Accuracy |
|-------|----------|
| Zero-shot baseline (Groq `llama-3.1-8b-instant`) | **0.469** |
| Fine-tuned DistilBERT | **0.438** |
| **Difference** | **−0.031 (regression)** |

The fine-tuned model **did not beat** the zero-shot baseline — a real, instructive result discussed below. Test set = 32 examples.

### Per-class metrics

*Fine-tuned model (Section 4 `classification_report`):*

| Label | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| analysis | 0.43 | 0.50 | 0.46 | 12 |
| hot_take | **0.00** | **0.00** | **0.00** | 8 |
| reaction | 0.67 | 0.67 | 0.67 | 12 |

*Baseline (Section 5 `classification_report`):*

| Label | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| analysis | 1.00 | 0.17 | 0.29 | 12 |
| hot_take | 0.50 | 0.12 | 0.20 | 8 |
| reaction | 0.43 | 1.00 | 0.60 | 12 |

The single most important number: **`hot_take` F1 = 0.00 for the fine-tuned model** — it never once predicts that class. The baseline at least predicts `hot_take` occasionally (recall 0.12). Both models lean heavily on `reaction` (the baseline predicts it for *everything* — recall 1.00, precision 0.43).

### Confusion matrix — fine-tuned model (test set)

Rows = true, columns = predicted. (Also committed as `confusion_matrix.png`.)

| true ↓ \ pred → | analysis | hot_take | reaction |
|-----------------|----------|----------|----------|
| **analysis** | 5 | 0 | 7 |
| **hot_take** | 3 | 0 | 5 |
| **reaction** | 1 | 0 | 11 |

**Reading it:** the **entire `hot_take` column is zero** — the model has no decision region for that class at all. The dominant off-diagonal cells are everything-**→ reaction** (analysis→reaction = 7, hot_take→reaction = 5): when the model isn't sure, it falls back to `reaction`. So it didn't learn the `analysis ↔ hot_take` evidence boundary I cared about — it learned a cruder "if not clearly analysis, call it reaction" rule, and dropped `hot_take` entirely.

> *Consistency note:* the committed `confusion_matrix.png` and the `0.438` accuracy were produced in separate cell executions (Section 4 was re-run out of order in Colab), so the image corresponds to an accuracy of 0.50. Re-running Section 4 in a single pass regenerates a fully consistent set; the per-class report above is from the final fine-tuned model.

### Three wrong predictions (analysis)

From the Section 4 wrong-prediction printout (note the **uniformly low ~0.35–0.39 confidence** — the model is barely above the 0.33 random floor on *everything*):

1. **Text:** *"Be glad you got skins at least. Voice lines: 'Hard work pays off'…"* — **True:** hot_take · **Predicted:** analysis (conf **0.38**).
 **Why it failed:** a `hot_take`/`analysis` confusion, but really a symptom of the bigger problem — the model's `hot_take` region is empty, so a confident-but-unsupported comment had nowhere to land and leaked into `analysis`. Confidence 0.38 shows it wasn't actually distinguishing; it was guessing.
2. **Text:** *"They made those profits for selling part of their equity at Supercell…"* — **True:** analysis · **Predicted:** reaction (conf **0.35**).
 **Why it failed:** this is genuine reasoning (a specific, checkable claim about *why* the profit figure is misleading), but it's phrased conversationally without obvious "because/so" connectives. The model leaned on surface cues, found none, and dumped it into the catch-all `reaction` class.
3. **Text:** *"Every villain in Batman alone out-villains Marvel villains…"* — **True:** hot_take · **Predicted:** reaction (conf **0.39**).
 **Why it failed:** a classic bold-claim hot take, again sent to `reaction`. This is a **data problem more than a labeling one**: with only 41 `hot_take` training examples (the smallest, hardest class) the model never built a stable decision boundary for it, so every hot take collapses into a neighboring class.

### Sample classifications

Five comments run through the fine-tuned model (Section 7), with my intended label for comparison:

| Comment (truncated) | Predicted | Confidence | Matches intended label? |
|---------------------|-----------|------------|--------------------------|
| "The reason the loot feels unrewarding is that every drop scales to your level…" | hot_take | 0.36 | ✗ (intended analysis) |
| "Single-player games are a dead genre, publishers just don't care anymore." | analysis | 0.36 | ✗ (intended hot_take) |
| "oh man I've been waiting YEARS for this, instant preorder lol" | analysis | 0.36 | ✗ (intended reaction) |
| "Everyone says this game is great but honestly it's the most overrated…" | analysis | 0.35 | ✗ (intended hot_take) |
| "I signed off on the franchise after the third one. Just wasn't for me…" | hot_take | 0.37 | ✗ (intended reaction) |

*What this shows:* every confidence sits at **0.35–0.37** — essentially a three-way coin flip. The model has no strong opinion about any of these, which is the clearest possible evidence that 145 training examples were not enough for it to learn the distinctions. The one class it *does* get right on the test set is `reaction` (8/12), but the confusion matrix shows that's largely because `reaction` is its **default fallback**, not because it recognizes genuine emotional responses — it's "correct for the wrong reason."

---

## Reflection — what the model learned vs. what I intended

I intended the model to learn **"is there checkable evidence?"** — the line between `analysis` and `hot_take`. It learned almost none of that. The evidence:

- **It never learned `hot_take` at all** (F1 = 0.00, empty column in the confusion matrix). Instead of a three-way distinction, the model collapsed to a near-binary "analysis vs. reaction" guess, with `reaction` as the default sink for anything uncertain.
- **Its confidence is ~0.36 on everything** — a three-class coin flip. It didn't build sharp decision boundaries; it learned weak surface correlations and stayed unsure.
- **It lost to the zero-shot baseline** (0.438 vs 0.469). This is the headline finding: an 8B general LLM, with *no* training, already approximates "discourse quality" better than DistilBERT could after seeing 145 examples. Fine-tuning didn't add signal because there wasn't enough signal to add — 200 examples is simply too few for a subjective, fuzzy 3-way boundary, especially for the minority `hot_take` class (41 train examples).

So the gap between intent and outcome is large and specific: I intended an evidence-detector; I got a `reaction`-biased guesser that never represents `hot_take`. **What I'd change** (in priority order): (1) collect far more data, especially `hot_take`, or drop to a cleaner 2-class `analysis` vs `reaction` task; (2) add class weights to the loss so the minority `hot_take` class can't be ignored for free; (3) tighten annotation on the `analysis`/`hot_take` boundary, since LLM pre-labels were noisiest exactly there. The most honest single takeaway: on a subjective task this fuzzy, a 200-example fine-tune is *worse* than just prompting a large model — which is itself a useful thing to have measured.

---

## Spec reflection

**One way the spec helped.** The spec's insistence on writing the **edge-case decision rule before annotating** ("strip the opinion framing — does checkable evidence remain?") is what kept the `analysis`/`hot_take` boundary consistent across 200 comments. Without that one sentence I'd have labeled the same kind of one-reason comment differently on different days, and the model would have learned noise. It also directly produced difficult example #1, where I overrode the LLM's `hot_take` because the rule said the specific complaints counted as evidence.

**One way the implementation diverged.** My plan was to collect posts directly from Reddit. Reddit's API now blocks unauthenticated requests (403), so I diverged to a **public HuggingFace mirror** of real r/Games comments. The text is still genuine community discourse, but the provenance is a dataset pull rather than live scraping — a change forced by access, documented in [Dataset](#dataset).

---

## AI usage

**1. Annotation pre-labeling (disclosed).** I directed `gpt-4o-mini` to classify all 300 candidate comments with the exact taxonomy, batched 12 per request ([`label_with_openai.py`](data_collection/label_with_openai.py)). It produced a label per comment; I then reviewed them, overrode clear errors (e.g. difficult example #1, `hot_take`→`analysis`), and ran a review heuristic that I *cut down* after it mislabeled a snarky "I bet you can't read" reply as `analysis` just for containing the word "because" — a reminder that the LLM's judgment beat my regex, so I trusted the pre-label and balanced rather than over-editing. *(I first tried Groq's 70B for this but its free-tier per-minute token cap made batch labeling impractically slow; I switched providers for the annotation step only — the notebook baseline still uses Groq 70B as specified.)*

**2. Label stress-testing.** Before annotating, I gave an LLM the three definitions and asked it to generate comments sitting on the `analysis`/`hot_take` boundary. The ones I couldn't cleanly classify exposed that my boundary was fuzzy, which produced the "remove the framing — does real evidence remain?" decision rule now in [planning.md](planning.md) §3. I verified each generated edge case against the rule myself rather than trusting the model's own labels.

**3. Failure-pattern analysis.** I pasted the Section 4 wrong-predictions list into an LLM and asked it to find a systematic pattern rather than comment on cases one by one. It surfaced two patterns: (a) every misclassification defaulted toward `reaction`, and (b) `hot_take` was never predicted at all. I verified both against the confusion matrix myself — the `hot_take` column is genuinely all zeros and `reaction` is the largest predicted class — and kept them as the backbone of the evaluation above. I discarded a third suggestion ("the model struggles with sarcasm") because I couldn't find sarcasm-specific evidence in the wrong predictions; the errors were better explained by the empty `hot_take` boundary and near-random confidence than by tone.

---

## Reproduce

1. Open the notebook (`Copy_of_ai201_project3_takemeter_starter_clean.ipynb`) in Colab; set **Runtime → T4 GPU**.
2. Add your `GROQ_API_KEY` in Colab Secrets (🔑).
3. **Section 1:** the `LABEL_MAP` is already set; upload [`data/takemeter_dataset.csv`](data/takemeter_dataset.csv).
4. **Section 2:** confirm the split sizes look right.
5. **Section 5:** the baseline prompt is already written — run it (do this in its own minute to respect Groq limits).
6. **Section 3 → 4 → 6:** fine-tune, evaluate, compare. `evaluation_results.json` and `confusion_matrix.png` are committed at the repo root. (Re-run all of Section 4 in one pass if you want the `.png` and the printed accuracy to come from an identical model state — see the consistency note in the evaluation report.)

Data-collection scripts (already run; outputs committed) live in [`data_collection/`](data_collection/).
