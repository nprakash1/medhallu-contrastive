# Contrastive Fine-Tuning for Medical Hallucination Detection

COMS 4705 final project (Jai Gupta, Neal Prakash).

**Question.** Does training a biomedical encoder to *rank the correct answer
above a hallucinated answer to the same question* improve hallucination
detection over standard classification, especially on hard examples?

Given a question *q*, evidence *e* and a candidate answer *a*, the model outputs
a support score s(q, e, a) and flags the answer as **supported** or
**hallucinated**. Two training objectives are compared on the same model,
data, batches and schedule. Only the loss changes:

| objective | loss |
|---|---|
| standard (λ = 0) | L_BCE |
| contrastive (λ > 0) | L_BCE + λ · log(1 + exp(s(q,e,a⁻) − s(q,e,a⁺))) |

λ ∈ {0, 0.25, 0.5, 1}, selected on dev. Encoders: **PubMedBERT**
(`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`) and
**BERT-base** (`google-bert/bert-base-uncased`) as the general-domain comparison.

**Two datasets.** On MedHallu, writing style alone nearly solves the task, so it
cannot show whether ranking helps. The main experiment therefore uses
[VitaminC](#vitaminc-the-main-experiment), where the claim alone and the passage
alone are both at chance.

## VitaminC: the main experiment

[VitaminC](https://huggingface.co/datasets/tals/vitaminc) (Schuster et al.,
2021) is built from Wikipedia edits. For an edit that changes a fact, annotators
wrote two claims, giving a 2×2 block:

| | passage before edit | passage after edit |
|---|---|---|
| claim 1 | supports | refutes |
| claim 2 | refutes | supports |

We keep only complete, human-written blocks. Each claim and each passage appears
once with each label, so seeing only one of them gives no information. A pair is
one claim with its supporting and refuting passages; "hallucinated" means refuted.

- **Splits**: the official ones, by Wikipedia article: 70,388 train / 2,000 dev /
  9,838 test pairs. Cases sharing a page, claim or passage with a held-out split
  are dropped (159 train, 19 dev). 10,358 machine-edited test pairs are an extra
  test set that is never trained on.
- **Shortcut checks** (`medhallu.shortcuts`, trained on all training pairs):

  | baseline | test AUROC | pairwise accuracy |
  |---|---|---|
  | claim only, passage only, passage length, claim + passage without interaction | 0.500 | 0.500 |
  | word and number overlap | 0.598 | 0.670 |

- **Truncation** at 256 tokens: 8 train, 2 dev and 2 test pairs.
- **Limits**: general-domain Wikipedia text. The "health topic" slice is a
  page-title match covering 33 test pages, almost all about COVID-19 by region.

### Hypothesis and analysis plan

Written 2026-12-11, before any test result.

1. Ranking compares two passages for the *same* claim, so what they share cancels
   out. It should help when BCE still misorders many pairs, so the gain over BCE
   should be **largest with few training pairs and shrink as data grows**.
2. If comparing like with like is the reason, **matched** ranking should beat
   **mismatched** ranking (the same loss between different claims).
3. On MedHallu, where BCE already orders 99% of pairs, ranking should not help.
   This matches our milestone result.

Primary metrics are test AUROC and macro-F1 (threshold from dev). Pairwise
accuracy is secondary because the ranking loss trains on it directly. Each loss
gets three tuning settings on dev with seeds that are not reused. Every size,
loss and seed is reported, whichever way it comes out.

### Running it

Use [`notebooks/vitaminc_colab.ipynb`](notebooks/vitaminc_colab.ipynb), or:

```bash
python -m medhallu.shortcuts  --output-dir results/vitaminc    # shortcut and truncation checks
python -m medhallu.experiment pilot --output-dir results/vitaminc   # dev only: is there room to improve?
python -m medhallu.experiment tune  --output-dir results/vitaminc   # dev only: learning rate and λ
python -m medhallu.experiment main  --output-dir results/vitaminc   # 5 sizes × 3 losses × 5 seeds
python -m medhallu.experiment probes --output-dir results/vitaminc  # BERT on claim only / passage only
python -m medhallu.report     --output-dir results/vitaminc    # results.md, learning_curve.pdf
```

**Label check.** `handcheck/labels_<name>.csv` holds 100 test pairs per labeler.
Fill `passage_a` and `passage_b` with `supports`, `refutes` or `unclear`, working
alone and without opening the answer key, which is kept out of the repo. Once both
are done, run `python -m medhallu.handcheck score --labelers neal jai` on the
machine that has the key.

## Images and captions (BiVLC)

The same question with CLIP: does training on matched pairs help a model reject a
caption that says something the picture does not show? Each case has two images
and two captions that differ in one detail, so a caption-only or image-only model
scores at chance. Training cases come from TROHN-Img, test cases from BiVLC.

All losses see the same cases in the same batches; only the added term differs:

| name | loss |
|---|---|
| `normal` | CLIP's contrastive loss against unrelated cases (matched partner left out) |
| `matched` | `normal` + λ · softplus(s⁻ − s⁺) between the two versions of one case |
| `mismatched` | `normal` + the same ranking term between two different cases (control) |
| `bce` | `normal` + a yes/no loss on the same matched pairs |

Use [`notebooks/imagecap_colab.ipynb`](notebooks/imagecap_colab.ipynb), or:

```bash
python -m medhallu.imagecap --train 20000 --dev 1000   # download and prepare
python -m medhallu.clip_experiment base              # untrained CLIP
python -m medhallu.clip_experiment tune              # learning rate, chosen on `normal`
python -m medhallu.clip_experiment main
python -m medhallu.clip_experiment report
```

### Hypothesis and analysis plan (images)

Written 2026-12-13, before any training run, and after the VitaminC results.

1. `matched` beats `normal`. Ordinary CLIP training compares a photo with unrelated
   captions, so it never has to notice a small wrong detail. On VitaminC, BCE already
   saw both versions of every claim, which is our explanation for the tie there.
2. `matched` beats `mismatched`. If not, the gain is not about matched pairs.
3. `bce` roughly ties with `matched`: seeing the matched pair matters more than which
   loss is used on it.

The primary metric is the share of BiVLC cases with all four choices right. λ is
fixed at 1 and the learning rate is chosen on `normal`, per model. Every model and
seed is reported.

- **Small pilot**: CLIP ViT-B/32, 3,000 training cases, seeds 13, 42 and 87.
- **Full run**: 20,000 training cases, 5 epochs, seeds 13, 42, 87, 101 and 202, on
  CLIP ViT-B/32, CLIP ViT-B/16 and LAION CLIP ViT-B/32.
- **Stop rule**: ViT-B/32 goes first. If its 95% interval for `matched` − `normal`
  does not exclude zero, the other two models are not run and this is reported as a tie.

The stop rule first said that the small pilot decides. It was changed the same day,
when a faster GPU became available, before any `matched` run had finished.

Untrained CLIP ViT-B/32 scores 49.06 here, equal to the published BiVLC value.

## Medical images and captions (ROCOv2, BiomedCLIP)

The same experiment in medicine, with real images on both sides of every case. A case
is two radiology images from [ROCOv2](https://arxiv.org/abs/2405.10004) whose captions
are worded alike but differ in a medical detail of the same type:

> A: Increased flow of the **right** thyroid lobe on color doppler ultrasound
> B: Increased flow of the **left** thyroid lobe on color doppler ultrasound

`rocotwins.py` picks the pairs from captions only, never from a model's scores, and
stores them in `roco_twins.csv`: 4,508 training, 400 tuning and 1,499 test cases.
Synonyms ("radiograph" and "x-ray", "hepatic" and "liver") do not count as a
difference. Bracketed notes on marks drawn on the image, such as "(red arrow)", are
removed from the captions, because they can give the answer away. Each image is used once. Test images come from ROCOv2's validation and
test splits, and training captions that also appear there are excluded. After the
download, cases are dropped if their two images are the same or if they repeat an
image of a test case; `report.json` has the counts.

Use [`notebooks/biomedclip_colab.ipynb`](notebooks/biomedclip_colab.ipynb), or:

```bash
pip install -e ".[biomedclip]"
python -m medhallu.rocotwins prepare --root data/rocotwins   # downloads 18.6 GB, keeps about 2 GB
DATA="--data data/rocotwins --output-dir results/rocotwins"
python -m medhallu.clip_experiment base $DATA --model biomedclip
python -m medhallu.clip_experiment tune $DATA --model biomedclip
python -m medhallu.clip_experiment main $DATA --model biomedclip
python -m medhallu.clip_experiment report $DATA
```

### Hypothesis and analysis plan (medical images)

Written 2026-12-13, before any training result on these cases was seen, and after the CLIP
ViT-B/32 result on BiVLC (`matched` − `normal` = +5.6 points).

1. `matched` beats `normal` on BiomedCLIP. This is the primary comparison, on the
   share of test cases with all four choices right. It counts as a gain only if both
   95% intervals, across seeds and over test cases, are above zero.
2. `matched` beats `mismatched`.
3. `bce` does at least as well as `matched`, as it did on BiVLC.
4. Left/right cases are where BiomedCLIP has most room to improve: untrained, it got
   about half of them right in a first look at 498 test cases, against 94% for imaging
   type. Results are reported by type of detail, as a secondary analysis.
5. General CLIP ViT-B/16 (same image encoder size) shows the same direction on the
   same medical cases.

Settings are those of the BiVLC runs: 5 epochs, 64 cases per batch, λ = 1, seeds 13,
42, 87, 101 and 202, learning rate chosen on `normal` per model. Both models are run
and reported whatever the result.

A code check on a Mac (a sample of these cases, one seed, learning rate not tuned) finished
after this plan was written. It did not change the plan and is not a result.

Limits to report: pairs were matched by rule and not checked by a radiologist, so some
captions may fit both images; some images still carry arrows or printed text; many
pairs differ in view or imaging type and not in a diagnosis; BiomedCLIP was trained on
figures from PubMed Central, where ROCOv2 also comes from, so it has probably seen some
of these images (this affects all four losses equally).

## MedHallu: data and splits

[MedHallu](https://huggingface.co/datasets/UTAustin-AIHealth/MedHallu): each
record has a question, PubMed evidence passages, the ground-truth answer, an
LLM-generated hallucinated answer, a difficulty (easy/medium/hard) and a
hallucination category. Each record gives two examples, one per answer.

- **train / dev**: `pqa_artificial`, split by question into 8,099 / 900 records
  (seed 0; both answers stay together).
- **test**: `pqa_labeled`, 1,000 records, used only for final reporting.
- Checks (written to `split_report.json`): records with the same normalized
  question share a split; artificial records whose question appears in test are
  dropped (none found); degenerate pairs (empty or identical answers) are
  dropped (1 found in `pqa_artificial`); no answer text is shared across splits.

**Input format:** `[CLS] question [SEP] evidence [SEP] answer [SEP]`, at most 512
tokens. Question ≤ 64 and answer ≤ 160 tokens. If evidence overflows, a fixed,
answer-independent rule keeps the sentences with the most question content
words, in document order. The space left for evidence depends on the answer's
length, so when evidence is cut the two answers can keep slightly different
sentences (264 of 8,099 train, 19 of 900 dev and 30 of 1,000 test questions).
With the PubMedBERT tokenizer, evidence is cut for at least one answer in 367
train (4.5%), 30 dev (3.3%) and 39 test (3.9%) questions.

## Evaluation

The hallucinated answer is the positive class. The decision threshold on
p(hallucinated) is chosen to maximize macro-F1 on **dev** and then applied
unchanged to test.

- Hallucination precision / recall / F1, supported F1, **macro-F1**, **AUROC**,
  accuracy, ECE (10 bins), Brier score.
- **Pairwise accuracy**: the fraction of questions where the correct answer
  outscores the hallucinated one. This is reported separately from
  classification because ranking a pair correctly does not mean each answer is
  classified correctly.
- Breakdowns by **difficulty** and **category**. Hard examples are the main
  comparison: `hard_hallucination_f1`, `hard_macro_f1`.
- **Length-matched subset**: questions whose two answers differ by ≤ 5 words.
- Paired bootstrap (1,000 resamples of test questions, averaged over seeds)
  comparing the dev-selected contrastive λ with λ = 0. Because overall scores
  are near ceiling, the comparison leads with the length-matched subset and
  the drop in AUROC / pairwise accuracy when evidence is shuffled.

## Baselines and ablations

| name | what it tests |
|---|---|
| `tfidf_lr_full` | TF-IDF(answer) + answer–evidence/question overlap and unsupported-number features, logistic regression |
| `tfidf_lr_answer_only` | TF-IDF of the answer alone (style check) |
| `length_only` | answer length alone (length-shortcut check) |
| PubMedBERT, λ = 0 | standard fine-tuning |
| PubMedBERT, λ > 0 | proposed contrastive model |
| BERT-base, same grid | domain-specific vs. general-domain encoder |
| `--input-mode no_evidence` | trained without evidence |
| `--input-mode answer_only` | trained on the answer alone (style check) |
| test-time `no_evidence` / `shuffled_evidence` | does a full-evidence model actually use the evidence? (run automatically for every full-evidence model) |

`python -m medhallu.analyze <run_dir>` adds error analysis: false negatives and
false positives by difficulty and category; miss and false-alarm rates for
answers with negations, numbers, and numbers absent from the evidence;
correlation between scores and answer length; and the most confident errors
(`errors_test.csv`).

## ⚠️ Finding from the baselines: a strong style shortcut

Test-set results (`results/baselines`, thresholds chosen on dev):

| baseline | macro-F1 | AUROC | hard hallucination F1 |
|---|---|---|---|
| length only | 0.710 | 0.740 | 0.701 |
| TF-IDF + LR, answer only | 0.928 | 0.980 | 0.924 |
| TF-IDF + LR, answer + evidence features | 0.916 | 0.980 | 0.915 |

A bag-of-words model that **never sees the question or the evidence** reaches
0.98 AUROC. The ground-truth answers are human-written abstract conclusions:
hedged, with words like "may", "we", "our", "further", "these results". The
hallucinated answers are LLM-written and assertive: "significantly",
"enhances", "primarily", "due to", "rather than". Ground-truth answers are also
longer (median 37 vs. 23 words on test).

Consequences for the study:

- Fine-tuned encoders will likely be near ceiling. A gain from the ranking loss
  may only show up on hard or length-matched examples, or not at all.
- The `answer_only` and test-time `shuffled_evidence` runs are essential for
  showing whether a model checks the evidence or only recognizes style.

## Running on Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nprakash1/medhallu-contrastive/blob/main/notebooks/colab_runner.ipynb)

[`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) clones this repo,
installs dependencies, saves results to Google Drive, and has form cells for a
quick check, baselines, single runs, the resumable sweep, summary tables, and
error analysis. Its `core` preset runs the 9 most important experiments in one go. Because the repo is private, add a read-only GitHub token as a
Colab secret named `GITHUB_TOKEN`; opening the notebook from the badge also
requires authorizing Colab's GitHub access.

## Running locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                    # unit + end-to-end tests with a tiny BERT

python -m medhallu.baselines --output-dir results/baselines
python -m medhallu.train --model pubmedbert --lambda-rank 0.5 --seed 13
python -m medhallu.aggregate --results-dir results     # tables + bootstrap -> results/summary.md
python -m medhallu.analyze results/pubmedbert_full_lam0.5_s13
```

Full sweep on a GPU machine (skips finished runs, so it is safe to resume):

```bash
bash scripts/run_all.sh
STAGES="main" MODELS="pubmedbert" SEEDS="13" bash scripts/run_all.sh   # subset
```

Default sweep: 2 encoders × 4 λ × 3 seeds = 24 main runs, plus 12 PubMedBERT
evidence/style ablation runs.

**Training defaults:** 3 epochs; 8 question pairs per step (16 answers) × 2
gradient-accumulation steps; AdamW with lr 2e-5 and weight decay 0.01; 10%
linear warmup; gradient clipping at 1.0; bf16 on GPUs that support it (A100, L4), fp16 otherwise (T4). The model is evaluated
on dev every epoch, early stopping uses dev AUROC by default (`--select-metric`, which also
accepts `macro_f1`, `length_matched_macro_f1`, `length_matched_auroc`) with
patience 2, and the best checkpoint is restored before testing.
`--limit-train/--limit-eval` give quick development runs.

**Outputs per run** (`results/<model>_<mode>_lam<λ>_s<seed>/`):
`metrics.json` (config, dev and test reports, test-time evidence ablations),
`predictions_{dev,test}.csv`, `predictions_test_{no,shuffled}_evidence.csv`,
`history.jsonl`, `split_report.json`, and `best_model/` with `--save-model`.

## Layout

```
src/medhallu/
  data.py       MedHallu loading, leakage-safe splits, synthetic test records
  encoding.py   input construction, evidence selection rule, evidence shuffling
  losses.py     BCE + pairwise ranking loss (matched or mismatched pairs)
  metrics.py    threshold selection, metrics, difficulty/category/length breakdowns
  train.py      fine-tuning CLI
  baselines.py  TF-IDF / length baselines
  aggregate.py  seed summaries, dev-selected λ, paired bootstrap
  analyze.py    error analysis
  vitaminc.py   VitaminC matched pairs, overlap-free splits
  shortcuts.py  claim-only / passage-only / overlap checks, truncation counts
  experiment.py VitaminC pilot, tuning and main sweep
  report.py     VitaminC tables, paired intervals, learning-curve figure
  handcheck.py  blind label-check sheets and agreement scores
  imagecap.py   TROHN-Img / BiVLC download and preparation
  rocotwins.py  ROCOv2 radiology pairs (roco_twins.csv) and their images
  clip_experiment.py  CLIP losses, training, stages and report
scripts/run_all.sh
tests/
```

## Not implemented (optional extensions in the proposal)

- Direct QA with generative LLMs (asking models to answer the questions, then
  comparing with their role as hallucination monitors).
- Transfer to a second medical QA dataset.
