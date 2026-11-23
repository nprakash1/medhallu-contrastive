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

## Data and splits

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
words, in document order. Both answers to a question therefore always see
identical evidence. With the PubMedBERT tokenizer, evidence overflows for
3.4% of test questions; the median input is 343 tokens.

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
  losses.py     BCE + pairwise ranking loss
  metrics.py    threshold selection, metrics, difficulty/category/length breakdowns
  train.py      fine-tuning CLI
  baselines.py  TF-IDF / length baselines
  aggregate.py  seed summaries, dev-selected λ, paired bootstrap
  analyze.py    error analysis
scripts/run_all.sh
tests/
```

## Not implemented (optional extensions in the proposal)

- Direct QA with generative LLMs (asking models to answer the questions, then
  comparing with their role as hallucination monitors).
- Transfer to a second medical QA dataset.
