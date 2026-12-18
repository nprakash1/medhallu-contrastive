# Methods

Details that do not fit in the [README](../README.md). Scores are explained there.

## Names

The notebooks and the question 1 and 2 tables use short names.

| Short name | Meaning |
|---|---|
| `random`, `semantic`, `factual` | Unrelated, similar-topic and reversed negative (question 3) |
| `mix25`, `mix50`, `mix75` | Reversed negatives for that share of passages, unrelated for the rest |
| `bce` | Yes/no loss (binary cross-entropy) |
| `matched`, `mismatched` | Ranking loss on the two versions of one case, or on two unrelated cases (control) |
| `normal` | CLIP's usual contrastive loss |
| `direction`, `transfer` | Reversal test, trial test |
| `1247`, `all` | Training on 1,247 or all 5,452 trial findings (`q3_trial_training`) |
| `medcpt_search`, `medcpt_reranker` | MedCPT's two search encoders, and its re-ranker (`q3_medcpt`) |
| `shuffled` | The model gets the wrong passage |
| λ | Weight of the added loss. λ = 0 means no added loss |

## Predictions written before the runs

We did not write predictions for the main experiment, so its secondary results are exploratory.

**VitaminC** (2026-12-11, before any test result)

| Prediction | Outcome |
|---|---|
| Matched ranking helps most with few training pairs, and less as data grows | Wrong. It clearly helped at one of five sizes (32,000 pairs), and that gain disappeared with twice the training |
| Matched ranking beats mismatched ranking | Only at the two largest sizes |
| Ranking does not help on MedHallu, where the yes/no loss already orders 99% of pairs | Right |

**Everyday images** (2026-12-13, before any training run)

| Prediction | Outcome |
|---|---|
| Matched ranking beats normal training | Right for all three models |
| Matched ranking beats mismatched ranking | Right for all three models |
| A yes/no loss on the same close pairs roughly ties with matched ranking | Right. Differences are at most 0.6 points |

We also planned to stop if the first model showed no clear gain. The size of the first run was increased
on the same day, when a faster GPU became available and before any matched run had finished.

**Radiology images** (2026-12-13, after the first everyday-image result and before any training result on these cases)

| Prediction | Outcome |
|---|---|
| Matched ranking beats normal training on BiomedCLIP, with both intervals above zero | Right, by 1.0 point |
| Matched ranking beats mismatched ranking | Right |
| The yes/no loss does at least as well as matched ranking | Right |
| Left/right cases have the most room to improve | Wrong. BiomedCLIP moved from 50% to about 54% with or without close negatives. Most of the gain came from the imaging view |
| General CLIP ViT-B/16 shows the same direction | Right, by 3.0 points |

**Other encoders** (2026-12-15, before any run)

| Prediction | Outcome |
|---|---|
| BioLinkBERT gains about as much as PubMedBERT | Right |
| RoBERTa gains little, like BERT-base | Wrong. It gained about as much as the medical encoders |

**Training on trial findings** (2026-12-17, written in the notebook before any run)

| Prediction | Outcome |
|---|---|
| With unrelated negatives, the trial test stays below 62% at both training sizes | Mostly wrong. Only PubMedBERT with 1,247 findings stayed below (61.6); the others reached 66.2 to 69.5. BioLinkBERT already scores 68.0 before fine-tuning |
| Reversed negatives beat unrelated ones on the trial test by at least 15 points at both sizes | Right, by 17.6 to 22.3 points |
| With reversed negatives, all 5,452 findings beat 1,247 | Right, but only by 2.5 (PubMedBERT) and 1.8 points (BioLinkBERT) |
| The reversal test improves less than with MedHallu training | Right: 77.9 against 80.7 (PubMedBERT) and 83.2 against 88.4 (BioLinkBERT) |

**MedCPT** (2026-12-17, written in the notebook before any run; only the re-ranker was trained in the run we report)

| Prediction | Outcome |
|---|---|
| MedCPT as released scores well below our PubMedBERT with reversed negatives, and close to its own score with a wrong passage | Partly right. Both parts score below it (search encoders 49.7 and 50.8, re-ranker 71.8 and 74.5), but the re-ranker scores 10 to 13 points above its wrong-passage score |
| Cross-encoders trained with unrelated negatives stay near chance | Wrong. The re-ranker stays near its released score (70.0 and 72.4) |
| Cross-encoders trained with reversed negatives beat that by a wide margin | Right, by 23.9 and 11.2 points. It nearly reaches Qwen2.5-7B on the reversal test (93.9 against 94.7) but not on the trial test (83.6 against 88.5) |

## Data

**Reversal test.** [MedHallu](https://huggingface.co/datasets/UTAustin-AIHealth/MedHallu) (revision `5150604`)
contains PubMed abstracts and their human-written conclusions. We keep conclusions with exactly one
word from a fixed list of opposites and no negation, and swap that word to reverse the finding. Training uses the
`pqa_artificial` part (1,247 passages) and testing the `pqa_labeled` part (116 passages, 88 of them increases). Exact
duplicates are removed. Near duplicates, and reversals that the passage does not rule out, can remain. A
bag-of-words classifier that sees only the conclusion scores 59.1%.

**Trial test.** [Evidence Inference](https://github.com/jayded/evidence-inference) gives text quoted from trial
papers and labels by medical doctors. We drop neutral and conflicting labels, keep one finding per paper (600, of which 334 are
increases) and write "Compared with A, B significantly increased / decreased C". These 600 findings are used only for
testing. The notebook `q3_trial_training` also trains on every directional finding from the other 2,103 papers (5,452
findings), or on a random 1,247 of them. A bag-of-words classifier trained on these findings and shown only the two
conclusions scores 61.2% on the trial test.

**Detectors.** MedHallu has 8,099 training, 900 development and 1,000 test questions, split by question.
[VitaminC](https://huggingface.co/datasets/tals/vitaminc) has 70,388 training, 2,000 development and 9,838 test
pairs. We keep only human-written sets of two claims and two passages, so every claim and every passage appears once
with each label. Cases that share a page, claim or passage with a held-out split are dropped.

**Images.** Everyday cases come from TROHN-Img (20,000 for training) and
[BiVLC](https://arxiv.org/abs/2406.09952) (2,933 for testing). The radiology pairs are ours:
`src/medhallu/rocotwins.py` pairs [ROCOv2](https://arxiv.org/abs/2405.10004) images whose captions are worded alike but differ in
one medical detail, using captions only. After removing repeated images, 4,506 training and 1,499 test cases remain. No
radiologist checked the pairs, and BiomedCLIP has probably seen some of the images, because both come from PubMed Central.

## Settings

| | MedHallu | VitaminC | Images | Question 3 |
|---|---|---|---|---|
| Training runs (seeds) | 1 | 5 | 5 | 5 |
| Epochs | 3 | Set by size | 5 | 4 |
| Learning rate | 2e-5 | 2e-5 | Chosen per model | 2e-5 |
| Batch | 16 questions | 16 pairs | 64 cases | 24 passages |
| λ | 0.25, 0.5 or 1 | 1 | 1 | – |
| Longest input (tokens) | 512 | 256 | 77 (BiomedCLIP: 256) | 288 |

Seeds are 13, 42, 87, 101 and 202. Settings marked as chosen were picked on development data. Question 3 uses a
temperature of 0.05 and the final training step, with nothing chosen on its tests. Its settings were not tuned for
each encoder.

**Training on trial findings** uses the same settings. Each batch holds 12 increases and 12 decreases from 24 different
papers, because findings from one paper can share a passage, and each unrelated negative comes from a paper outside the
batch. Findings whose two versions become identical at the 128-token limit are dropped (1 of 1,247; 8 or 9 of 5,452).

**MedCPT.** The search encoders are used as released: the article encoder reads the passage, the query encoder reads
the conclusion, and the score is the dot product of their first-token vectors. The re-ranker reads a passage and a
conclusion together. We fine-tune it on the main experiment's data, batches and seeds, with the same learning rate and
epochs, choosing among 8 candidates per passage: the true conclusion, the extra negative and 6 conclusions from other
studies. Its two tests run in 32-bit precision. A first run scored them in 16-bit precision, which produced ties, and is
not used. Reversed negatives raise the re-ranker from 70.0 to 93.9 on the reversal test and from 72.4 to 83.6 on the
trial test, but its gap between correct and wrong passages grows by only 3.7 and 2.2 points, against 23.9 and 19.0 for
PubMedBERT in the main experiment. Most of its gain is therefore a preference for likely-sounding conclusions, not
reading, and the report leaves it out.

**Versions.** The code asks for the exact dataset and model versions we used. The question 3 notebooks that reuse the main
experiment's test cases also check a fingerprint of them and stop if anything differs.

**What changes between computers.** Retrained scores move slightly with the hardware. PubMedBERT before fine-tuning is the
extreme case, because it scores a conclusion and its reversal almost equally: 73.3 on Colab, 76 to 77 elsewhere. The MedHallu
bag-of-words classifier keeps the 50,000 most common terms, and thousands of rare terms tie for the last places. Its AUROC
is always .980, but macro-F1 ranges from about .905 to .928 (.915 in the report).

**Intervals.** "Seed" intervals are 95% t-intervals over training runs. "Case" intervals resample the test cases 10,000
times. Neither covers both sources of variation.

**Label check.** Claude Sonnet 4.6 judged all 116 reversal pairs twice, once in each order. In 29 difficult cases that we
examined with AI assistance, the passage supported the original conclusion in 14, did not settle it in 14, and fit
neither version in one. These cases were picked because they were difficult, so they do not estimate the overall error rate.

## Rebuild the saved results

Every notebook ends by downloading a ZIP file with its raw scores. Put these files in `results/exports/`, with the names listed in
[analysis/build.py](../analysis/build.py), and run:

```bash
python analysis/build.py
python analysis/word_counts.py
```

`saved_results/raw_files.sha256` identifies the files behind the saved results. They are too large for this repository.
