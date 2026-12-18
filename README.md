# Can contrastive learning teach medical encoders to notice reversed findings?

COMS 4705 final project · Jai Gupta and Neal Prakash

"The treatment **raised** survival" and "the treatment **lowered** survival" differ by one word, but
only one can be true of a study. Medical search tools rely on **text encoders**, models that turn texts
into vectors so that matching texts can be found. We ask whether encoders notice a reversed finding,
and how to train them to.

**Our answer:** ordinary training does not teach this. Changing one training example per passage does,
in three of the four encoders we tested. Trained on findings labeled by doctors, an encoder comes within about
2 points of an off-the-shelf language model 70 times larger on those findings.

## The idea

**Contrastive learning** shows a model a passage, its true conclusion and several wrong ones, called
**negatives**. The model learns to score the true conclusion highest, so it only learns what it needs
to reject the negatives.

Here is a real case from our test set. After surgery, urinary problems were reported by 1 of 15 patients
with nerve monitoring and 6 of 15 without it. The true conclusion says that monitoring was
associated with **lower** rates.

| Negative | What it says | What the model needs to reject it |
|---|---|---|
| Unrelated | A conclusion from another study | The topic |
| Similar topic | The closest conclusion from another study | A finer sense of topic |
| **Reversed** | Monitoring was associated with **higher** rates | **The finding itself** |

Training normally uses unrelated negatives. The encoder trained that way picks the reversed conclusion in
this case. The one trained with reversed negatives picks the true one.

## Main experiment

We train PubMedBERT, an encoder pretrained on medical papers. Each true conclusion competes with 23 from
other studies plus **one extra negative, the only thing we change**. Then we run three tests:

- **Reversal test:** choose between a true conclusion and its reversal (116 studies).
- **Trial test:** choose whether a treatment increased or decreased an outcome, in 600 clinical trial
  papers labeled by medical doctors.
- **Retrieval:** find a passage's own conclusion among all 116.

| Extra negative | Reversal test | Trial test | Retrieval |
|---|---:|---:|---:|
| Before fine-tuning | 73.3 | 60.4 | 52.6 |
| Unrelated | 52.6 | 56.1 | 96.7 |
| Similar topic | 49.9 | 53.4 | **98.3** |
| **Reversed** | **80.7** | 79.2 | 92.8 |
| Reversed, yes/no loss | 79.4 | **81.5** | 83.6 |

Accuracy in percent, averaged over five training runs. Guessing scores 50 on the first two tests and 0.9 on retrieval.

- **Ordinary training has a blind spot.** With unrelated negatives, the encoder becomes very good at finding
  the right study and stays near chance at telling a finding from its reversal. A published medical search
  model, MedCPT, has the same blind spot: it finds every passage's own conclusion but scores 49.7 and 50.8.
- **Reversed negatives correct it** and cost 4 points of retrieval. Using them for one passage
  in four already gives most of the gain.
- **The encoder learns to use the passage.** Given the wrong passage, its accuracy on the reversal test
  falls by 25 points. Before fine-tuning, it fell by 6.

![Accuracy as the share of reversed negatives grows, for PubMedBERT and BERT-base](saved_results/q3_figure.png)

**The gain appears in three of four encoders.** Each cell shows unrelated → reversed negatives.

| Encoder | Pretrained on | Reversal test | Trial test |
|---|---|---:|---:|
| PubMedBERT | Medical text | 52.6 → 80.7 | 56.1 → 79.2 |
| BioLinkBERT | Medical text | 56.9 → 88.4 | 61.5 → 80.6 |
| RoBERTa | General text | 50.0 → 80.3 | 53.2 → 76.3 |
| BERT-base | General text | 56.1 → 56.4 | 56.3 → 60.7 |

We expected RoBERTa not to improve, and we were wrong. We do not know why BERT-base is the exception.

**Training on findings labeled by doctors.** The reversal training set was made automatically, so we also trained
on 5,452 findings from Evidence Inference papers that are not in the trial test.

| Encoder | Extra negative | Trial test | Trial test, wrong passage | Reversal test |
|---|---|---:|---:|---:|
| PubMedBERT | Unrelated | 66.2 | 48.6 | 72.0 |
| PubMedBERT | Reversed | 86.4 | 55.2 | 77.9 |
| BioLinkBERT | Unrelated | 69.5 | 48.4 | 65.1 |
| BioLinkBERT | Reversed | 87.1 | 53.0 | 83.2 |
| Qwen2.5-7B, no training | – | 88.5 | 65.5 | 94.7 |

Reversed negatives again win on the trial test, by 20.2 and 17.6 points. Training and test now come from the same
source, so this shows how far an encoder can go, while the 79.2 above shows how well the skill transfers. On the
reversal test, this training does no better than the reversal training set.

**How close is a large language model?** Without training on this task, Qwen2.5-7B scores 94.7 and
88.5. It is about 70 times larger and reads the passage and both conclusions together. Encoders trained on trial
findings come within about 2 points of it on the trial test and rely more on the passage: with a wrong one they fall
to 53 to 55, while Qwen2.5-7B stays at 65.5. An encoder reads each text alone, so its vectors can be stored and searched.

## When do close negatives help?

Two earlier questions led to the main experiment.

1. **Does a ranking loss improve a hallucination detector?** Almost never. On MedHallu, writing style alone
   gives away the answer. On VitaminC, which has no such shortcut, the yes/no loss already sees a
   supporting and a contradicting passage for every claim, and ranking adds little.
2. **Does a close comparison help when ordinary training leaves it out?** Yes. CLIP normally compares an image
   only with unrelated captions. Adding captions that are almost right raised accuracy on everyday images
   by 5 to 6 points, on radiology images by 3 points for CLIP and by 1 for BiomedCLIP.

Together: **close comparisons help when ordinary training never shows them to the model. The exact loss
usually matters less.** RoBERTa is an exception, because it learned only with the contrastive loss.

## Limits

- The models choose between given answers. We did not test whether generated text gets better.
- We study one kind of error. Changed numbers, populations or negations may behave differently.
- The reversal test has 116 cases, was made automatically and was not checked by a medical expert. The trial
  test is the stronger evidence.
- The tests can be partly solved without reading. With no passage, Qwen2.5-7B still scores 82.3 and 74.3.
- Four encoders are too few to say which kind of pretraining helps most.
- Training on trial findings uses the same kind of data as the trial test, so its 86 to 87 is not a transfer result.

## What is in this repository

Each experiment has a notebook that runs it and a file with its results. Notebook names start with the
question they answer.

| In the report | Notebook | Saved results |
|---|---|---|
| Table 3, MedHallu | [q1_medhallu](notebooks/q1_medhallu.ipynb) | [q1_medhallu.md](saved_results/q1_medhallu.md) |
| Table 3, VitaminC | [q1_vitaminc](notebooks/q1_vitaminc.ipynb) | [q1_vitaminc.md](saved_results/q1_vitaminc.md), [longer training](saved_results/q1_vitaminc_longer_training.md), [shortcut checks](saved_results/q1_shortcut_checks.md) |
| Table 4, everyday images | [q2_image_captions](notebooks/q2_image_captions.ipynb) | [q2_image_captions.md](saved_results/q2_image_captions.md) |
| Table 4, radiology | [q2_radiology](notebooks/q2_radiology.ipynb) | [q2_radiology.md](saved_results/q2_radiology.md) |
| **Tables 5 and 6, Figure 1** | [**q3_main_experiment**](notebooks/q3_main_experiment.ipynb) | [q3_scores.csv](saved_results/q3_scores.csv), [q3_differences.csv](saved_results/q3_differences.csv) |
| Table 5, Qwen | [q3_qwen](notebooks/q3_qwen.ipynb) | [q3_qwen.csv](saved_results/q3_qwen.csv), [q3_qwen_differences.csv](saved_results/q3_qwen_differences.csv) |
| Table 5, MedCPT | [q3_medcpt](notebooks/q3_medcpt.ipynb) | [q3_medcpt.csv](saved_results/q3_medcpt.csv), [differences](saved_results/q3_medcpt_differences.csv) |
| Table 7, four encoders | [q3_other_encoders](notebooks/q3_other_encoders.ipynb) | [q3_scores.csv](saved_results/q3_scores.csv), [q3_differences.csv](saved_results/q3_differences.csv) |
| Tables 5 and 6, training on trial findings | [q3_trial_training](notebooks/q3_trial_training.ipynb) | [q3_trial_training_scores.csv](saved_results/q3_trial_training_scores.csv), [differences](saved_results/q3_trial_training_differences.csv) |
| Section 4, long passages | [q3_longer_passages](notebooks/q3_longer_passages.ipynb) | [q3_longer_passages.csv](saved_results/q3_longer_passages.csv), [q3_passage_lengths.csv](saved_results/q3_passage_lengths.csv) |
| Section 6, label check | [q3_label_check](notebooks/q3_label_check.ipynb) (paid API) | [q3_label_check.csv](saved_results/q3_label_check.csv), [scores](saved_results/q3_label_check_scores.csv) |
| Section 6, other checks | [word_counts.py](analysis/word_counts.py) | [q3_word_counts.csv](saved_results/q3_word_counts.csv), [q3_cases.csv](saved_results/q3_cases.csv) |

- [docs/methods.md](docs/methods.md): data, settings, and the predictions we wrote before running.
- [src/medhallu](src/medhallu/): code for questions 1 and 2. The question 3 notebooks contain all of their own code.
- [analysis/build.py](analysis/build.py): turns the raw scores into `saved_results`.

## Reproduce it

The repository has the code for every experiment, from downloading the data to the final tables. The notebooks
fetch the public datasets and pretrained models themselves, in the exact versions we used.

**Rerun an experiment:** open its notebook in Google Colab, choose a GPU and select *Run all*. No GitHub login is
needed. The two image notebooks and q3_medcpt need an A100 or L4 GPU.

| Notebook | Training runs | Total training time |
|---|---:|---:|
| **q3_main_experiment** | 70 | 0.5 hours |
| q3_other_encoders | 30 | 0.2 hours |
| q3_longer_passages | 30 | 0.2 hours |
| q3_trial_training | 40 | 0.6 hours |
| q3_medcpt | 10 | 0.4 hours |
| q3_qwen | none | – |
| q3_label_check | none | – |
| q1_medhallu | 9 | 0.3 hours |
| q1_vitaminc | 122 | 42 hours |
| q2_image_captions | 60 | 8 hours |
| q2_radiology | 40 | 2 hours |

Run counts leave out tuning. Times come from our Colab runs, include tuning and leave out downloads. The last three notebooks train two or three models at once,
so the wait is shorter. The label check needs the ZIP file from the main experiment and a paid Anthropic API key. Set
`SCOPE` to `all` and turn on `ALLOW_PAID_CALLS` to run it in full.

**Not in the repository:**

- **Trained model weights.** The notebooks keep only each model's scores, so the models have to be trained again.
- **Scores for every test example.** They are too large, but each notebook writes them to a ZIP file. With all the ZIP files,
  [analysis/build.py](analysis/build.py) rebuilds `saved_results` without a GPU.

**What will differ:** retrained scores change slightly between GPUs, and a language model's judgments can change. We
also read 29 difficult cases with AI assistance, which no code repeats.

**Check the code** on any computer with Python 3.10 or newer. No GPU is needed:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```
