"""Rebuild the tables and the figure in saved_results/ from the raw scores.

The raw scores are the ZIP files that the notebooks download. They are too large
for the repository, so put them in results/exports/ first. Needs no GPU.

    python analysis/build.py
"""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [13, 42, 87, 101, 202]
EXPORTS = {
    "medhallu": "medhallu_results.zip",
    "vitaminc": "vitaminc_results_export.zip",
    "longer_training": "vitaminc_models.zip",
    "image_captions": "imagecap_results_export.zip",
    "radiology": "biomedclip_results_export.zip",
    "main": "medical_direction_results.zip",
    "encoders": "encoder_check_results.zip",
    "longer_passages": "direction_length_results.zip",
    "qwen": "qwen_baseline_results.zip",
    "label_check": "judge_ac2afac601d0_232.zip",
    "trial_training": "trial_training_results.zip",
    "medcpt": "cross_encoder_results.zip",
}

# Names in the notebooks -> names in the report.
NEGATIVES = {
    "base": "Before fine-tuning", "random": "Unrelated", "semantic": "Similar topic",
    "mix25": "25% reversed", "mix50": "50% reversed", "mix75": "75% reversed",
    "factual": "Reversed", "bce": "Reversed, yes/no loss",
}
TESTS = {
    "direction": "Reversal test", "transfer": "Trial test", "retrieval": "Retrieval",
    "direction_shuffled": "Reversal test, wrong passage", "transfer_shuffled": "Trial test, wrong passage",
}
ENCODERS = {"pubmed": "PubMedBERT", "bert": "BERT-base", "BioLinkBERT": "BioLinkBERT", "RoBERTa-base": "RoBERTa"}
COMPARISONS = [("factual", "random"), ("factual", "base"), ("factual", "bce"), ("factual", "semantic"),
               ("random", "base"), ("bce", "base"), ("mix25", "random"), ("mix75", "random"), ("mix75", "factual")]


def summarize(values, groups, paired=False):
    """Mean of a runs x cases array, in percent, with 95% intervals.

    ``groups`` holds the cases that truly increase and those that truly decrease.
    Both count equally, so always answering "increased" scores 50%. The seed
    interval covers training randomness. The case interval (bootstrap) covers the
    choice of test cases, and is only computed for paired differences.
    """
    scores = np.mean([values[:, idx].mean(1) for idx in groups], axis=0) * 100
    n = len(scores)
    half = t.ppf(.975, n - 1) * scores.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    result = dict(mean=scores.mean(), seed_low=scores.mean() - half, seed_high=scores.mean() + half)
    if paired:
        rng = np.random.default_rng(4705)
        means = values.mean(0) * 100
        draws = [rng.choice(means[idx], (10000, len(idx))).mean(1) for idx in groups]
        result["case_low"], result["case_high"] = np.percentile(np.mean(draws, axis=0), [2.5, 97.5])
    return result


def correct(margin):
    """1 if the true conclusion scores higher, 0 if lower, 0.5 for a tie."""
    return np.sign(np.asarray(margin, float)) * .5 + .5


def load_scores(z, encoders, negatives):
    """Runs x cases arrays of correct answers, checking that every run used the same cases."""
    names = {Path(n).name: n for n in z.namelist()}
    cases, values = None, {}
    for encoder in encoders:
        for negative in negatives:
            runs = []
            for seed in [0] if negative == "base" else SEEDS:
                d = pd.read_csv(z.open(names[f"{encoder}_{negative}_{seed}.csv"]))
                keys = d[["id", "label_up", "split"]]
                cases = keys if cases is None else cases
                if not cases.equals(keys) or len(d) != 716:
                    raise ValueError("Test cases differ across runs")
                run = {}
                for split, part in d.groupby("split"):
                    run[split] = correct(part.margin)
                    run[split + "_shuffled"] = correct(part.shuffled_margin)
                top = d.loc[d.split == "direction", "top1"].to_numpy()
                run["retrieval"] = (top == np.arange(116)).astype(float)
                runs.append(run)
            for test in TESTS:
                values[encoder, negative, test] = np.stack([run[test] for run in runs])
    return cases, values


def score_gap(z, negative):
    """PubMedBERT's score for the true conclusion minus the reversed one, averaged over seeds."""
    runs = [pd.read_csv(z.open(f"pubmed_{negative}_{seed}.csv")) for seed in SEEDS]
    return np.mean([d.margin[d.split == "direction"] for d in runs], axis=0) / .05  # .05 is the temperature


def case_groups(cases, test):
    if test == "retrieval":
        return [np.arange(116)]
    up = cases.loc[cases.split == test.split("_")[0], "label_up"].to_numpy()
    return [np.where(up == label)[0] for label in [0, 1]]


def question_3(zips, out):
    """The main experiment with four encoders, and Qwen on the same test cases."""
    cases, values = load_scores(zips["main"], ["pubmed", "bert"], NEGATIVES)
    more_cases, more = load_scores(zips["encoders"], ["BioLinkBERT", "RoBERTa-base"], ["base", "random", "factual", "bce"])
    if not cases.equals(more_cases):
        raise ValueError("The encoder runs used other test cases")
    values |= more

    scores = pd.DataFrame([dict(encoder=ENCODERS[e], extra_negative=NEGATIVES[n], test=TESTS[k], **summarize(x, case_groups(cases, k)))
                           for (e, n, k), x in values.items()]).rename(columns={"mean": "accuracy"})
    scores.to_csv(out / "q3_scores.csv", index=False, float_format="%.3f")

    rows = []
    for e in ENCODERS:
        for a, b in COMPARISONS:
            rows += [dict(encoder=ENCODERS[e], comparison=f"{NEGATIVES[a]} - {NEGATIVES[b]}", test=TESTS[k],
                          **summarize(values[e, a, k] - values[e, b, k], case_groups(cases, k), True))
                     for k in TESTS if (e, a, k) in values and (e, b, k) in values]
        for a in NEGATIVES:
            rows += [dict(encoder=ENCODERS[e], comparison=f"{NEGATIVES[a]}: correct - wrong passage", test=TESTS[k],
                          **summarize(values[e, a, k] - values[e, a, k + "_shuffled"], case_groups(cases, k), True))
                     for k in ["direction", "transfer"] if (e, a, k) in values]
    pd.DataFrame(rows).rename(columns={"mean": "points"}).to_csv(out / "q3_differences.csv", index=False, float_format="%.3f")

    reversal = cases[cases.split == "direction"]
    pd.DataFrame(dict(id=reversal.id, true_direction=np.where(reversal.label_up == 1, "increase", "decrease"),
                      unrelated_seeds_correct=values["pubmed", "random", "direction"].sum(0),
                      reversed_seeds_correct=values["pubmed", "factual", "direction"].sum(0),
                      unrelated_score_gap=score_gap(zips["main"], "random"), reversed_score_gap=score_gap(zips["main"], "factual"))
                 ).to_csv(out / "q3_cases.csv", index=False, float_format="%.4g")

    rows, differences = [], []
    for model in ["Qwen2.5 1.5B", "Qwen2.5 7B"]:
        for k in ["direction", "transfer"]:
            for passage, name in [("real", "correct"), ("wrong", "wrong"), ("none", "none")]:
                d = pd.read_csv(zips["qwen"].open(f"{model.replace(' ', '_')}_{k}_{passage}.csv"))
                if list(d.id.astype(str)) != list(cases.id[cases.split == k].astype(str)):
                    raise ValueError("Qwen answered other test cases")
                answer = correct((d.true_at_a + d.true_at_b) / 2)[None]  # both answer orders
                rows.append(dict(model=model, test=TESTS[k], passage=name, accuracy=summarize(answer, case_groups(cases, k))["mean"]))
                if passage == "real":
                    for e, n in [("pubmed", "factual"), ("pubmed", "bce"), ("BioLinkBERT", "factual")]:
                        s = summarize(answer - values[e, n, k].mean(0, keepdims=True), case_groups(cases, k), True)
                        differences.append(dict(comparison=f"{model} - {ENCODERS[e]} ({NEGATIVES[n]})", test=TESTS[k], points=s["mean"],
                                                case_low=s["case_low"], case_high=s["case_high"]))
    pd.DataFrame(rows).to_csv(out / "q3_qwen.csv", index=False, float_format="%.3f")
    pd.DataFrame(differences).to_csv(out / "q3_qwen_differences.csv", index=False, float_format="%.3f")
    figure(scores, out)


TRIAL_SIZES = {"none": "None", "1247": "1,247 trial findings", "all": "5,452 trial findings"}
TRIAL_TESTS = {"direction": "Reversal test", "transfer": "Trial test", "direction_retrieval": "Retrieval",
               "transfer_retrieval": "Retrieval among trial passages", "direction_shuffled": "Reversal test, wrong passage",
               "transfer_shuffled": "Trial test, wrong passage"}


def trial_training(zips, out):
    """Training on Evidence Inference trial findings (notebook q3_trial_training), on the main experiment's test cases."""
    z = zips["trial_training"]
    names = {Path(n).name: n for n in z.namelist()}
    main = pd.read_csv(zips["main"].open("pubmed_base_0.csv"))[["id", "label_up", "split"]]
    cases, values = None, {}
    for encoder in ["PubMedBERT", "BioLinkBERT"]:
        for size, negative in [("none", "base"), ("1247", "random"), ("1247", "factual"), ("all", "random"), ("all", "factual")]:
            runs = []
            for seed in [0] if negative == "base" else SEEDS:
                d = pd.read_csv(z.open(names[f"{encoder}_{size}_{negative}_{seed}.csv"]))
                keys = d[["id", "label_up", "split"]].reset_index(drop=True)
                cases = keys if cases is None else cases
                if not cases.equals(keys) or len(d) != 716:
                    raise ValueError("Test cases differ across runs")
                run = {}
                for split, part in d.groupby("split"):
                    run[split] = correct(part.margin)
                    run[split + "_shuffled"] = correct(part.shuffled_margin)
                    run[split + "_retrieval"] = (part.top1.to_numpy() == np.arange(len(part))).astype(float)
                runs.append(run)
            for test in TRIAL_TESTS:
                values[encoder, size, negative, test] = np.stack([run[test] for run in runs])
    for split in ["direction", "transfer"]:
        if list(cases.id[cases.split == split].astype(str)) != list(main.id[main.split == split].astype(str)):
            raise ValueError("Trial training used other test cases than the main experiment")

    def groups(test):
        if test.endswith("retrieval"):
            return [np.arange((cases.split == test.split("_")[0]).sum())]
        up = cases.loc[cases.split == test.split("_")[0], "label_up"].to_numpy()
        return [np.where(up == label)[0] for label in [0, 1]]

    scores = pd.DataFrame([dict(encoder=e, training=TRIAL_SIZES[z_], extra_negative=NEGATIVES[n], test=TRIAL_TESTS[k],
                                **summarize(x, groups(k))) for (e, z_, n, k), x in values.items()]).rename(columns={"mean": "accuracy"})
    scores.to_csv(out / "q3_trial_training_scores.csv", index=False, float_format="%.3f")

    _, medhallu = load_scores(zips["main"], ["pubmed"], ["factual"])
    _, linkbert = load_scores(zips["encoders"], ["BioLinkBERT"], ["factual"])
    medhallu = {"PubMedBERT": medhallu, "BioLinkBERT": linkbert}
    old_name = {"PubMedBERT": "pubmed", "BioLinkBERT": "BioLinkBERT"}
    rows = []
    for e in ["PubMedBERT", "BioLinkBERT"]:
        pairs = [(f"Reversed - Unrelated ({TRIAL_SIZES[z_]})", (e, z_, "factual"), (e, z_, "random")) for z_ in ["1247", "all"]]
        pairs += [("Reversed: 5,452 - 1,247 trial findings", (e, "all", "factual"), (e, "1247", "factual")),
                  ("Reversed (5,452 trial findings) - Before fine-tuning", (e, "all", "factual"), (e, "none", "base"))]
        for name, a, b in pairs:
            rows += [dict(encoder=e, comparison=name, test=TRIAL_TESTS[k], **summarize(values[a + (k,)] - values[b + (k,)], groups(k), True))
                     for k in TRIAL_TESTS]
        for k in ["direction", "transfer"]:
            for z_, n in [("1247", "random"), ("1247", "factual"), ("all", "random"), ("all", "factual")]:
                rows.append(dict(encoder=e, comparison=f"{NEGATIVES[n]} ({TRIAL_SIZES[z_]}): correct - wrong passage", test=TRIAL_TESTS[k],
                                 **summarize(values[e, z_, n, k] - values[e, z_, n, k + "_shuffled"], groups(k), True)))
            rows.append(dict(encoder=e, comparison="Reversed: 5,452 trial findings - 1,247 MedHallu reversals", test=TRIAL_TESTS[k],
                             **summarize(values[e, "all", "factual", k] - medhallu[e][old_name[e], "factual", k], groups(k), True)))
            for model in ["Qwen2.5 1.5B", "Qwen2.5 7B"]:
                d = pd.read_csv(zips["qwen"].open(f"{model.replace(' ', '_')}_{k}_real.csv"))
                if list(d.id.astype(str)) != list(cases.id[cases.split == k].astype(str)):
                    raise ValueError("Qwen answered other test cases")
                answer = correct((d.true_at_a + d.true_at_b) / 2)[None]  # both answer orders
                rows.append(dict(encoder=e, comparison=f"{model} - Reversed (5,452 trial findings)", test=TRIAL_TESTS[k],
                                 **summarize(answer - values[e, "all", "factual", k].mean(0, keepdims=True), groups(k), True)))
    pd.DataFrame(rows).rename(columns={"mean": "points"}).to_csv(out / "q3_trial_training_differences.csv", index=False, float_format="%.3f")


def medcpt(zips, out):
    """MedCPT's search encoders as released, and its re-ranker trained like the main experiment (notebook q3_medcpt)."""
    z = zips["medcpt"]
    main = pd.read_csv(zips["main"].open("pubmed_base_0.csv"))[["id", "label_up", "split"]]
    runs = {("MedCPT search encoders", "base"): ["medcpt_search_base_0.csv"], ("MedCPT re-ranker", "base"): ["medcpt_reranker_base_0.csv"]}
    runs |= {("MedCPT re-ranker", n): [f"medcpt_reranker_{n}_{seed}.csv" for seed in SEEDS] for n in ["random", "factual"]}
    values = {}
    for (model, negative), files in runs.items():
        loaded = []
        for name in files:
            d = pd.read_csv(z.open(name))
            if not d[["id", "label_up", "split"]].astype(str).equals(main.astype(str)):
                raise ValueError("MedCPT used other test cases than the main experiment")
            run = {}
            for split, part in d.groupby("split"):
                run[split] = correct(part.margin)
                run[split + "_shuffled"] = correct(part.shuffled_margin)
            run["retrieval"] = (d.loc[d.split == "direction", "top1"].to_numpy() == np.arange(116)).astype(float)
            loaded.append(run)
        for test in TESTS:
            values[model, negative, test] = np.stack([run[test] for run in loaded])
    released = {"base": "As released"}
    scores = pd.DataFrame([dict(model=m, training=released.get(n, NEGATIVES[n]), test=TESTS[k], **summarize(x, case_groups(main, k)))
                           for (m, n, k), x in values.items()]).rename(columns={"mean": "accuracy"})
    scores.to_csv(out / "q3_medcpt.csv", index=False, float_format="%.3f")
    rows = []
    m = "MedCPT re-ranker"
    for a, b in [("factual", "random"), ("factual", "base"), ("random", "base")]:
        rows += [dict(model=m, comparison=f"{NEGATIVES[a]} - {released.get(b, NEGATIVES[b])}", test=TESTS[k],
                      **summarize(values[m, a, k] - values[m, b, k], case_groups(main, k), True)) for k in TESTS]
    for (model, negative) in runs:
        for k in ["direction", "transfer"]:
            gap = values[model, negative, k] - values[model, negative, k + "_shuffled"]
            rows.append(dict(model=model, comparison=f"{released.get(negative, NEGATIVES[negative])}: correct - wrong passage", test=TESTS[k],
                             **summarize(gap, case_groups(main, k), True)))
    for k in ["direction", "transfer"]:
        change = (values[m, "factual", k] - values[m, "factual", k + "_shuffled"]) - (values[m, "random", k] - values[m, "random", k + "_shuffled"])
        rows.append(dict(model=m, comparison="Reversed - Unrelated: change in correct - wrong passage", test=TESTS[k],
                         **summarize(change, case_groups(main, k), True)))
    pd.DataFrame(rows).rename(columns={"mean": "points"}).to_csv(out / "q3_medcpt_differences.csv", index=False, float_format="%.3f")


def figure(scores, out):
    """Figure 1 of the report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = scores.set_index(["encoder", "extra_negative", "test"])
    mixes = ["Unrelated", "25% reversed", "50% reversed", "75% reversed", "Reversed"]
    series = [("Retrieval", "#624bb0", "^", "Retrieval test"), ("Reversal test", "#006d80", "o", "Reversal test"),
              ("Trial test", "#d06519", "s", "Trial test")]
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.7), sharey=True)
    for ax, encoder in zip(axes, ["PubMedBERT", "BERT-base"]):
        for j, (test, color, marker, name) in enumerate(series):
            x = [i + 1 + (j - 1) * .07 for i in range(5)]
            rows = s.loc[[(encoder, m, test) for m in mixes]]
            ax.errorbar(x, rows.accuracy, yerr=rows.seed_high - rows.accuracy, color=color, marker=marker, ms=4, lw=1.5, elinewidth=.8, capsize=2, label=name)
            ax.plot(-.25 + (j - 1) * .07, s.loc[(encoder, "Before fine-tuning", test), "accuracy"], marker=marker, ms=5, mfc="white", mec=color, mew=1.3, ls="none")
        ax.axhline(50, color="#8a94a0", lw=.8, ls=(0, (3, 3)), zorder=0)
        ax.axvline(.4, color="#d5dbe1", lw=.8)
        ax.set_title(encoder, fontsize=9.5, loc="left", fontweight="bold")
        ax.set_xticks([-.25, 1, 2, 3, 4, 5], ["Before", "0%", "25%", "50%", "75%", "100%"])
        ax.set_xlim(-.85, 5.35); ax.set_ylim(34, 102); ax.set_yticks([40, 60, 80, 100])
        ax.grid(axis="y", color="#e8ecf0", lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Accuracy (%)")
    fig.text(.56, .015, "Share of extra negatives that are reversed findings", ha="center", fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.55, 1.02), handlelength=1.6, columnspacing=1.6)
    fig.subplots_adjust(left=.085, right=.995, top=.76, bottom=.225, wspace=.06)
    fig.savefig(out / "q3_figure.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "q3_figure.png", dpi=220)
    plt.close(fig)


def longer_passages(z, out):
    runs = pd.read_csv(z.open("runs.csv"))
    if len(runs) != 30 or runs.duplicated(["train_length", "arm", "seed"]).any():
        raise ValueError("Expected 30 finished runs")
    rows = []
    for (length, arm), part in runs.groupby(["train_length", "arm"]):
        rows += [dict(trained_at=length, tested_at=tested, extra_negative=NEGATIVES[arm], test=TESTS[k], accuracy=part[f"{k}_{tested}"].mean() * 100)
                 for tested in [288, 512] for k in TESTS]
    pd.DataFrame(rows).to_csv(out / "q3_longer_passages.csv", index=False, float_format="%.3f")
    tokens = pd.read_csv(z.open("coverage.csv")).groupby("split").tokens
    counts = tokens.agg(cases="size", longest="max", cut_at_288=lambda x: (x > 288).sum(), cut_at_512=lambda x: (x > 512).sum())
    counts.rename(index={"direction": "Reversal test", "transfer": "Trial test", "train": "Training"}).to_csv(out / "q3_passage_lengths.csv")


def label_check(z, out):
    """Claude judged each reversal pair twice, once in each order."""
    answers = pd.read_csv(z.open("calls.csv")).pivot(index="id", columns="order", values="normalized")
    if answers.shape != (116, 2) or answers.isna().any().any():
        raise ValueError("Expected two answers per case")
    counts = answers[0].where(answers[0] == answers[1], "Order disagreement").value_counts()
    protocol = json.loads(z.read("protocol.json"))
    if counts.to_dict() != protocol["counts"]:
        raise ValueError("Counts differ from the saved protocol")
    names = {"Original": "Original conclusion both times", "Neither": "Neither conclusion both times", "Order disagreement": "Different answers"}
    counts.rename(index=names).rename_axis(f"answer ({protocol['model']})").to_csv(out / "q3_label_check.csv")
    d = pd.read_csv(z.open("sensitivity.csv"))
    d[["encoder", "extra_negative"]] = d.arm.str.split("_", expand=True)
    d = d.replace({"encoder": ENCODERS, "extra_negative": NEGATIVES,
                   "subset": {"original_full_test": "all 116 cases", "judge_agrees_both_orders": "96 agreed cases"}})
    d = d.rename(columns={"subset": "cases", "balanced_accuracy": "reversal_accuracy"})
    d[["cases", "encoder", "extra_negative", "reversal_accuracy"]].to_csv(out / "q3_label_check_scores.csv", index=False, float_format="%.3f")


def reports(zips, out):
    """Questions 1 and 2: the summaries that their own code wrote."""
    files = {
        "q1_medhallu.md": [("medhallu", "summary.md")],
        "q1_vitaminc.md": [("vitaminc", "results.md")],
        "q1_shortcut_checks.md": [("vitaminc", "shortcuts.md")],
        "q1_vitaminc_longer_training.md": [("longer_training", f"results_{k}/results.md") for k in ["8000steps", "roberta", "pubmedbert"]],
        "q2_image_captions.md": [("image_captions", "results.md")],
        "q2_radiology.md": [("radiology", "results.md")],
    }
    titles = {"results_8000steps/results.md": "BERT-base", "results_roberta/results.md": "RoBERTa", "results_pubmedbert/results.md": "PubMedBERT"}
    for name, parts in files.items():
        texts = []
        for study, member in parts:
            lines = [line.rstrip() for line in zips[study].read(member).decode().strip().splitlines()]
            if member in titles:
                lines[0] = f"# VitaminC, 32,000 pairs, twice the training: {titles[member]}"
            texts.append("\n".join(lines))
        (out / name).write_text("\n\n".join(texts) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=ROOT / "results/exports")
    parser.add_argument("--target", type=Path, default=ROOT / "saved_results")
    args = parser.parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
    zips = {study: ZipFile(args.source / name) for study, name in EXPORTS.items()}
    reports(zips, args.target)
    question_3(zips, args.target)
    longer_passages(zips["longer_passages"], args.target)
    label_check(zips["label_check"], args.target)
    trial_training(zips, args.target)
    medcpt(zips, args.target)
    hashes = [f"{hashlib.sha256((args.source / name).read_bytes()).hexdigest()}  {name}" for name in EXPORTS.values()]
    (args.target / "raw_files.sha256").write_text("\n".join(hashes) + "\n")
    print("Saved to", args.target)


if __name__ == "__main__":
    main()
