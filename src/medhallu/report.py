"""Tables and the learning-curve figure for the VitaminC experiment.

Runs with the same seed share their training subset and batches, so losses are
compared seed by seed. Intervals are 95% t-intervals over those paired
differences: they reflect the variation from drawing new training data and
re-training, which is what decides whether a loss is reliably better.

Example:
    python -m medhallu.report --output-dir results/vitaminc
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METRICS = {"auroc": "AUROC", "macro_f1": "macro-F1", "pairwise_accuracy": "pairwise acc.", "ece": "ECE"}
PRIMARY = ("auroc", "macro_f1")
LOSS_NAMES = {"bce": "BCE", "matched": "BCE + matched ranking", "mismatched": "BCE + mismatched ranking"}
COMPARISONS = [("matched", "bce"), ("mismatched", "bce"), ("matched", "mismatched")]
COLORS = {"bce": "#257de0", "matched": "#f47230", "mismatched": "#00b894"}
MARKERS = {"bce": "o", "matched": "s", "mismatched": "^"}


def loss_of(config: dict) -> str:
    return "bce" if config["lambda_rank"] == 0 else config["rank_pairing"]


def load_runs(main_dir: Path) -> pd.DataFrame:
    """One row per run and test slice."""
    rows = []
    for path in sorted(main_dir.glob("*/metrics.json")):
        m = json.loads(path.read_text())
        slices = {"all": m["test"]["overall"]}
        slices.update({f"edit size: {k}": v for k, v in m["test"]["by_difficulty"].items()})
        slices.update({k: v for k, v in m["test"]["by_category"].items()})
        slices.update({f"{k} edits (not trained on)": v["overall"] for k, v in m.get("extra_tests", {}).items()})
        for name, block in slices.items():
            rows.append(
                {
                    "run": m["config"]["run_name"], "loss": loss_of(m["config"]), "seed": m["config"]["seed"],
                    "size": m["n"]["train"], "slice": name, "n_pairs": block["n_records"], "minutes": m["train_seconds"] / 60,
                    **{k: block[k] for k in METRICS},
                }
            )
    return pd.DataFrame(rows)


def t_interval(x: np.ndarray) -> tuple[float, float, float]:
    """Mean and 95% CI; the CI is undefined with fewer than two seeds."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()), float("nan"), float("nan")
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - half), float(x.mean() + half)


def paired_differences(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (size, name), g in runs.groupby(["size", "slice"]):
        for a, b in COMPARISONS:
            for metric in METRICS:
                wide = g.pivot(index="seed", columns="loss", values=metric)
                if not {a, b} <= set(wide):
                    continue
                d = (wide[a] - wide[b]).dropna()
                if d.empty:
                    continue
                mean, lo, hi = t_interval(d.to_numpy())
                rows.append({"size": size, "slice": name, "a": a, "b": b, "metric": metric, "n_seeds": len(d), "diff": mean, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def verdict(lo: float, hi: float) -> str:
    if np.isnan(lo):
        return "needs more seeds"
    return "higher" if lo > 0 else "lower" if hi < 0 else "no clear difference"


def write_markdown(runs: pd.DataFrame, diffs: pd.DataFrame, path: Path) -> None:
    overall = runs[runs["slice"] == "all"]
    lines = ["# VitaminC results", "", f"Main test set: {overall['n_pairs'].iloc[0]} held-out pairs. Mean ± SD over seeds. Primary metrics: AUROC and macro-F1.", ""]
    lines += ["| training pairs | loss | seeds | " + " | ".join(METRICS.values()) + " |", "|---" * (3 + len(METRICS)) + "|"]
    for size, g in overall.groupby("size"):
        for loss in LOSS_NAMES:
            r = g[g["loss"] == loss]
            if r.empty:
                continue
            cells = " | ".join(f"{r[k].mean():.3f} ± {r[k].std(ddof=1):.3f}" if len(r) > 1 else f"{r[k].mean():.3f}" for k in METRICS)
            lines.append(f"| {size} | {LOSS_NAMES[loss]} | {len(r)} | {cells} |")
    lines += ["", "## Paired comparisons", "", "Difference with 95% CI across seeds. Intervals are not adjusted for the number of comparisons, so read the pattern across sizes, not one row.", ""]
    lines += ["| training pairs | comparison | metric | seeds | difference | 95% CI | reading |", "|---|---|---|---|---|---|---|"]
    for _, r in diffs[(diffs["slice"] == "all") & diffs["metric"].isin([*PRIMARY, "pairwise_accuracy"])].iterrows():
        ci = "n/a" if np.isnan(r["lo"]) else f"[{r['lo']:+.3f}, {r['hi']:+.3f}]"
        lines.append(f"| {r['size']} | {r['a']} − {r['b']} | {METRICS[r['metric']]} | {r['n_seeds']} | {r['diff']:+.3f} | {ci} | {verdict(r['lo'], r['hi'])} |")
    lines += ["", "## Matched − BCE by test slice (AUROC)", "", "| slice | pairs | training pairs | difference | 95% CI |", "|---|---|---|---|---|"]
    counts = runs.groupby("slice")["n_pairs"].first()
    for _, r in diffs[(diffs["slice"] != "all") & (diffs["metric"] == "auroc") & (diffs["a"] == "matched") & (diffs["b"] == "bce")].sort_values(["slice", "size"]).iterrows():
        ci = "n/a" if np.isnan(r["lo"]) else f"[{r['lo']:+.3f}, {r['hi']:+.3f}]"
        lines.append(f"| {r['slice']} | {counts[r['slice']]} | {r['size']} | {r['diff']:+.3f} | {ci} |")
    path.write_text("\n".join(lines) + "\n")


def plot(runs: pd.DataFrame, diffs: pd.DataFrame, path: Path) -> None:
    """Left: learning curves. Right: each ranking loss minus BCE, with 95% CIs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "text.color": ink, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted, "pdf.fonttype": 42})
    overall = runs[runs["slice"] == "all"]
    sizes = sorted(overall["size"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    offsets = {"bce": 0.95, "matched": 1.0, "mismatched": 1.05}  # keep overlapping markers readable
    for loss, name in LOSS_NAMES.items():
        g = overall[overall["loss"] == loss].groupby("size")["auroc"].agg(["mean", "std"])
        if g.empty:
            continue
        axes[0].errorbar(g.index * offsets[loss], g["mean"], yerr=g["std"].fillna(0), color=COLORS[loss], marker=MARKERS[loss], ms=5.5, lw=1.6, elinewidth=1, mec="white", mew=0.8, label=name)
        d = diffs[(diffs["slice"] == "all") & (diffs["metric"] == "auroc") & (diffs["a"] == loss) & (diffs["b"] == "bce")]
        if len(d):
            err = np.nan_to_num(np.array([d["diff"] - d["lo"], d["hi"] - d["diff"]]))
            axes[1].errorbar(d["size"] * offsets[loss], d["diff"], yerr=err, color=COLORS[loss], marker=MARKERS[loss], ms=5.5, lw=1.6, elinewidth=1, mec="white", mew=0.8, label=name)
    axes[1].axhline(0, color=COLORS["bce"], lw=1.2)
    axes[0].set_title("Test AUROC (mean ± SD)", loc="left", fontsize=9.5)
    axes[1].set_title("AUROC gain over BCE (95% CI)", loc="left", fontsize=9.5)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(sizes, [f"{round(s / 1000)}k" if s >= 1000 else str(s) for s in sizes])
        ax.minorticks_off()
        ax.set_xlabel("Training pairs")
        ax.grid(axis="y", color=grid, lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", default="results/vitaminc")
    args = p.parse_args(argv)
    out = Path(args.output_dir)
    runs = load_runs(out / "main")
    if runs.empty:
        raise SystemExit(f"No finished runs in {out / 'main'}")
    diffs = paired_differences(runs)
    runs.to_csv(out / "runs.csv", index=False)
    diffs.to_csv(out / "comparisons.csv", index=False)
    write_markdown(runs, diffs, out / "results.md")
    plot(runs, diffs, out / "learning_curve")
    print((out / "results.md").read_text())


if __name__ == "__main__":
    main()
