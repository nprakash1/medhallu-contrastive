"""Collect every run's metrics.json into tables and compare losses.

- runs.csv:     one row per run
- summary.csv:  mean/std over seeds per (model, input mode, lambda)
- summary.md:   readable tables, dev-selected lambda, paired bootstrap of
                contrastive (best dev lambda > 0) vs standard (lambda = 0)

Example:
    python -m medhallu.aggregate --results-dir results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .metrics import LENGTH_MATCH_WORDS

HEADLINE = ["macro_f1", "hallucination_f1", "auroc", "pairwise_accuracy", "ece", "hard_hallucination_f1", "hard_macro_f1", "hard_pairwise_accuracy"]
BOOTSTRAP_METRICS = [
    "length_matched_macro_f1", "length_matched_auroc", "length_matched_pairwise_accuracy",
    "macro_f1", "hallucination_f1", "auroc", "pairwise_accuracy", "hard_hallucination_f1", "hard_macro_f1",
]
# Evidence reliance: how much worse the model gets when each question gets another question's evidence.
SHUFFLE_METRICS = ["shuffled_evidence_auroc_drop", "shuffled_evidence_pairwise_drop"]


def load_runs(results_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(results_dir.rglob("metrics.json")):
        m = json.loads(path.read_text())
        cfg = m["config"]
        row = {
            "run_dir": str(path.parent),
            "run_name": cfg["run_name"],
            "model": cfg["model_label"],
            "input_mode": cfg["input_mode"],
            "lambda_rank": cfg["lambda_rank"],
            "seed": cfg["seed"],
            "dev_select": m["best"]["value"],
            "threshold": m["test"]["threshold"],
        }
        row.update({f"test_{k}": m["test"]["headline"][k] for k in HEADLINE})
        lm = m["test"].get("length_matched")
        for k in ("macro_f1", "auroc", "pairwise_accuracy"):
            row[f"test_length_matched_{k}"] = lm[k] if lm else np.nan
        for mode, report in m.get("test_evidence_ablations", {}).items():
            row[f"test_{mode}_macro_f1"] = report["headline"]["macro_f1"]
            row[f"test_{mode}_auroc"] = report["headline"]["auroc"]
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "input_mode", "lambda_rank"]
    metric_cols = [c for c in runs.columns if c.startswith("test_") or c == "dev_select"]
    grouped = runs.fillna({"lambda_rank": -1}).groupby(keys)
    summary = grouped[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary["n_seeds"] = grouped.size()
    summary = summary.reset_index()
    summary["lambda_rank"] = summary["lambda_rank"].replace(-1, np.nan)
    return summary


def _arrays_from_csv(path: Path, threshold: float) -> dict:
    df = pd.read_csv(path)
    wide = df.pivot_table(
        index="record_id", columns="answer_type", values=["score", "p_hallucinated", "answer_words"], aggfunc="first"
    ).sort_index()
    difficulty = df.drop_duplicates("record_id").set_index("record_id")["difficulty"]
    words_gap = (wide[("answer_words", "correct")] - wide[("answer_words", "hallucinated")]).abs()
    return {
        "ids": wide.index.to_numpy(),
        "s_pos": wide[("score", "correct")].to_numpy(),
        "s_neg": wide[("score", "hallucinated")].to_numpy(),
        "p_pos": wide[("p_hallucinated", "correct")].to_numpy(),
        "p_neg": wide[("p_hallucinated", "hallucinated")].to_numpy(),
        "hard": (difficulty.loc[wide.index] == "hard").to_numpy(),
        "lm": (words_gap <= LENGTH_MATCH_WORDS).to_numpy(),
        "t": threshold,
    }


def _run_arrays(run_dir: str, threshold: float) -> dict:
    arrays = _arrays_from_csv(Path(run_dir) / "predictions_test.csv", threshold)
    shuffled = Path(run_dir) / "predictions_test_shuffled_evidence.csv"
    if shuffled.exists():
        arrays["shuffled"] = _arrays_from_csv(shuffled, threshold)
    return arrays


def _auroc(a: dict, idx: np.ndarray) -> float:
    if len(idx) == 0:
        return float("nan")
    y = np.r_[np.zeros(len(idx)), np.ones(len(idx))]
    return float(roc_auc_score(y, np.r_[a["p_pos"][idx], a["p_neg"][idx]]))


def _pairwise(a: dict, idx: np.ndarray) -> float:
    if len(idx) == 0:
        return float("nan")
    diff = a["s_pos"][idx] - a["s_neg"][idx]
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def _metrics_on(a: dict, idx: np.ndarray) -> dict[str, float]:
    def f1s(sel):
        tp = (a["p_neg"][sel] >= a["t"]).sum()
        fp = (a["p_pos"][sel] >= a["t"]).sum()
        n = len(sel)
        fn, tn = n - tp, n - fp
        hall = 2 * tp / max(2 * tp + fp + fn, 1)
        sup = 2 * tn / max(2 * tn + fn + fp, 1)
        return hall, (hall + sup) / 2

    hall_f1, macro = f1s(idx)
    hard_idx = idx[a["hard"][idx]]
    hard_hall, hard_macro = f1s(hard_idx) if len(hard_idx) else (np.nan, np.nan)
    lm_idx = idx[a["lm"][idx]]
    out = {
        "length_matched_macro_f1": f1s(lm_idx)[1] if len(lm_idx) else np.nan,
        "length_matched_auroc": _auroc(a, lm_idx),
        "length_matched_pairwise_accuracy": _pairwise(a, lm_idx),
        "macro_f1": macro,
        "hallucination_f1": hall_f1,
        "auroc": _auroc(a, idx),
        "pairwise_accuracy": _pairwise(a, idx),
        "hard_hallucination_f1": hard_hall,
        "hard_macro_f1": hard_macro,
    }
    if "shuffled" in a:
        out["shuffled_evidence_auroc_drop"] = out["auroc"] - _auroc(a["shuffled"], idx)
        out["shuffled_evidence_pairwise_drop"] = out["pairwise_accuracy"] - _pairwise(a["shuffled"], idx)
    return out


def paired_bootstrap(runs_a: list[dict], runs_b: list[dict], n_boot: int = 1000, seed: int = 0) -> dict:
    """Seed-averaged metric difference (a - b), resampling questions with replacement."""
    ids = runs_a[0]["ids"]
    for r in runs_a + runs_b:
        if not np.array_equal(r["ids"], ids):
            raise ValueError("Runs were evaluated on different test records.")
    for r in runs_a + runs_b:
        if "shuffled" in r and not np.array_equal(r["shuffled"]["ids"], ids):
            raise ValueError("Shuffled-evidence predictions cover different test records.")
    metrics = BOOTSTRAP_METRICS + (SHUFFLE_METRICS if all("shuffled" in r for r in runs_a + runs_b) else [])
    rng = np.random.default_rng(seed)
    full = np.arange(len(ids))

    def mean_metrics(runs, idx):
        per = [_metrics_on(r, idx) for r in runs]
        return {k: float(np.mean([p[k] for p in per])) for k in metrics}

    point_a, point_b = mean_metrics(runs_a, full), mean_metrics(runs_b, full)
    diffs = {k: [] for k in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, len(ids), len(ids))
        ma, mb = mean_metrics(runs_a, idx), mean_metrics(runs_b, idx)
        for k in metrics:
            diffs[k].append(ma[k] - mb[k])
    out = {}
    for k in metrics:
        d = np.array(diffs[k])
        out[k] = {
            "a": point_a[k],
            "b": point_b[k],
            "diff": point_a[k] - point_b[k],
            "ci_low": float(np.nanpercentile(d, 2.5)),
            "ci_high": float(np.nanpercentile(d, 97.5)),
            "p_two_sided": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))),
        }
    return out


def compare_losses(runs: pd.DataFrame, summary: pd.DataFrame, n_boot: int) -> list[dict]:
    comparisons = []
    neural = summary[summary["lambda_rank"].notna()]
    for (model, mode), group in neural.groupby(["model", "input_mode"]):
        contrastive = group[group["lambda_rank"] > 0]
        if contrastive.empty or not (group["lambda_rank"] == 0).any():
            continue
        best_lambda = float(contrastive.sort_values("dev_select_mean", ascending=False).iloc[0]["lambda_rank"])
        sel = (runs["model"] == model) & (runs["input_mode"] == mode)
        a_runs = runs[sel & (runs["lambda_rank"] == best_lambda)].set_index("seed")
        b_runs = runs[sel & (runs["lambda_rank"] == 0)].set_index("seed")
        seeds = sorted(set(a_runs.index) & set(b_runs.index))
        if not seeds:
            continue
        load = lambda frame: [_run_arrays(frame.loc[s, "run_dir"], frame.loc[s, "threshold"]) for s in seeds]
        comparisons.append(
            {
                "model": model,
                "input_mode": mode,
                "dev_selected_lambda": best_lambda,
                "seeds": seeds,
                "bootstrap": paired_bootstrap(load(a_runs), load(b_runs), n_boot=n_boot),
            }
        )
    return comparisons


def _fmt(mean, std) -> str:
    if pd.isna(mean):
        return "–"
    return f"{mean:.3f}" if pd.isna(std) else f"{mean:.3f} ± {std:.3f}"


def write_markdown(summary: pd.DataFrame, comparisons: list[dict], path: Path) -> None:
    cols = ["test_length_matched_macro_f1", "test_length_matched_auroc", "test_macro_f1", "test_hallucination_f1", "test_auroc",
            "test_pairwise_accuracy", "test_hard_hallucination_f1", "test_ece"]
    lines = ["# Results (pqa_labeled test set; thresholds chosen on dev)", ""]
    header = ["model", "input", "λ", "seeds", "dev sel."] + [c.replace("test_", "") for c in cols]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for _, r in summary.sort_values(["model", "input_mode", "lambda_rank"]).iterrows():
        lam = "–" if pd.isna(r["lambda_rank"]) else f"{r['lambda_rank']:g}"
        cells = [r["model"], r["input_mode"], lam, str(int(r["n_seeds"])), _fmt(r["dev_select_mean"], r["dev_select_std"])]
        cells += [_fmt(r.get(f"{c}_mean"), r.get(f"{c}_std")) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")

    abl_cols = [c[:-5] for c in summary.columns if c.endswith("_evidence_macro_f1_mean") or c.endswith("_evidence_auroc_mean")]
    if abl_cols:
        lines += ["", "## Test-time evidence ablations (models trained with full evidence)", ""]
        header = ["model", "λ"] + [c.replace("test_", "") for c in abl_cols]
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for _, r in summary[summary["input_mode"] == "full"].dropna(subset=["lambda_rank"]).iterrows():
            lines.append("| " + " | ".join([r["model"], f"{r['lambda_rank']:g}"] + [_fmt(r[f"{c}_mean"], r[f"{c}_std"]) for c in abl_cols]) + " |")

    if comparisons:
        lines += ["", "## Contrastive (dev-selected λ) minus standard (λ = 0), paired bootstrap over test questions", ""]
        lines += ["| model | input | λ | seeds | metric | contrastive | standard | diff | 95% CI | p |", "|---|---|---|---|---|---|---|---|---|---|"]
        for c in comparisons:
            for metric, b in c["bootstrap"].items():
                lines.append(
                    f"| {c['model']} | {c['input_mode']} | {c['dev_selected_lambda']:g} | {len(c['seeds'])} | {metric} | "
                    f"{b['a']:.3f} | {b['b']:.3f} | {b['diff']:+.3f} | [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}] | {b['p_two_sided']:.3f} |"
                )
    path.write_text("\n".join(lines) + "\n")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args(argv)
    results_dir = Path(args.results_dir)
    runs = load_runs(results_dir)
    if runs.empty:
        raise SystemExit(f"No metrics.json files under {results_dir}")
    summary = summarize(runs)
    comparisons = compare_losses(runs, summary, args.n_boot)
    runs.to_csv(results_dir / "runs.csv", index=False)
    summary.to_csv(results_dir / "summary.csv", index=False)
    (results_dir / "comparisons.json").write_text(json.dumps(comparisons, indent=2))
    write_markdown(summary, comparisons, results_dir / "summary.md")
    print((results_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
