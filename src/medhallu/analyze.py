"""Error analysis for one run's test predictions.

Tags each answer with simple surface cues (negation, numbers, numbers absent
from the evidence), reports miss/false-alarm rates per cue, checks how much the
scores track answer length, and dumps the most confident errors.

Example:
    python -m medhallu.analyze results/pubmedbert_full_lam0.5_s13
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .data import TEST_CONFIG, load_records

_NEGATION = re.compile(r"\b(not|no|never|neither|nor|without|none|cannot|lack(?:s|ed)?)\b|n't\b", re.I)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def tag_answers(df: pd.DataFrame, evidence_by_id: dict[str, str]) -> pd.DataFrame:
    df = df.copy()
    df["has_negation"] = df["answer"].str.contains(_NEGATION)
    numbers = df["answer"].apply(lambda a: set(_NUMBER.findall(a)))
    df["has_number"] = numbers.apply(bool)
    df["has_unsupported_number"] = [
        bool(nums - set(_NUMBER.findall(evidence_by_id.get(rid, "")))) for nums, rid in zip(numbers, df["record_id"])
    ]
    return df


def cue_error_rates(df: pd.DataFrame, threshold: float) -> dict:
    df = df.assign(pred_hallucinated=df["p_hallucinated"] >= threshold)
    out = {}
    for cue in ("has_negation", "has_number", "has_unsupported_number"):
        out[cue] = {}
        for answer_type, error_name in (("hallucinated", "miss_rate"), ("correct", "false_alarm_rate")):
            sub = df[df["answer_type"] == answer_type]
            wrong = ~sub["pred_hallucinated"] if answer_type == "hallucinated" else sub["pred_hallucinated"]
            for flag in (True, False):
                mask = sub[cue] == flag
                out[cue][f"{answer_type}_{'with' if flag else 'without'}"] = {
                    error_name: float(wrong[mask].mean()) if mask.any() else None,
                    "n": int(mask.sum()),
                }
    return out


def length_analysis(df: pd.DataFrame) -> dict:
    y = df["label_hallucinated"].to_numpy()
    out = {
        "mean_words": df.groupby("answer_type")["answer_words"].mean().to_dict(),
        "length_only_auroc_shorter_is_hallucinated": float(roc_auc_score(y, -df["answer_words"])),
        "spearman_p_hallucinated_vs_words_overall": float(spearmanr(df["p_hallucinated"], df["answer_words"]).statistic),
    }
    for answer_type, sub in df.groupby("answer_type"):
        out[f"spearman_p_hallucinated_vs_words_{answer_type}"] = float(spearmanr(sub["p_hallucinated"], sub["answer_words"]).statistic)
    return out


def analyze(run_dir: Path, top_k: int = 50, predictions: str = "predictions_test.csv") -> dict:
    metrics = json.loads((run_dir / "metrics.json").read_text())
    threshold = metrics["test"]["threshold"]
    df = pd.read_csv(run_dir / predictions)
    evidence = {r.record_id: " ".join(r.knowledge) for r in load_records(TEST_CONFIG)}
    df = tag_answers(df, evidence)
    df["pred_hallucinated"] = df["p_hallucinated"] >= threshold
    df["error"] = np.where(
        df["pred_hallucinated"] == df["label_hallucinated"].astype(bool),
        "",
        np.where(df["label_hallucinated"] == 1, "false_negative", "false_positive"),
    )
    errors = pd.concat(
        [
            df[df["error"] == "false_negative"].nsmallest(top_k, "p_hallucinated"),
            df[df["error"] == "false_positive"].nlargest(top_k, "p_hallucinated"),
        ]
    )
    errors.to_csv(run_dir / "errors_test.csv", index=False)
    result = {
        "threshold": threshold,
        "n_false_negative": int((df["error"] == "false_negative").sum()),
        "n_false_positive": int((df["error"] == "false_positive").sum()),
        "errors_by_difficulty": df[df["error"] != ""].groupby(["difficulty", "error"]).size().unstack(fill_value=0).to_dict(),
        "errors_by_category": df[df["error"] != ""].groupby(["category", "error"]).size().unstack(fill_value=0).to_dict(),
        "cue_error_rates": cue_error_rates(df, threshold),
        "length": length_analysis(df),
    }
    (run_dir / "analysis_test.json").write_text(json.dumps(result, indent=2))
    return result


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--top-k", type=int, default=50)
    args = p.parse_args(argv)
    for run_dir in args.run_dirs:
        print(run_dir, json.dumps(analyze(run_dir, args.top_k), indent=2))


if __name__ == "__main__":
    main()
