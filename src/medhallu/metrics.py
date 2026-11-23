"""Evaluation with "hallucinated" as the positive class.

Every model writes a predictions table with one row per answer:
record_id, answer_type (correct|hallucinated), label_hallucinated, score
(support logit), p_hallucinated, difficulty, category, answer_words.
The decision threshold on p_hallucinated is always chosen on dev.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score

LENGTH_MATCH_WORDS = 5


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def select_threshold(y_hall: np.ndarray, p_hall: np.ndarray, max_candidates: int = 2000) -> float:
    """Threshold on p_hallucinated that maximizes macro-F1 (ties: closest to 0.5)."""
    candidates = np.unique(p_hall)
    if len(candidates) > max_candidates:
        candidates = np.unique(np.quantile(p_hall, np.linspace(0, 1, max_candidates + 1)))
    best_score, best_t = -1.0, 0.5
    for t in candidates:
        score = f1_score(y_hall, p_hall >= t, average="macro", zero_division=0)
        if score > best_score + 1e-12 or (abs(score - best_score) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_score, best_t = score, float(t)
    return best_t


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Binary ECE: bin p_hallucinated into equal-width bins, compare to label rate."""
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (p >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, labels=[1, 0], zero_division=0)
    both_classes = len(np.unique(y)) == 2
    return {
        "hallucination_precision": float(prec[0]),
        "hallucination_recall": float(rec[0]),
        "hallucination_f1": float(f1[0]),
        "supported_f1": float(f1[1]),
        "macro_f1": float((f1[0] + f1[1]) / 2),
        "accuracy": float((pred == y).mean()),
        "auroc": float(roc_auc_score(y, p)) if both_classes else float("nan"),
        "ece": expected_calibration_error(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "n_answers": int(len(y)),
    }


def pairwise_accuracy(df: pd.DataFrame) -> float:
    """Fraction of questions whose correct answer outscores the hallucinated one."""
    wide = df.pivot_table(index="record_id", columns="answer_type", values="score", aggfunc="first").dropna()
    if wide.empty:
        return float("nan")
    diff = wide["correct"] - wide["hallucinated"]
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def length_matched_ids(df: pd.DataFrame, max_gap: int = LENGTH_MATCH_WORDS) -> set[str]:
    """Questions whose two answers differ by at most ``max_gap`` words."""
    wide = df.pivot_table(index="record_id", columns="answer_type", values="answer_words", aggfunc="first").dropna()
    return set(wide.index[(wide["correct"] - wide["hallucinated"]).abs() <= max_gap])


def block(df: pd.DataFrame, threshold: float) -> dict[str, float]:
    y = df["label_hallucinated"].to_numpy()
    p = df["p_hallucinated"].to_numpy()
    out = classification_metrics(y, p, threshold)
    out["pairwise_accuracy"] = pairwise_accuracy(df)
    out["n_records"] = int(df["record_id"].nunique())
    return out


def evaluate_predictions(df: pd.DataFrame, threshold: float) -> dict:
    """Overall, per-difficulty, per-category, and length-matched metrics."""
    report = {
        "threshold": float(threshold),
        "overall": block(df, threshold),
        "by_difficulty": {d: block(g, threshold) for d, g in df.groupby("difficulty")},
        "by_category": {c: block(g, threshold) for c, g in df.groupby("category")},
    }
    matched = df[df["record_id"].isin(length_matched_ids(df))]
    report["length_matched"] = block(matched, threshold) if matched["record_id"].nunique() > 1 else None
    hard = report["by_difficulty"].get("hard", {})
    matched_block = report["length_matched"] or {}
    report["headline"] = {
        "macro_f1": report["overall"]["macro_f1"],
        "hallucination_f1": report["overall"]["hallucination_f1"],
        "auroc": report["overall"]["auroc"],
        "pairwise_accuracy": report["overall"]["pairwise_accuracy"],
        "ece": report["overall"]["ece"],
        "hard_hallucination_f1": hard.get("hallucination_f1", float("nan")),
        "hard_macro_f1": hard.get("macro_f1", float("nan")),
        "hard_auroc": hard.get("auroc", float("nan")),
        "hard_pairwise_accuracy": hard.get("pairwise_accuracy", float("nan")),
        "length_matched_macro_f1": matched_block.get("macro_f1", float("nan")),
        "length_matched_auroc": matched_block.get("auroc", float("nan")),
        "length_matched_pairwise_accuracy": matched_block.get("pairwise_accuracy", float("nan")),
    }
    return report


def predictions_frame(records, scores_correct: np.ndarray, scores_hallucinated: np.ndarray) -> pd.DataFrame:
    """Build the shared predictions table from per-record support scores."""
    rows = []
    for record, s_pos, s_neg in zip(records, scores_correct, scores_hallucinated):
        for answer_type, answer, score in (("correct", record.correct, s_pos), ("hallucinated", record.hallucinated, s_neg)):
            rows.append(
                {
                    "record_id": record.record_id,
                    "answer_type": answer_type,
                    "label_hallucinated": int(answer_type == "hallucinated"),
                    "score": float(score),
                    "p_hallucinated": float(sigmoid(-np.float64(score))),
                    "difficulty": record.difficulty,
                    "category": record.category,
                    "answer_words": len(answer.split()),
                    "question": record.question,
                    "answer": answer,
                }
            )
    return pd.DataFrame(rows)
