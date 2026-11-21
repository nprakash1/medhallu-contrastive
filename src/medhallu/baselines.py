"""Non-neural baselines on the same splits and evaluation code.

- tfidf_lr_full:        TF-IDF of the answer + answer/evidence grounding features
- tfidf_lr_answer_only: TF-IDF of the answer alone (style check)
- length_only:          answer word count alone (length-shortcut check)

Example:
    python -m medhallu.baselines --output-dir results
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .data import Record, Splits, load_splits
from .encoding import content_words
from .metrics import evaluate_predictions, predictions_frame, select_threshold

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
BASELINES = ("tfidf_lr_full", "tfidf_lr_answer_only", "length_only")


def _answers(records: list[Record]) -> tuple[list[str], list[Record]]:
    """Flatten to [all correct answers..., all hallucinated answers...]."""
    return [r.correct for r in records] + [r.hallucinated for r in records], records + records


def _labels(records: list[Record]) -> np.ndarray:
    return np.r_[np.zeros(len(records)), np.ones(len(records))].astype(int)


def grounding_features(answer: str, record: Record) -> list[float]:
    evidence = " ".join(record.knowledge)
    a_words, e_words, q_words = content_words(answer), content_words(evidence), content_words(record.question)
    a_nums = set(_NUMBER.findall(answer))
    return [
        len(a_words & e_words) / max(len(a_words), 1),
        len(a_words & q_words) / max(len(a_words), 1),
        len(a_nums - set(_NUMBER.findall(evidence))) / max(len(a_nums), 1) if a_nums else 0.0,
        float(len(a_nums) > 0),
        np.log1p(len(answer.split())),
    ]


class Featurizer:
    def __init__(self, kind: str):
        self.kind = kind
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
        self.scaler = StandardScaler()

    def _dense(self, answers, owners):
        if self.kind == "length_only":
            return np.array([[np.log1p(len(a.split()))] for a in answers])
        return np.array([grounding_features(a, r) for a, r in zip(answers, owners)])

    def fit_transform(self, records):
        answers, owners = _answers(records)
        dense = self.scaler.fit_transform(self._dense(answers, owners))
        if self.kind == "length_only":
            return dense
        text = self.tfidf.fit_transform(answers)
        return sp.hstack([text, sp.csr_matrix(dense)]).tocsr() if self.kind == "tfidf_lr_full" else text

    def transform(self, records):
        answers, owners = _answers(records)
        dense = self.scaler.transform(self._dense(answers, owners))
        if self.kind == "length_only":
            return dense
        text = self.tfidf.transform(answers)
        return sp.hstack([text, sp.csr_matrix(dense)]).tocsr() if self.kind == "tfidf_lr_full" else text


def run_baseline(kind: str, splits: Splits, output_dir: str, c_grid=(0.1, 0.3, 1.0, 3.0, 10.0)) -> dict:
    feats = Featurizer(kind)
    x_train, y_train = feats.fit_transform(splits.train), _labels(splits.train)
    x_dev, y_dev = feats.transform(splits.dev), _labels(splits.dev)
    x_test = feats.transform(splits.test)

    best_c, best_auc, best_model = None, -1.0, None
    for c in c_grid:
        model = LogisticRegression(C=c, max_iter=2000).fit(x_train, y_train)
        auc = roc_auc_score(y_dev, model.decision_function(x_dev))
        if auc > best_auc:
            best_c, best_auc, best_model = c, auc, model

    def frame(x, records):
        # LR predicts hallucination; the shared table stores a support logit.
        support = -best_model.decision_function(x)
        n = len(records)
        return predictions_frame(records, support[:n], support[n:])

    dev_df, test_df = frame(x_dev, splits.dev), frame(x_test, splits.test)
    threshold = select_threshold(dev_df["label_hallucinated"].to_numpy(), dev_df["p_hallucinated"].to_numpy())
    out_dir = Path(output_dir) / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_df.to_csv(out_dir / "predictions_dev.csv", index=False)
    test_df.to_csv(out_dir / "predictions_test.csv", index=False)
    metrics = {
        "config": {"model_label": kind, "input_mode": kind.replace("tfidf_lr_", ""), "lambda_rank": None, "seed": 0, "run_name": kind, "C": best_c},
        "best": {"select_metric": "auroc", "value": best_auc},
        "n": {"train": len(splits.train), "dev": len(splits.dev), "test": len(splits.test)},
        "dev": evaluate_predictions(dev_df, threshold),
        "test": evaluate_predictions(test_df, threshold),
        "test_evidence_ablations": {},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    h = metrics["test"]["headline"]
    print(f"[test] {kind} C={best_c} macro_f1={h['macro_f1']:.4f} auroc={h['auroc']:.4f} hard_halluc_f1={h['hard_hallucination_f1']:.4f}")
    return metrics


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", default="results")
    p.add_argument("--baselines", nargs="*", default=list(BASELINES), choices=BASELINES)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--dev-size", type=int, default=900)
    p.add_argument("--cache-dir", default=None)
    args = p.parse_args(argv)
    splits = load_splits(args.dev_size, args.split_seed, args.cache_dir)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / "split_report.json").write_text(json.dumps(splits.report, indent=2))
    for kind in args.baselines:
        run_baseline(kind, splits, args.output_dir)


if __name__ == "__main__":
    main()
