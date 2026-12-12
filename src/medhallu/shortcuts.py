"""Can a model solve the VitaminC pairs without comparing claim and passage?

Runs cheap classifiers that see only part of the input, or only surface overlap,
and reports test AUROC and pairwise accuracy (0.5 = chance). Also reports how
many inputs exceed the encoder's token limit.

Example:
    python -m medhallu.shortcuts --output-dir results/vitaminc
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import Record
from .encoding import content_words, split_sentences
from .vitaminc import load_splits

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_TOKEN = re.compile(r"\w+")


def _flat(records: list[Record]) -> tuple[list[str], list[str], np.ndarray]:
    """(claims, passages, supported) with all supported rows first."""
    claims = [r.correct for r in records] + [r.hallucinated for r in records]
    passages = [" ".join(r.knowledge) for r in records] + [" ".join(r.counter_knowledge or r.knowledge) for r in records]
    return claims, passages, np.r_[np.ones(len(records)), np.zeros(len(records))].astype(int)


def overlap_features(claim: str, passage: str) -> list[float]:
    c, p = set(_TOKEN.findall(claim.lower())), set(_TOKEN.findall(passage.lower()))
    cw, pw = content_words(claim), content_words(passage)
    cn, pn = set(_NUMBER.findall(claim)), set(_NUMBER.findall(passage))
    return [
        len(c & p) / max(len(c), 1),
        len(cw & pw) / max(len(cw), 1),
        len(cn & pn) / len(cn) if cn else 0.0,
        float(bool(cn)),
        np.log1p(len(passage.split())),
    ]


def _report(scores: np.ndarray, y: np.ndarray) -> dict[str, float]:
    n = len(y) // 2
    diff = scores[:n] - scores[n:]
    diff[np.abs(diff) < 1e-9] = 0.0  # identical inputs can differ by float noise
    return {"auroc": float(roc_auc_score(y, scores)), "pairwise_accuracy": float(((diff > 0) + 0.5 * (diff == 0)).mean())}


def run_checks(train: list[Record], tests: dict[str, list[Record]]) -> dict:
    tr_claims, tr_passages, tr_y = _flat(train)
    flat_tests = {name: _flat(records) for name, records in tests.items()}

    def tfidf():
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)

    def fit(x):
        return LogisticRegression(C=1.0, max_iter=1000).fit(x, tr_y)

    results: dict[str, dict] = {}
    claim_vec, passage_vec = tfidf(), tfidf()
    x_claim, x_passage = claim_vec.fit_transform(tr_claims), passage_vec.fit_transform(tr_passages)
    claim_lr, passage_lr, both_lr = fit(x_claim), fit(x_passage), fit(sp.hstack([x_claim, x_passage]).tocsr())
    overlap_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
        np.array([overlap_features(c, p) for c, p in zip(tr_claims, tr_passages)]), tr_y
    )
    for name, (claims, passages, y) in flat_tests.items():
        xc, xp = claim_vec.transform(claims), passage_vec.transform(passages)
        results[name] = {
            "claim only (TF-IDF)": _report(claim_lr.decision_function(xc), y),
            "passage only (TF-IDF)": _report(passage_lr.decision_function(xp), y),
            "passage length only": _report(np.array([float(len(p.split())) for p in passages]), y),
            "claim + passage, no interaction (TF-IDF)": _report(both_lr.decision_function(sp.hstack([xc, xp]).tocsr()), y),
            "word and number overlap": _report(
                overlap_lr.decision_function(np.array([overlap_features(c, p) for c, p in zip(claims, passages)])), y
            ),
        }
    return results


def truncation_stats(records: list[Record], tokenizer, max_length: int, max_question: int = 64, max_answer: int = 160) -> dict:
    """How many pairs lose any text to the question, answer or total token limits."""
    n = lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])  # noqa: E731
    lengths, evidence_cut, question_cut, answer_cut, any_cut = [], 0, 0, 0, 0
    for r in records:
        q = n(r.question) if r.question else 0
        longest, ev_cut, a_cut = 0, False, False
        for answer, knowledge in ((r.correct, r.knowledge), (r.hallucinated, r.counter_knowledge or r.knowledge)):
            a, e = n(answer), sum(n(s) for s in split_sentences(knowledge))
            special = 4 if q else 3
            longest = max(longest, q + a + e + special)
            a_cut |= a > max_answer
            ev_cut |= e > max_length - min(q, max_question) - min(a, max_answer) - special
        cut = ev_cut or a_cut or q > max_question
        lengths.append(longest)
        evidence_cut += ev_cut
        answer_cut += a_cut
        question_cut += q > max_question
        any_cut += cut
    total = len(records)
    return {
        "n_pairs": total,
        "max_length": max_length,
        "median_tokens": float(np.median(lengths)),
        "p99_tokens": float(np.percentile(lengths, 99)),
        "max_tokens": int(max(lengths)),
        "evidence_shortened": evidence_cut,
        "answer_truncated": answer_cut,
        "question_truncated": question_cut,
        "any_truncated": any_cut,
        "any_truncated_pct": round(100 * any_cut / total, 2),
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", default="results/vitaminc")
    p.add_argument("--tokenizer", default="google-bert/bert-base-uncased")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--medhallu", action="store_true", help="also report MedHallu truncation at 512 tokens")
    p.add_argument("--medhallu-tokenizer", default="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext")
    args = p.parse_args(argv)
    from transformers import AutoTokenizer

    splits = load_splits()
    checks = run_checks(splits.train, {"real": splits.test, **splits.extra_tests})
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    truncation = {
        f"vitaminc/{name}": truncation_stats(part, tokenizer, args.max_length)
        for name, part in (("train", splits.train), ("dev", splits.dev), ("test", splits.test))
    }
    if args.medhallu:
        from .data import load_splits as load_medhallu

        med, med_tok = load_medhallu(), AutoTokenizer.from_pretrained(args.medhallu_tokenizer)
        for name in ("train", "dev", "test"):
            truncation[f"medhallu/{name}"] = truncation_stats(getattr(med, name), med_tok, 512)

    lines = ["# VitaminC shortcut checks", "", "Trained on all training pairs. 0.5 is chance on both metrics.", ""]
    lines += ["| baseline | " + " | ".join(f"{t} AUROC | {t} pair acc." for t in checks) + " |", "|---|" + "---|" * (2 * len(checks))]
    for kind in checks["real"]:
        cells = " | ".join(f"{checks[t][kind]['auroc']:.3f} | {checks[t][kind]['pairwise_accuracy']:.3f}" for t in checks)
        lines.append(f"| {kind} | {cells} |")
    lines += ["", "# Truncation", "", "| split | pairs | limit | median tokens | 99th pct. | evidence shortened | any text cut | % |", "|---|---|---|---|---|---|---|---|"]
    for name, t in truncation.items():
        lines.append(
            f"| {name} | {t['n_pairs']} | {t['max_length']} | {t['median_tokens']:.0f} | {t['p99_tokens']:.0f} | "
            f"{t['evidence_shortened']} | {t['any_truncated']} | {t['any_truncated_pct']:.2f} |"
        )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "shortcuts.json").write_text(json.dumps({"splits": splits.report, "checks": checks, "truncation": truncation}, indent=2))
    (out / "shortcuts.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
