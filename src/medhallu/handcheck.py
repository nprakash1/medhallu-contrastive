"""Blind label check: two people judge the same sampled pairs, then we score agreement.

`make` writes one sheet per labeler plus a separate answer key. Each row shows a
claim and its two passages in random order. Labelers fill `passage_a` and
`passage_b` with: supports, refutes, or unclear. They should work alone and not
open the key until both are finished.

Example:
    python -m medhallu.handcheck make --labelers neal jai
    python -m medhallu.handcheck score --labelers neal jai
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .vitaminc import case_of, load_splits

LABELS = ("supports", "refutes", "unclear")


def sample_pairs(records, n: int, seed: int):
    """``n`` pairs from different pages, so one heavily edited page cannot dominate."""
    order = sorted(records, key=lambda r: r.record_id)
    random.Random(seed).shuffle(order)
    chosen, pages = [], set()
    for r in order:
        if r.page not in pages:
            chosen.append(r)
            pages.add(r.page)
        if len(chosen) == n:
            break
    return chosen


def make(out: Path, records, labelers: list[str], n: int, seed: int) -> None:
    existing = [p for p in (out / f"labels_{name}.csv" for name in labelers) if p.exists()]
    if existing:
        raise SystemExit(f"Refusing to overwrite {', '.join(map(str, existing))}")
    rng = random.Random(seed + 1)
    sheet, key = [], []
    for i, r in enumerate(sample_pairs(records, n, seed), 1):
        supported_first = rng.random() < 0.5
        a, b = (r.knowledge[0], r.counter_knowledge[0]) if supported_first else (r.counter_knowledge[0], r.knowledge[0])
        sheet.append({"item": i, "claim": r.correct, "passage_a_text": a, "passage_b_text": b, "passage_a": "", "passage_b": "", "notes": ""})
        key.append({"item": i, "record_id": r.record_id, "case_id": case_of(r), "page": r.page,
                    "passage_a": LABELS[0] if supported_first else LABELS[1], "passage_b": LABELS[1] if supported_first else LABELS[0]})
    out.mkdir(parents=True, exist_ok=True)
    for name in labelers:
        pd.DataFrame(sheet).to_csv(out / f"labels_{name}.csv", index=False, encoding="utf-8-sig")  # BOM: Excel reads it as UTF-8
    pd.DataFrame(key).to_csv(out / "answer_key_do_not_open.csv", index=False)
    print(f"Wrote {len(sheet)} pairs for {', '.join(labelers)} to {out}")


def read_labels(path: Path) -> pd.Series:
    """One label per passage, indexed by (item, passage)."""
    df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False).set_index("item")[["passage_a", "passage_b"]]
    labels = df.stack().str.strip().str.lower()
    bad = labels[~labels.isin(LABELS)]
    if len(bad):
        raise SystemExit(f"{path}: {len(bad)} cells are blank or not one of {LABELS}; first at item {bad.index[0][0]}")
    return labels


def score(out: Path, labelers: list[str]) -> dict:
    key = read_labels(out / "answer_key_do_not_open.csv")
    given = {name: read_labels(out / f"labels_{name}.csv") for name in labelers}
    for name, labels in given.items():
        if not labels.index.equals(key.index):
            raise SystemExit(f"labels_{name}.csv does not have the same items as the answer key")
    result = {"n_pairs": int(len(key) / 2), "n_judgments": int(len(key)), "agreement_with_dataset": {}, "unclear": {}}
    for name, labels in given.items():
        result["agreement_with_dataset"][name] = {"percent": float((labels == key).mean()), "kappa": float(cohen_kappa_score(labels, key))}
        result["unclear"][name] = int((labels == "unclear").sum())
    if len(labelers) == 2:
        a, b = (given[name] for name in labelers)
        result["between_labelers"] = {"percent": float((a == b).mean()), "kappa": float(cohen_kappa_score(a, b))}
        both_disagree = (a == b) & (a != key)
        result["items_where_both_disagree_with_dataset"] = sorted({int(i) for i, _ in key.index[both_disagree]})
    (out / "agreement.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["make", "score"])
    p.add_argument("--labelers", nargs="+", required=True)
    p.add_argument("--output-dir", default="handcheck")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = Path(args.output_dir)
    if args.action == "make":
        make(out, load_splits().test, args.labelers, args.n, args.seed)
    else:
        score(out, args.labelers)


if __name__ == "__main__":
    main()
