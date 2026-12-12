"""VitaminC as matched evidence pairs: one claim, a supporting and a refuting passage.

VitaminC (Schuster et al., NAACL 2021) starts from Wikipedia edits. For an edit
that changes a fact, annotators wrote two claims, so one *case* is a 2x2 block:

                 passage before    passage after
    claim 1      SUPPORTS          REFUTES
    claim 2      REFUTES           SUPPORTS

We keep only complete blocks. Every claim and every passage then appears once
with each label, so a model that sees only the claim, or only the passage, is at
chance by construction. Subsets are drawn by case, which keeps that property.

Each claim becomes one ``Record``. The claim is the answer on both sides of the
pair; ``knowledge`` holds the supporting passage and ``counter_knowledge`` the
refuting one. "Hallucinated" therefore means "refuted by the given passage".
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from .data import Record, Splits, normalize_text

DATASET_ID = "tals/vitaminc"
# Commit of the Hub's parquet copy of the dataset, pinned for reproducibility.
REVISION = "86c0d1d5e754efc883b706b31246f5417d6d4a0b"
SPLIT_FILES = {"train": "train", "dev": "validation", "test": "test"}
ORIGINS = ("real", "synthetic")
EDIT_BUCKETS = ("1-2 words", "3-5 words", "6+ words")

# Page-title keywords. On test this matches few pages, almost all of them about
# COVID-19 in one region, so it is a health *topic* slice, not clinical text.
_HEALTH = re.compile(
    r"\b(?:covid|coronavirus|pandemic|epidemic|outbreak|disease|virus|vaccin\w*|cancer|drug|medicine|medical|"
    r"syndrome|health|hospital|disorder|infection|influenza|diabetes|surgery|therapy|patients?)\b",
    re.I,
)


def download(split: str, cache_dir: str | None = None) -> list[dict]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        DATASET_ID, f"default/{SPLIT_FILES[split]}/0000.parquet", repo_type="dataset", revision=REVISION, cache_dir=cache_dir
    )
    columns = ["case_id", "label", "claim", "evidence", "page", "revision_type"]
    return pd.read_parquet(path, columns=columns).to_dict("records")


def words_changed(a: str, b: str) -> int:
    """Size of the edit between two passages, in words."""
    ca, cb = Counter(a.lower().split()), Counter(b.lower().split())
    return max(sum((ca - cb).values()), sum((cb - ca).values()))


def edit_bucket(n: int) -> str:
    return EDIT_BUCKETS[0] if n <= 2 else EDIT_BUCKETS[1] if n <= 5 else EDIT_BUCKETS[2]


def build_pairs(rows: list[dict], origin: str) -> list[Record]:
    """Matched pairs from complete 2x2 cases of one origin ("real" or "synthetic")."""
    cases: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["revision_type"] == origin and row["label"] in ("SUPPORTS", "REFUTES"):
            cases[row["case_id"]].append(row)

    records = []
    for case_id, case in cases.items():
        by_claim: dict[str, dict[str, str]] = defaultdict(dict)
        by_passage: dict[str, set[str]] = defaultdict(set)
        for row in case:
            by_claim[row["claim"].strip()][row["label"]] = row["evidence"].strip()
            by_passage[row["evidence"].strip()].add(row["label"])
        complete = (
            len(case) == 4
            and len(by_claim) == 2
            and len(by_passage) == 2
            and all(len(v) == 2 for v in by_claim.values())
            and all(len(v) == 2 for v in by_passage.values())
        )
        if not complete:
            continue
        page = case[0]["page"]
        for i, (claim, passages) in enumerate(by_claim.items()):
            n_changed = words_changed(passages["SUPPORTS"], passages["REFUTES"])
            records.append(
                Record(
                    record_id=f"{case_id}:{i}",
                    question="",
                    knowledge=(passages["SUPPORTS"],),
                    correct=claim,
                    hallucinated=claim,
                    difficulty=edit_bucket(n_changed),
                    category="health topic" if _HEALTH.search(page) else "other topic",
                    source=f"vitaminc-{origin}",
                    counter_knowledge=(passages["REFUTES"],),
                    page=page,
                )
            )
    return records


def case_of(record: Record) -> str:
    return record.record_id.rsplit(":", 1)[0]


def _keys(records: list[Record]) -> set[tuple[str, str]]:
    """Pages, claims and passages, as lookup keys for leakage checks."""
    keys = set()
    for r in records:
        keys.add(("page", normalize_text(r.page)))
        keys.add(("claim", normalize_text(r.correct)))
        keys.update(("passage", normalize_text(p)) for p in (*r.knowledge, *(r.counter_knowledge or ())))
    return keys


def drop_overlap(records: list[Record], blocked: set[tuple[str, str]]) -> tuple[list[Record], int]:
    """Drop whole cases that share a page, claim or passage with a held-out split."""
    bad = {case_of(r) for r in records if _keys([r]) & blocked}
    kept = [r for r in records if case_of(r) not in bad]
    return kept, len(bad)


def sample_cases(records: list[Record], n_pairs: int | None, seed: int) -> list[Record]:
    """``n_pairs`` pairs drawn as complete cases; for one seed, smaller samples nest inside larger ones."""
    if n_pairs is None or n_pairs >= len(records):
        return records
    cases: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        cases[case_of(r)].append(r)
    ids = sorted(cases)
    random.Random(seed).shuffle(ids)
    return [r for case_id in ids[: n_pairs // 2] for r in cases[case_id]]


def load_splits(dev_size: int = 2000, origin: str = "real", cache_dir: str | None = None) -> Splits:
    """Official train/dev/test with cross-split overlap removed.

    Training, model selection and the main test set use ``origin`` pairs. The
    other origin's test pairs are returned as an extra, never-trained-on set.
    """
    rows = {split: download(split, cache_dir) for split in SPLIT_FILES}
    other = next(o for o in ORIGINS if o != origin)
    test = build_pairs(rows["test"], origin)
    extra = build_pairs(rows["test"], other)
    held_out = _keys(test) | _keys(extra)
    dev_all, dev_dropped = drop_overlap(build_pairs(rows["dev"], origin), held_out)
    train, train_dropped = drop_overlap(build_pairs(rows["train"], origin), held_out | _keys(dev_all))
    dev = sample_cases(dev_all, dev_size, seed=0)
    report = {
        "dataset": DATASET_ID,
        "revision": REVISION,
        "origin": origin,
        "n_train": len(train),
        "n_dev": len(dev),
        "n_dev_available": len(dev_all),
        "n_test": len(test),
        f"n_test_{other}": len(extra),
        "cases_dropped_for_overlap": {"train": train_dropped, "dev": dev_dropped},
        "pages": {name: len({r.page for r in part}) for name, part in (("train", train), ("dev", dev), ("test", test))},
        "test_by_edit_size": dict(Counter(r.difficulty for r in test)),
        "test_by_topic": dict(Counter(r.category for r in test)),
        "test_health_pages": len({r.page for r in test if r.category == "health topic"}),
    }
    return Splits(train=train, dev=dev, test=test, report=report, extra_tests={other: extra})
