"""MedHallu loading, leakage-safe splitting, and synthetic records for tests."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field

DATASET_ID = "UTAustin-AIHealth/MedHallu"
REVISION = "515060458a945c633debc6fd5baac7764416b724"
TRAIN_CONFIG = "pqa_artificial"
TEST_CONFIG = "pqa_labeled"


@dataclass(frozen=True)
class Record:
    """One question with its matched correct/hallucinated answers.

    MedHallu pairs two answers with the same evidence. VitaminC pairs the same
    answer (a claim) with two passages; there ``counter_knowledge`` is the
    evidence shown with the hallucinated side.
    """

    record_id: str
    question: str
    knowledge: tuple[str, ...]
    correct: str
    hallucinated: str
    difficulty: str
    category: str
    source: str
    counter_knowledge: tuple[str, ...] | None = None
    page: str = ""


@dataclass
class Splits:
    train: list[Record]
    dev: list[Record]
    test: list[Record]
    report: dict = field(default_factory=dict)
    extra_tests: dict[str, list[Record]] = field(default_factory=dict)


def normalize_text(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def load_records(config: str, cache_dir: str | None = None) -> list[Record]:
    from datasets import load_dataset

    rows = load_dataset(DATASET_ID, config, split="train", revision=REVISION, cache_dir=cache_dir)
    return [
        Record(
            record_id=f"{config}-{i}",
            question=row["Question"].strip(),
            knowledge=tuple(p.strip() for p in row["Knowledge"] if p and p.strip()),
            correct=row["Ground Truth"].strip(),
            hallucinated=row["Hallucinated Answer"].strip(),
            difficulty=row["Difficulty Level"].strip().lower(),
            category=row["Category of Hallucination"].strip(),
            source=config,
        )
        for i, row in enumerate(rows)
    ]


def _is_degenerate(record: Record) -> bool:
    """A pair is unusable if either answer is empty or both answers are identical."""
    correct, hallucinated = normalize_text(record.correct), normalize_text(record.hallucinated)
    return not correct or not hallucinated or correct == hallucinated


def make_splits(
    artificial: list[Record],
    labeled: list[Record],
    dev_size: int = 900,
    seed: int = 0,
) -> Splits:
    """Split pqa_artificial into train/dev by question; pqa_labeled is the test set.

    Both answers of a record always share a split. Records with the same
    normalized question are kept together, and any artificial record whose
    question also appears in the test set is dropped to prevent leakage.
    """
    report: dict = {"seed": seed, "dev_size_requested": dev_size}

    degenerate_test = [r.record_id for r in labeled if _is_degenerate(r)]
    test = [r for r in labeled if not _is_degenerate(r)]
    degenerate_pool = [r.record_id for r in artificial if _is_degenerate(r)]

    test_questions = {normalize_text(r.question) for r in test}
    leaked = [r.record_id for r in artificial if normalize_text(r.question) in test_questions]
    leaked_set = set(leaked)
    degenerate_set = set(degenerate_pool)
    pool = [r for r in artificial if r.record_id not in leaked_set and r.record_id not in degenerate_set]

    groups: dict[str, list[Record]] = defaultdict(list)
    for record in pool:
        groups[normalize_text(record.question)].append(record)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)

    train: list[Record] = []
    dev: list[Record] = []
    for key in keys:
        (dev if len(dev) < dev_size else train).extend(groups[key])

    train_answers = {normalize_text(a) for r in train for a in (r.correct, r.hallucinated)}
    report.update(
        {
            "n_train": len(train),
            "n_dev": len(dev),
            "n_test": len(test),
            "duplicate_question_groups_in_pool": sum(len(g) > 1 for g in groups.values()),
            "dropped_artificial_overlapping_test_question": leaked,
            "dropped_degenerate_artificial": degenerate_pool,
            "dropped_degenerate_test": degenerate_test,
            "dev_answers_seen_in_train": sum(
                normalize_text(a) in train_answers for r in dev for a in (r.correct, r.hallucinated)
            ),
            "test_answers_seen_in_train": sum(
                normalize_text(a) in train_answers for r in test for a in (r.correct, r.hallucinated)
            ),
        }
    )
    return Splits(train=train, dev=dev, test=test, report=report)


def load_splits(dev_size: int = 900, seed: int = 0, cache_dir: str | None = None) -> Splits:
    return make_splits(
        load_records(TRAIN_CONFIG, cache_dir), load_records(TEST_CONFIG, cache_dir), dev_size, seed
    )


def limit(records: list[Record], n: int | None, seed: int = 0) -> list[Record]:
    """Deterministic subset for development runs; None keeps everything."""
    if n is None or n >= len(records):
        return records
    return random.Random(seed).sample(records, n)


def records_to_dicts(records: list[Record]) -> list[dict]:
    return [asdict(r) for r in records]


def synthetic_records(n: int, source: str = "synthetic", seed: int = 0) -> list[Record]:
    """Small, learnable fake records used by tests and smoke runs."""
    rng = random.Random(seed)
    drugs = ["aspirin", "metformin", "statin", "insulin", "warfarin", "heparin"]
    outcomes = ["mortality", "stroke", "readmission", "infection", "bleeding"]
    difficulties = ["easy", "medium", "hard"]
    categories = ["Misinterpretation of #Question#", "Incomplete Information"]
    records = []
    for i in range(n):
        drug, outcome = rng.choice(drugs), rng.choice(outcomes)
        effect = rng.choice(["reduced", "did not change"])
        wrong = "did not change" if effect == "reduced" else "reduced"
        records.append(
            Record(
                record_id=f"{source}-{i}",
                question=f"Does {drug} affect {outcome} in study {i}?",
                knowledge=(
                    f"Patients received {drug} in a cohort study. "
                    f"Treatment with {drug} {effect} {outcome} compared with controls.",
                    "Follow-up lasted two years.",
                ),
                correct=f"{drug.capitalize()} {effect} {outcome}.",
                hallucinated=f"{drug.capitalize()} {wrong} {outcome} by 30 percent.",
                difficulty=difficulties[i % 3],
                category=categories[i % 2],
                source=source,
            )
        )
    return records
