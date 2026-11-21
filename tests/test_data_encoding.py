from dataclasses import replace

import pytest
from transformers import AutoTokenizer

from medhallu.data import make_splits, normalize_text, synthetic_records
from medhallu.encoding import InputEncoder, select_sentences, shuffled_knowledge, split_sentences


def test_splits_keep_questions_together_and_drop_test_leakage():
    artificial = synthetic_records(50, "pqa_artificial")
    labeled = synthetic_records(10, "pqa_labeled", seed=3)
    # duplicate question inside the pool and one artificial question that leaks into test
    artificial.append(replace(artificial[0], record_id="pqa_artificial-dup"))
    artificial.append(replace(artificial[1], record_id="pqa_artificial-leak", question=labeled[0].question))
    artificial.append(replace(artificial[2], record_id="pqa_artificial-same", hallucinated=artificial[2].correct))

    splits = make_splits(artificial, labeled, dev_size=10, seed=0)
    q = lambda rs: {normalize_text(r.question) for r in rs}
    assert not q(splits.train) & q(splits.dev)
    assert not (q(splits.train) | q(splits.dev)) & q(splits.test)
    assert "pqa_artificial-leak" in splits.report["dropped_artificial_overlapping_test_question"]
    assert "pqa_artificial-same" in splits.report["dropped_degenerate_artificial"]
    ids = {r.record_id: s for s, rs in (("train", splits.train), ("dev", splits.dev)) for r in rs}
    assert ids["pqa_artificial-0"] == ids["pqa_artificial-dup"]
    assert len(splits.dev) in (10, 11)
    # deterministic
    again = make_splits(artificial, labeled, dev_size=10, seed=0)
    assert [r.record_id for r in again.dev] == [r.record_id for r in splits.dev]


def test_sentence_selection_keeps_order_and_budget():
    sentences = ["Background on cohorts.", "Statins reduced stroke risk.", "Funding was public.", "Stroke outcomes improved."]
    lengths = [4, 5, 4, 4]
    assert select_sentences("q", sentences, lengths, 100) == [0, 1, 2, 3]
    kept = select_sentences("Do statins reduce stroke?", sentences, lengths, 9)
    assert kept == [1, 3]
    assert sum(lengths[i] for i in kept) <= 9


def test_split_sentences():
    assert split_sentences(["One here. Two (b) there! 3 more?", "Next."]) == ["One here.", "Two (b) there!", "3 more?", "Next."]


def test_shuffled_knowledge_is_a_derangement():
    records = synthetic_records(9)
    donors = shuffled_knowledge(records, seed=0)
    assert all(donors[r.record_id] is not r.knowledge for r in records)
    assert donors == shuffled_knowledge(records, seed=0)


@pytest.mark.parametrize("mode", ["full", "no_evidence", "answer_only"])
def test_encoder_layout(tiny_model_dir, mode):
    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    enc = InputEncoder(tok, max_length=40, max_question_tokens=12, max_answer_tokens=10)
    r = synthetic_records(1)[0]
    out = enc.encode(r.question, r.knowledge, r.correct, mode)
    ids, types = out["input_ids"], out["token_type_ids"]
    assert len(ids) == len(types) <= 40
    assert ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id
    n_sep = ids.count(tok.sep_token_id)
    assert n_sep == {"full": 3, "no_evidence": 2, "answer_only": 1}[mode]
    answer_ids = tok(r.correct, add_special_tokens=False)["input_ids"]
    assert [i for i, t in zip(ids, types) if t == 1] == answer_ids + [tok.sep_token_id]


def test_evidence_is_identical_for_both_answers(tiny_model_dir):
    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    enc = InputEncoder(tok, max_length=48, max_question_tokens=12, max_answer_tokens=16)
    r = synthetic_records(1)[0]
    a = enc.encode(r.question, r.knowledge, r.correct, "full")
    b = enc.encode(r.question, r.knowledge, r.hallucinated, "full")
    first = lambda e: [i for i, t in zip(e["input_ids"], e["token_type_ids"]) if t == 0]
    assert first(a) == first(b)
