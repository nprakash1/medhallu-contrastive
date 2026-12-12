import json

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer

from medhallu import experiment, handcheck, report
from medhallu.data import Splits
from medhallu.encoding import InputEncoder
from medhallu.losses import combined_loss, ranking_loss
from medhallu.shortcuts import run_checks
from medhallu.train import PairDataset, TrainConfig, run
from medhallu.vitaminc import _keys, build_pairs, case_of, drop_overlap, edit_bucket, sample_cases, words_changed

DRUGS = ["aspirin", "metformin", "statin", "insulin", "warfarin", "heparin"]
OUTCOMES = ["mortality", "stroke", "readmission", "infection", "bleeding"]


def case_rows(i, origin="real"):
    """A complete 2x2 case: two claims, two passages, labels flipped."""
    drug, outcome = DRUGS[i % 6], OUTCOMES[i % 5]
    claims = [f"{drug} reduced {outcome} in study {i}", f"{drug} did not change {outcome} in study {i}"]
    passages = [f"Treatment with {drug} {e} {outcome} in study {i}." for e in ("reduced", "did not change")]
    return [
        {"case_id": f"c{i}", "label": "SUPPORTS" if c == p else "REFUTES", "claim": claims[c], "evidence": passages[p],
         "page": f"Page {i}", "revision_type": origin}
        for c in (0, 1) for p in (0, 1)
    ]


def pairs(n, start=0, origin="real"):
    return build_pairs([row for i in range(start, start + n) for row in case_rows(i, origin)], origin)


def test_pairs_keep_only_complete_cases_and_balance_claims_and_passages():
    incomplete = case_rows(99)[:3]
    unlabeled = [{**r, "case_id": "nei", "label": "NOT ENOUGH INFO"} for r in case_rows(98)]
    records = build_pairs([*case_rows(0), *incomplete, *unlabeled, *case_rows(1, "synthetic")], "real")
    assert [r.record_id for r in records] == ["c0:0", "c0:1"]
    assert all(r.correct == r.hallucinated and r.knowledge != r.counter_knowledge for r in records)
    # Each passage supports one claim and refutes the other, so neither part alone predicts the label.
    assert {r.knowledge for r in records} == {r.counter_knowledge for r in records}


def test_overlapping_cases_are_dropped_whole():
    held_out = pairs(1)
    shared_page = [{**r, "page": "Page 0"} for r in case_rows(5)]
    kept, dropped = drop_overlap(build_pairs([*shared_page, *case_rows(6)], "real"), _keys(held_out))
    assert dropped == 1 and {case_of(r) for r in kept} == {"c6"}


def test_samples_use_whole_cases_and_nest():
    records = pairs(30)
    small, large = sample_cases(records, 10, seed=3), sample_cases(records, 40, seed=3)
    assert len(small) == 10 and len(large) == 40
    assert len({case_of(r) for r in small}) == 5
    assert {r.record_id for r in small} < {r.record_id for r in large}
    assert {r.record_id for r in small} != {r.record_id for r in sample_cases(records, 10, seed=4)}


def test_edit_size():
    assert words_changed("a b c", "a b d") == 1
    assert [edit_bucket(n) for n in (1, 2, 3, 5, 6)] == ["1-2 words", "1-2 words", "3-5 words", "3-5 words", "6+ words"]


def test_input_parts_do_not_leak_the_label(tiny_model_dir):
    records = pairs(6)
    encoder = InputEncoder(AutoTokenizer.from_pretrained(tiny_model_dir), max_length=64)
    claim_only = PairDataset(records, encoder, "answer_only")
    assert all(pos == neg for pos, neg in claim_only)
    passage_only = PairDataset(records, encoder, "evidence_only")
    as_ids = lambda side: sorted(tuple(item[side]["input_ids"]) for item in passage_only)  # noqa: E731
    assert as_ids(0) == as_ids(1)
    pos, neg = PairDataset(records, encoder, "full")[0]
    assert pos != neg
    assert pos["input_ids"][1] != encoder.tokenizer.sep_token_id  # no empty question segment
    with pytest.raises(ValueError):
        PairDataset(records, encoder, "shuffled_evidence")


def test_mismatched_ranking_uses_other_pairs_and_leaves_bce_alone():
    scores = torch.tensor([2.0, 0.5, -1.0, 1.0, 0.0, -3.0])
    _, matched = combined_loss(scores, 3, 1.0)
    _, mismatched = combined_loss(scores, 3, 1.0, "mismatched")
    assert matched["bce"] == mismatched["bce"]
    assert mismatched["rank"] == pytest.approx(ranking_loss(scores[:3], torch.tensor([-3.0, 1.0, 0.0])).item())
    assert mismatched["rank"] != pytest.approx(matched["rank"])
    # A final batch with one pair has no other pair to compare with.
    loss, parts = combined_loss(torch.tensor([1.0, 2.0]), 1, 1.0, "mismatched")
    assert parts["rank"] == 0.0 and loss.item() == pytest.approx(parts["bce"])


def test_shortcut_checks_flag_only_real_interactions():
    checks = run_checks(pairs(60), {"real": pairs(20, 100)})["real"]
    for name in ("claim only (TF-IDF)", "passage only (TF-IDF)", "claim + passage, no interaction (TF-IDF)"):
        assert checks[name]["auroc"] == pytest.approx(0.5, abs=0.01)
        assert checks[name]["pairwise_accuracy"] == pytest.approx(0.5, abs=0.01)
    assert checks["word and number overlap"]["pairwise_accuracy"] > 0.9


@pytest.fixture
def small_experiment(tiny_model_dir, tmp_path, monkeypatch):
    splits = Splits(train=pairs(40), dev=pairs(8, 200), test=pairs(10, 300), report={}, extra_tests={"synthetic": pairs(6, 400, "synthetic")})
    monkeypatch.setattr(experiment, "load_splits", lambda cache_dir=None: splits)
    monkeypatch.setattr(experiment, "PILOT_SIZES", (16, 24))
    monkeypatch.setattr(experiment, "TUNE_SIZE", 24)
    base = ["--output-dir", str(tmp_path), "--model", tiny_model_dir, "--device", "cpu", "--epochs", "1", "--batch-pairs", "8"]
    return tmp_path, base


def test_experiment_stages_and_report(small_experiment, monkeypatch, capsys):
    out, base = small_experiment
    with pytest.raises(SystemExit, match="tune"):
        experiment.main(["main", *base])
    experiment.main(["pilot", *base])
    experiment.main(["tune", *base])
    tuning = [json.loads(p.read_text()) for p in (out / "tuning").glob("*/metrics.json")]
    assert tuning and all(m["test"] is None for m in tuning)  # choices never see test

    grid = ["--sizes", "16", "all", "--seeds", "13", "42"]
    for shard in ("0/2", "1/2"):
        experiment.main(["main", *base, *grid, "--shard", shard])
    runs = {p.parent.name: json.loads(p.read_text()) for p in (out / "main").glob("*/metrics.json")}
    assert len(runs) == 2 * 3 * 2
    capsys.readouterr()
    experiment.main(["main", *base, *grid])
    assert capsys.readouterr().out.count("skip") == 12
    with pytest.raises(SystemExit, match="different settings"):
        experiment.main(["main", *base, *grid, "--epochs", "2"])
    with pytest.raises(SystemExit, match="tuning"):
        experiment.main(["main", *base, "--seeds", "0"])

    saved = np.load(next((out / "main").glob("*/predictions_test.npz")))
    assert len(saved["record_id"]) == 20

    report.main(["--output-dir", str(out)])
    text = (out / "results.md").read_text()
    assert "BCE + matched ranking" in text and "synthetic edits (not trained on)" in text
    assert (out / "learning_curve.pdf").exists() and (out / "learning_curve.png").exists()
    diffs = pd.read_csv(out / "comparisons.csv")
    assert set(diffs["n_seeds"]) == {2}


def test_losses_share_data_and_batches(tiny_model_dir, tmp_path):
    """With lambda = 0 the pairing setting must change nothing."""
    splits = Splits(train=pairs(10), dev=pairs(6, 200), test=pairs(6, 300), report={})
    scores = []
    for pairing in ("matched", "mismatched"):
        cfg = TrainConfig(model=tiny_model_dir, dataset="vitaminc", rank_pairing=pairing, epochs=1, batch_pairs=4, grad_accum=1, max_length=64,
                          eval_input_modes=[], output_dir=str(tmp_path), run_name=pairing, device="cpu", compact_predictions=True)
        run(cfg, splits=splits)
        scores.append(np.load(tmp_path / pairing / "predictions_test.npz")["correct"])
    np.testing.assert_allclose(*scores)


def test_t_interval_and_verdict():
    mean, lo, hi = report.t_interval(np.array([0.01, 0.02, 0.03]))
    assert mean == pytest.approx(0.02) and lo == pytest.approx(0.02 - 4.3027 * 0.01 / np.sqrt(3), abs=1e-4)
    assert report.verdict(lo, hi) == "no clear difference"
    assert report.verdict(0.001, 0.01) == "higher" and report.verdict(-0.02, -0.01) == "lower"
    assert np.isnan(report.t_interval(np.array([0.01]))[1])


def test_handcheck_round_trip(tmp_path):
    handcheck.make(tmp_path, pairs(30), ["a", "b"], n=12, seed=0)
    sheet = pd.read_csv(tmp_path / "labels_a.csv", encoding="utf-8-sig")
    assert len(sheet) == 12 and "record_id" not in sheet  # nothing in the sheet reveals the answer
    with pytest.raises(SystemExit, match="blank"):
        handcheck.score(tmp_path, ["a", "b"])
    with pytest.raises(SystemExit, match="overwrite"):
        handcheck.make(tmp_path, pairs(30), ["a"], n=12, seed=0)
    key = pd.read_csv(tmp_path / "answer_key_do_not_open.csv")
    for name in ("a", "b"):
        filled = sheet.assign(passage_a=key["passage_a"], passage_b=key["passage_b"])
        if name == "b":
            filled.loc[0, "passage_a"] = " Unclear "
        filled.to_csv(tmp_path / f"labels_{name}.csv", index=False, encoding="utf-8-sig")
    result = handcheck.score(tmp_path, ["a", "b"])
    assert result["agreement_with_dataset"]["a"]["percent"] == 1.0
    assert result["between_labelers"]["percent"] == pytest.approx(23 / 24)
    assert result["unclear"] == {"a": 0, "b": 1}
