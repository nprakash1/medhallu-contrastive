import numpy as np
import torch
import torch.nn.functional as F

from medhallu.aggregate import _metrics_on, _run_arrays, paired_bootstrap
from medhallu.data import synthetic_records
from medhallu.losses import combined_loss
from medhallu.metrics import evaluate_predictions, pairwise_accuracy, predictions_frame, select_threshold


def test_lambda_zero_is_plain_bce():
    scores = torch.tensor([2.0, -1.0, 0.5, 1.0])
    loss, parts = combined_loss(scores, n_pairs=2, lambda_rank=0.0)
    expected = F.binary_cross_entropy_with_logits(scores, torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert torch.isclose(loss, expected)
    assert parts["rank"] > 0


def test_rank_loss_formula_and_direction():
    good = torch.tensor([3.0, 3.0, -3.0, -3.0])
    bad = torch.tensor([-3.0, -3.0, 3.0, 3.0])
    _, g = combined_loss(good, 2, 1.0)
    _, b = combined_loss(bad, 2, 1.0)
    assert g["rank"] < b["rank"]
    assert np.isclose(g["rank"], np.log1p(np.exp(-6.0)), atol=1e-6)
    loss, parts = combined_loss(bad, 2, 0.5)
    assert np.isclose(loss.item(), parts["bce"] + 0.5 * parts["rank"], atol=1e-6)


def _frame(pos, neg, n=None):
    records = synthetic_records(len(pos) if n is None else n)
    return predictions_frame(records, np.asarray(pos, float), np.asarray(neg, float))


def test_perfect_scores_give_perfect_metrics():
    df = _frame([2, 3, 1, 4, 2, 5], [-1, -2, -3, -1, -2, -4])
    t = select_threshold(df["label_hallucinated"].to_numpy(), df["p_hallucinated"].to_numpy())
    report = evaluate_predictions(df, t)
    assert report["overall"]["macro_f1"] == 1.0
    assert report["overall"]["auroc"] == 1.0
    assert report["headline"]["hard_hallucination_f1"] == 1.0
    assert set(report["by_difficulty"]) == {"easy", "medium", "hard"}


def test_pairwise_accuracy_differs_from_classification():
    # Correct answer always ranks higher, but all scores are positive: ranking is
    # perfect while a fixed 0.5 threshold flags nothing as hallucinated.
    df = _frame([5, 6, 7, 8], [4, 5, 6, 7])
    assert pairwise_accuracy(df) == 1.0
    report = evaluate_predictions(df, threshold=0.5)
    assert report["overall"]["hallucination_recall"] == 0.0


def test_bootstrap_fast_metrics_match_pandas_metrics(tmp_path):
    rng = np.random.default_rng(0)
    df = _frame(rng.normal(1, 1, 30), rng.normal(-0.5, 1, 30))
    t = 0.45
    report = evaluate_predictions(df, t)
    df.to_csv(tmp_path / "predictions_test.csv", index=False)
    arrays = _run_arrays(str(tmp_path), t)
    fast = _metrics_on(arrays, np.arange(len(arrays["ids"])))
    for k in ("macro_f1", "hallucination_f1", "auroc", "pairwise_accuracy"):
        assert np.isclose(fast[k], report["overall"][k])
    assert np.isclose(fast["hard_hallucination_f1"], report["by_difficulty"]["hard"]["hallucination_f1"])
    boot = paired_bootstrap([arrays], [arrays], n_boot=20)
    assert boot["macro_f1"]["diff"] == 0.0
