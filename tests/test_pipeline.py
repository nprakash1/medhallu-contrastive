import json

from medhallu import aggregate
from medhallu.baselines import run_baseline
from medhallu.train import TrainConfig, run


def test_training_and_aggregation_end_to_end(tiny_model_dir, tiny_splits, tmp_path):
    for lam in (0.0, 0.5):
        cfg = TrainConfig(
            model=tiny_model_dir, lambda_rank=lam, seed=1, epochs=2, batch_pairs=4, grad_accum=1,
            eval_batch_pairs=8, max_length=64, max_question_tokens=16, max_answer_tokens=16,
            output_dir=str(tmp_path), device="cpu", lr=1e-3,
        )
        metrics = run(cfg, splits=tiny_splits)
        run_dir = tmp_path / cfg.resolved_run_name()
        for name in ("metrics.json", "predictions_dev.csv", "predictions_test.csv", "history.jsonl",
                     "predictions_test_no_evidence.csv", "predictions_test_shuffled_evidence.csv"):
            assert (run_dir / name).exists(), name
        assert metrics["n"] == {"train": len(tiny_splits.train), "dev": len(tiny_splits.dev), "test": len(tiny_splits.test)}
        assert 0.0 <= metrics["test"]["headline"]["auroc"] <= 1.0
        assert set(metrics["test_evidence_ablations"]) == {"no_evidence", "shuffled_evidence"}

    run_baseline("length_only", tiny_splits, str(tmp_path))
    aggregate.main(["--results-dir", str(tmp_path), "--n-boot", "10"])
    comparisons = json.loads((tmp_path / "comparisons.json").read_text())
    assert comparisons[0]["dev_selected_lambda"] == 0.5
    assert "macro_f1" in (tmp_path / "summary.md").read_text()


def test_answer_only_mode_skips_test_time_ablations(tiny_model_dir, tiny_splits, tmp_path):
    cfg = TrainConfig(
        model=tiny_model_dir, input_mode="answer_only", epochs=1, batch_pairs=8, grad_accum=1,
        max_length=64, output_dir=str(tmp_path), device="cpu",
    )
    metrics = run(cfg, splits=tiny_splits)
    assert metrics["test_evidence_ablations"] == {}
