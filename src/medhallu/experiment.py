"""VitaminC experiment: does a ranking loss on matched pairs beat plain BCE?

Three losses share data, batches, optimizer and schedule for a given seed and
training size:

    bce         L_BCE
    matched     L_BCE + lambda * ranking loss on the two passages of one claim
    mismatched  the same ranking loss, but between different claims (control)

Stages, in order:

    pilot   BCE alone at a few sizes, dev only: is there room to improve?
    tune    three settings per loss at one size, dev only -> tuned.json
    main    every size x loss x seed, scored once on test
    probes  BCE trained on the claim alone and on the passage alone (shortcut check)

Finished runs are skipped, so rerun the same command after a disconnect. To use
one large GPU fully, start several processes with --shard 0/3, 1/3, 2/3.

Example:
    python -m medhallu.experiment pilot --output-dir results/vitaminc
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .train import TrainConfig, run
from .vitaminc import load_splits, sample_cases

LOSSES = ("bce", "matched", "mismatched")
SIZES = (500, 2000, 8000, 32000, None)  # training pairs; None = all
# Small sets get more epochs so every run has time to converge; the best dev
# checkpoint is restored, so extra epochs cannot hurt a run that peaks early.
EPOCHS = {500: 20, 2000: 10, 8000: 4, 32000: 2, None: 2}
SEEDS = (13, 42, 87, 101, 202)
TUNE_SEEDS = (0, 1)  # never reused in the main stage
TUNE_SIZE = 2000
LR_GRID = (1e-5, 2e-5, 5e-5)
LAMBDA_GRID = (0.5, 1.0, 2.0)
EVALS_PER_RUN = 8
PILOT_SIZES = (500, 2000, 8000)
ROOM = (0.60, 0.90)  # dev pairwise accuracy where a difference could show


def size_label(size: int | None) -> str:
    return "all" if size is None else str(size)


def parse_size(text: str) -> int | None:
    return None if text == "all" else int(text)


def epochs_for(size: int | None) -> int:
    if size in EPOCHS:
        return EPOCHS[size]
    return max(2, math.ceil(16000 / size))


def make_config(args, loss: str, size, seed: int, lr: float, lam: float, n_train: int, stage: str, input_mode="full") -> TrainConfig:
    epochs = args.epochs or epochs_for(size)
    steps = math.ceil(n_train / args.batch_pairs) * epochs
    mode = "" if input_mode == "full" else f"_{input_mode}"
    detail = f"_lr{lr:g}_lam{lam:g}" if stage in ("pilot", "tune") else ""
    return TrainConfig(
        model=args.model,
        dataset="vitaminc",
        lambda_rank=0.0 if loss == "bce" else lam,
        rank_pairing="mismatched" if loss == "mismatched" else "matched",
        input_mode=input_mode,
        seed=seed,
        split_seed=0,
        epochs=epochs,
        lr=lr,
        batch_pairs=args.batch_pairs,
        grad_accum=1,
        eval_batch_pairs=args.eval_batch_pairs,
        max_length=256,
        eval_every=max(1, steps // EVALS_PER_RUN),
        patience=EVALS_PER_RUN + 1,  # no early stopping: every loss gets the same number of steps
        select_metric="auroc",
        eval_input_modes=[],
        limit_eval=args.limit_eval,
        eval_test=stage in ("main", "probes"),
        compact_predictions=True,
        output_dir=str(Path(args.output_dir) / ("tuning" if stage in ("pilot", "tune") else stage)),
        run_name=f"{Path(args.model).name}{mode}_n{size_label(size)}_{loss}{detail}_s{seed}",
        device=args.device,
        precision=args.precision,
    )


def finished(cfg: TrainConfig) -> dict | None:
    """Metrics of a completed run; refuses to reuse one trained with other settings."""
    path = Path(cfg.output_dir) / cfg.resolved_run_name() / "metrics.json"
    if not path.exists():
        return None
    metrics = json.loads(path.read_text())
    keys = ("model", "lambda_rank", "rank_pairing", "lr", "epochs", "batch_pairs", "max_length", "limit_eval", "input_mode")
    wanted = {k: getattr(cfg, k) for k in keys}
    changed = {k: (metrics["config"][k], v) for k, v in wanted.items() if metrics["config"][k] != v}
    if changed:
        raise SystemExit(f"{path.parent} was trained with different settings (old, new): {changed}. Use a new --output-dir.")
    return metrics


class Runner:
    def __init__(self, args):
        self.args = args
        self.splits = load_splits(cache_dir=args.cache_dir)
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "splits.json").write_text(json.dumps(self.splits.report, indent=2))

    def __call__(self, loss, size, seed, lr, lam, stage, input_mode="full") -> dict:
        train = sample_cases(self.splits.train, size, seed)
        cfg = make_config(self.args, loss, size, seed, lr, lam, len(train), stage, input_mode)
        done = finished(cfg)
        if done:
            print(f"skip {cfg.run_name}", flush=True)
            return done
        print(f"\n=== {cfg.run_name}: {len(train)} pairs, {cfg.epochs} epochs", flush=True)
        self.splits.train, full = train, self.splits.train
        try:
            return run(cfg, splits=self.splits)
        finally:
            self.splits.train = full


def dev_scores(metrics: dict) -> dict[str, float]:
    h = metrics["dev"]["headline"]
    return {k: h[k] for k in ("auroc", "macro_f1", "pairwise_accuracy")}


def pilot(runner: Runner) -> None:
    rows = []
    for size in PILOT_SIZES:
        m = runner("bce", size, TUNE_SEEDS[0], 2e-5, 0.0, "tune")
        rows.append((size, dev_scores(m), m["train_seconds"]))
    print("\n| pairs | dev AUROC | dev macro-F1 | dev pairwise acc. | minutes | verdict |\n|---|---|---|---|---|---|")
    for size, s, seconds in rows:
        acc = s["pairwise_accuracy"]
        verdict = "near chance" if acc < ROOM[0] else "near ceiling" if acc > ROOM[1] else "room to improve"
        print(f"| {size} | {s['auroc']:.3f} | {s['macro_f1']:.3f} | {acc:.3f} | {seconds / 60:.1f} | {verdict} |")


def tune(runner: Runner) -> dict:
    """Three settings per loss, chosen by mean dev AUROC over the tuning seeds."""

    def score(loss, lr, lam):
        return float(np.mean([dev_scores(runner(loss, TUNE_SIZE, s, lr, lam, "tune"))["auroc"] for s in TUNE_SEEDS]))

    lr_scores = {lr: score("bce", lr, 0.0) for lr in LR_GRID}
    lr = max(lr_scores, key=lr_scores.get)
    table = {"bce": {f"lr={k:g}": v for k, v in lr_scores.items()}}
    tuned = {"lr": lr, "lambda": {}}
    for loss in ("matched", "mismatched"):
        scores = {lam: score(loss, lr, lam) for lam in LAMBDA_GRID}
        tuned["lambda"][loss] = max(scores, key=scores.get)
        table[loss] = {f"lambda={k:g}": v for k, v in scores.items()}
    tuned.update(model=runner.args.model, size=TUNE_SIZE, seeds=list(TUNE_SEEDS), dev_auroc=table)
    (Path(runner.args.output_dir) / "tuned.json").write_text(json.dumps(tuned, indent=2))
    print(json.dumps(tuned, indent=2))
    return tuned


def load_tuned(args) -> dict:
    path = Path(args.output_dir) / "tuned.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: run the `tune` stage first.")
    tuned = json.loads(path.read_text())
    if tuned["model"] != args.model:
        raise SystemExit(f"tuned.json is for {tuned['model']}, not {args.model}. Use a separate --output-dir per model.")
    return tuned


def main_grid(args) -> list[tuple[str, int | None, int]]:
    """Seed outermost, so an interrupted sweep still leaves complete comparisons."""
    grid = [(loss, size, seed) for seed in args.seeds for size in args.sizes for loss in args.losses]
    index, count = (int(x) for x in args.shard.split("/"))
    if not 0 <= index < count:
        raise SystemExit("--shard must look like 0/3, 1/3 or 2/3")
    return grid[index::count]


def run_main(runner: Runner) -> None:
    tuned = load_tuned(runner.args)
    grid = main_grid(runner.args)
    for i, (loss, size, seed) in enumerate(grid, 1):
        print(f"[{i}/{len(grid)}]", end=" ", flush=True)
        runner(loss, size, seed, tuned["lr"], tuned["lambda"].get(loss, 0.0), "main")


def run_probes(runner: Runner) -> None:
    tuned = load_tuned(runner.args)
    for mode in ("answer_only", "evidence_only"):
        m = runner("bce", 8000, SEEDS[0], tuned["lr"], 0.0, "probes", mode)
        h = m["test"]["headline"]
        print(f"{'claim' if mode == 'answer_only' else 'passage'} only: test AUROC {h['auroc']:.3f}, pairwise accuracy {h['pairwise_accuracy']:.3f}")


STAGES = {"pilot": pilot, "tune": tune, "main": run_main, "probes": run_probes}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--output-dir", default="results/vitaminc")
    p.add_argument("--model", default="bert-base", help="alias or Hugging Face encoder id")
    p.add_argument("--sizes", nargs="*", type=parse_size, default=list(SIZES), help="training pairs, or `all`")
    p.add_argument("--losses", nargs="*", choices=LOSSES, default=list(LOSSES))
    p.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    p.add_argument("--shard", default="0/1", help="run part of the main grid, e.g. 0/3")
    p.add_argument("--batch-pairs", type=int, default=16)
    p.add_argument("--eval-batch-pairs", type=int, default=128)
    p.add_argument("--epochs", type=int, default=None, help="override the per-size schedule (development only)")
    p.add_argument("--limit-eval", type=int, default=None, help="cap dev/test pairs (development only)")
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--cache-dir", default=None)
    args = p.parse_args(argv)
    overlap = set(args.seeds) & set(TUNE_SEEDS)
    if args.stage == "main" and overlap:
        raise SystemExit(f"Seeds {sorted(overlap)} were used for tuning; pick others.")
    STAGES[args.stage](Runner(args))


if __name__ == "__main__":
    main()
