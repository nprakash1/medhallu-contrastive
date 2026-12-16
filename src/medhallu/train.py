"""Fine-tune a BERT-style scorer with L = L_BCE + lambda * L_rank.

lambda=0 is the standard classifier baseline; every other setting (data,
batches, optimizer, schedule, seed) is shared, so runs differ only in the loss.

Example:
    python -m medhallu.train --model pubmedbert --lambda-rank 0.5 --seed 13
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .data import Record, Splits, limit, load_splits
from .encoding import INPUT_MODES, InputEncoder, shuffled_knowledge
from .losses import PAIRINGS, combined_loss
from .metrics import evaluate_predictions, predictions_frame, select_threshold

MODEL_ALIASES = {
    "pubmedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    "bert-base": "google-bert/bert-base-uncased",
}
REVISIONS = {  # exact model versions; other models use their latest version
    "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext": "e1354b7a3a09615f6aba48dfad4b7a613eef7062",
    "google-bert/bert-base-uncased": "86b5e0934494bd15c9632b12f734a8a67f723594",
    "FacebookAI/roberta-base": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
}
# Token ids by model and text, shared by every run in one process (sweeps re-encode the same data).
_TOKEN_CACHE: dict[str, dict[str, list[int]]] = {}
SELECT_METRICS = ("auroc", "macro_f1", "length_matched_macro_f1", "length_matched_auroc")


@dataclass
class TrainConfig:
    model: str = "pubmedbert"
    dataset: str = "medhallu"
    lambda_rank: float = 0.0
    rank_pairing: str = "matched"
    input_mode: str = "full"
    seed: int = 13
    split_seed: int = 0
    dev_size: int = 900
    epochs: int = 3
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    batch_pairs: int = 8
    grad_accum: int = 2
    eval_batch_pairs: int = 32
    max_length: int = 512
    max_question_tokens: int = 64
    max_answer_tokens: int = 160
    eval_every: int = 0
    patience: int = 2
    select_metric: str = "auroc"
    eval_input_modes: list[str] = field(default_factory=lambda: ["no_evidence", "shuffled_evidence"])
    limit_train: int | None = None
    limit_eval: int | None = None
    output_dir: str = "results"
    run_name: str | None = None
    device: str = "auto"
    precision: str = "auto"
    num_workers: int = 0
    save_model: bool = False
    eval_test: bool = True
    compact_predictions: bool = False
    cache_dir: str | None = None

    @property
    def model_id(self) -> str:
        return MODEL_ALIASES.get(self.model, self.model)

    @property
    def model_label(self) -> str:
        return self.model if self.model in MODEL_ALIASES else Path(self.model).name

    def resolved_run_name(self) -> str:
        pairing = "" if self.rank_pairing == "matched" else f"-{self.rank_pairing}"
        return self.run_name or f"{self.model_label}_{self.input_mode}_lam{self.lambda_rank:g}{pairing}_s{self.seed}"


class PairDataset(Dataset):
    """One item per question: encodings of its correct and hallucinated answers."""

    def __init__(self, records: list[Record], encoder: InputEncoder, mode: str, shuffle_seed: int = 0):
        if mode == "shuffled_evidence" and any(r.counter_knowledge for r in records):
            raise ValueError("shuffled_evidence is undefined when the two sides of a pair have different evidence")
        knowledge = shuffled_knowledge(records, shuffle_seed) if mode == "shuffled_evidence" else None
        encode_mode = "full" if mode == "shuffled_evidence" else mode
        self.records = records
        self.items = []
        for r in records:
            evidence = knowledge[r.record_id] if knowledge else r.knowledge
            counter = r.counter_knowledge or evidence
            self.items.append(
                (
                    encoder.encode(r.question, evidence, r.correct, encode_mode),
                    encoder.encode(r.question, counter, r.hallucinated, encode_mode),
                )
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def make_collate(pad_id: int):
    def collate(batch):
        encodings = [pos for pos, _ in batch] + [neg for _, neg in batch]
        width = max(len(e["input_ids"]) for e in encodings)
        input_ids = torch.full((len(encodings), width), pad_id, dtype=torch.long)
        token_type_ids = torch.zeros_like(input_ids)
        attention_mask = torch.zeros_like(input_ids)
        for i, e in enumerate(encodings):
            n = len(e["input_ids"])
            input_ids[i, :n] = torch.tensor(e["input_ids"])
            token_type_ids[i, :n] = torch.tensor(e["token_type_ids"])
            attention_mask[i, :n] = 1
        return {"input_ids": input_ids, "token_type_ids": token_type_ids, "attention_mask": attention_mask}, len(batch)

    return collate


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_for(device: torch.device, precision: str):
    if precision == "auto":
        if device.type != "cuda":
            precision = "fp32"
        else:  # bf16 on Ampere+ (A100, L4); fp16 with loss scaling on older GPUs (T4)
            precision = "bf16" if torch.cuda.get_device_capability(device)[0] >= 8 else "fp16"
    if precision == "fp32":
        return nullcontext, None
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    scaler = torch.amp.GradScaler("cuda") if precision == "fp16" else None
    return (lambda: torch.autocast(device_type=device.type, dtype=dtype)), scaler


def to_model_inputs(model, inputs: dict, device) -> dict:
    """Move a batch to the device; drop segment ids for models without them (RoBERTa, ModernBERT)."""
    if getattr(model.config, "type_vocab_size", 0) < 2:
        inputs = {k: v for k, v in inputs.items() if k != "token_type_ids"}
    return {k: v.to(device) for k, v in inputs.items()}


@torch.no_grad()
def score_pairs(model, loader, device, autocast) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    pos_scores, neg_scores = [], []
    for inputs, n_pairs in loader:
        with autocast():
            scores = model(**to_model_inputs(model, inputs, device)).logits.squeeze(-1).float().cpu()
        pos_scores.append(scores[:n_pairs])
        neg_scores.append(scores[n_pairs:])
    return torch.cat(pos_scores).numpy(), torch.cat(neg_scores).numpy()


def evaluate_split(model, records, encoder, mode, cfg, device, autocast, collate, threshold=None):
    dataset = PairDataset(records, encoder, mode, shuffle_seed=cfg.split_seed)
    loader = DataLoader(dataset, batch_size=cfg.eval_batch_pairs, shuffle=False, collate_fn=collate)
    pos, neg = score_pairs(model, loader, device, autocast)
    df = predictions_frame(records, pos, neg)
    if threshold is None:
        threshold = select_threshold(df["label_hallucinated"].to_numpy(), df["p_hallucinated"].to_numpy())
    return df, evaluate_predictions(df, threshold)


def save_predictions(df, path: Path, compact: bool) -> None:
    """Full CSV, or only ids and scores (large test sets, many runs)."""
    if not compact:
        df.to_csv(path.with_suffix(".csv"), index=False)
        return
    wide = df.pivot(index="record_id", columns="answer_type", values="score")
    np.savez_compressed(
        path.with_suffix(".npz"),
        record_id=wide.index.to_numpy(dtype=str),
        correct=wide["correct"].to_numpy(np.float32),
        hallucinated=wide["hallucinated"].to_numpy(np.float32),
    )


def run(cfg: TrainConfig, splits: Splits | None = None) -> dict:
    if splits is None and cfg.dataset != "medhallu":
        raise ValueError("Pass `splits` for other datasets; see medhallu.experiment for VitaminC.")
    if cfg.rank_pairing not in PAIRINGS:
        raise ValueError(f"rank_pairing must be one of {PAIRINGS}")
    if cfg.input_mode not in INPUT_MODES:
        raise ValueError(f"input_mode must be one of {INPUT_MODES}")
    if cfg.select_metric not in SELECT_METRICS:
        raise ValueError(f"select_metric must be one of {SELECT_METRICS}")
    set_seed(cfg.seed)
    out_dir = Path(cfg.output_dir) / cfg.resolved_run_name()
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = splits or load_splits(cfg.dev_size, cfg.split_seed, cfg.cache_dir)
    train_records = limit(splits.train, cfg.limit_train, cfg.split_seed)
    dev_records = limit(splits.dev, cfg.limit_eval, cfg.split_seed)
    test_records = limit(splits.test, cfg.limit_eval, cfg.split_seed)
    (out_dir / "split_report.json").write_text(json.dumps(splits.report, indent=2))

    device = resolve_device(cfg.device)
    autocast, scaler = autocast_for(device, cfg.precision)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, revision=REVISIONS.get(cfg.model_id), cache_dir=cfg.cache_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_id, num_labels=1, revision=REVISIONS.get(cfg.model_id), cache_dir=cfg.cache_dir)
    model.to(device)
    cache = _TOKEN_CACHE.setdefault(cfg.model_id, {})
    encoder = InputEncoder(tokenizer, cfg.max_length, cfg.max_question_tokens, cfg.max_answer_tokens, cache)
    collate = make_collate(tokenizer.pad_token_id)

    train_set = PairDataset(train_records, encoder, cfg.input_mode, shuffle_seed=cfg.split_seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_pairs,
        shuffle=True,
        generator=generator,
        collate_fn=collate,
        num_workers=cfg.num_workers,
        persistent_workers=cfg.num_workers > 0,
    )

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr)
    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum)
    total_steps = steps_per_epoch * cfg.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total_steps), total_steps)

    history_path = out_dir / "history.jsonl"
    history_path.write_text("")
    best = {"metric": -math.inf, "state": None, "step": 0, "epoch": 0}
    evals_without_improvement = 0
    global_step = 0
    stop = False
    start = time.time()

    def dev_eval(epoch: int) -> None:
        nonlocal evals_without_improvement, stop
        _, report = evaluate_split(model, dev_records, encoder, cfg.input_mode, cfg, device, autocast, collate)
        metric = report["headline"][cfg.select_metric]
        entry = {"type": "dev", "epoch": epoch, "step": global_step, "elapsed_s": round(time.time() - start, 1), **report["headline"]}
        with history_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"[dev] epoch={epoch} step={global_step} {cfg.select_metric}={metric:.4f} macro_f1={report['overall']['macro_f1']:.4f}", flush=True)
        if metric > best["metric"]:
            best.update(metric=metric, step=global_step, epoch=epoch, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            evals_without_improvement = 0
        else:
            evals_without_improvement += 1
            stop = evals_without_improvement >= cfg.patience
        model.train()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = {"loss": 0.0, "bce": 0.0, "rank": 0.0, "n": 0}
        for i, (inputs, n_pairs) in enumerate(train_loader):
            with autocast():
                scores = model(**to_model_inputs(model, inputs, device)).logits.squeeze(-1)
            loss, parts = combined_loss(scores.float(), n_pairs, cfg.lambda_rank, cfg.rank_pairing)
            loss = loss / cfg.grad_accum
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            for k in ("loss", "bce", "rank"):
                running[k] += parts[k]
            running["n"] += 1

            if (i + 1) % cfg.grad_accum == 0 or i + 1 == len(train_loader):
                if scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 50 == 0:
                    avg = {k: running[k] / running["n"] for k in ("loss", "bce", "rank")}
                    with history_path.open("a") as f:
                        f.write(json.dumps({"type": "train", "epoch": epoch, "step": global_step, **avg}) + "\n")
                    print(f"[train] epoch={epoch} step={global_step}/{total_steps} " + " ".join(f"{k}={v:.4f}" for k, v in avg.items()), flush=True)
                    running = {"loss": 0.0, "bce": 0.0, "rank": 0.0, "n": 0}
                if cfg.eval_every and global_step % cfg.eval_every == 0:
                    dev_eval(epoch)
                    if stop:
                        break
        if not cfg.eval_every:
            dev_eval(epoch)
        if stop:
            print(f"Early stopping after epoch {epoch}.", flush=True)
            break

    model.load_state_dict(best["state"])
    if cfg.save_model:
        model.save_pretrained(out_dir / "best_model")
        tokenizer.save_pretrained(out_dir / "best_model")

    dev_df, dev_report = evaluate_split(model, dev_records, encoder, cfg.input_mode, cfg, device, autocast, collate)
    threshold = dev_report["threshold"]
    save_predictions(dev_df, out_dir / "predictions_dev", cfg.compact_predictions)

    # Tuning runs set eval_test=False, so no choice can be made by looking at test.
    test_report, extra_reports = None, {}
    if cfg.eval_test:
        test_df, test_report = evaluate_split(model, test_records, encoder, cfg.input_mode, cfg, device, autocast, collate, threshold)
        save_predictions(test_df, out_dir / "predictions_test", cfg.compact_predictions)
        for name, records in splits.extra_tests.items():
            records = limit(records, cfg.limit_eval, cfg.split_seed)
            extra_df, extra_reports[name] = evaluate_split(model, records, encoder, cfg.input_mode, cfg, device, autocast, collate, threshold)
            save_predictions(extra_df, out_dir / f"predictions_test_{name}", cfg.compact_predictions)

    ablations = {}
    if cfg.input_mode == "full" and cfg.eval_test:
        for mode in cfg.eval_input_modes:
            abl_df, ablations[mode] = evaluate_split(model, test_records, encoder, mode, cfg, device, autocast, collate, threshold)
            abl_df.to_csv(out_dir / f"predictions_test_{mode}.csv", index=False)

    metrics = {
        "config": {**asdict(cfg), "model_id": cfg.model_id, "model_label": cfg.model_label, "run_name": cfg.resolved_run_name()},
        "best": {"select_metric": cfg.select_metric, "value": best["metric"], "step": best["step"], "epoch": best["epoch"]},
        "n": {"train": len(train_records), "dev": len(dev_records), "test": len(test_records)},
        "device": str(device),
        "train_seconds": round(time.time() - start, 1),
        "dev": dev_report,
        "test": test_report,
        "extra_tests": extra_reports,
        "test_evidence_ablations": ablations,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    split_name, h = ("test", test_report["headline"]) if test_report else ("dev", dev_report["headline"])
    print(
        f"[{split_name}] {cfg.resolved_run_name()} macro_f1={h['macro_f1']:.4f} halluc_f1={h['hallucination_f1']:.4f} "
        f"auroc={h['auroc']:.4f} pair_acc={h['pairwise_accuracy']:.4f} hard_halluc_f1={h['hard_hallucination_f1']:.4f}",
        flush=True,
    )
    return metrics


def parse_args(argv=None) -> TrainConfig:
    defaults = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=defaults.model, help=f"alias ({', '.join(MODEL_ALIASES)}) or HF id/path")
    p.add_argument("--lambda-rank", type=float, default=defaults.lambda_rank)
    p.add_argument("--rank-pairing", choices=PAIRINGS, default=defaults.rank_pairing)
    p.add_argument("--input-mode", choices=INPUT_MODES, default=defaults.input_mode)
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--split-seed", type=int, default=defaults.split_seed)
    p.add_argument("--dev-size", type=int, default=defaults.dev_size)
    p.add_argument("--epochs", type=int, default=defaults.epochs)
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    p.add_argument("--warmup-ratio", type=float, default=defaults.warmup_ratio)
    p.add_argument("--batch-pairs", type=int, default=defaults.batch_pairs, help="questions per step (2x answers)")
    p.add_argument("--grad-accum", type=int, default=defaults.grad_accum)
    p.add_argument("--eval-batch-pairs", type=int, default=defaults.eval_batch_pairs)
    p.add_argument("--max-length", type=int, default=defaults.max_length)
    p.add_argument("--max-question-tokens", type=int, default=defaults.max_question_tokens)
    p.add_argument("--max-answer-tokens", type=int, default=defaults.max_answer_tokens)
    p.add_argument("--eval-every", type=int, default=defaults.eval_every, help="optimizer steps; 0 = once per epoch")
    p.add_argument("--patience", type=int, default=defaults.patience)
    p.add_argument("--select-metric", choices=SELECT_METRICS, default=defaults.select_metric)
    p.add_argument("--eval-input-modes", nargs="*", default=defaults.eval_input_modes, choices=[m for m in INPUT_MODES if m != "full"])
    p.add_argument("--limit-train", type=int, default=None)
    p.add_argument("--limit-eval", type=int, default=None)
    p.add_argument("--output-dir", default=defaults.output_dir)
    p.add_argument("--run-name", default=None)
    p.add_argument("--device", default=defaults.device)
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default=defaults.precision)
    p.add_argument("--num-workers", type=int, default=defaults.num_workers)
    p.add_argument("--save-model", action="store_true")
    p.add_argument("--cache-dir", default=None)
    args = p.parse_args(argv)
    return TrainConfig(**{k.replace("-", "_"): v for k, v in vars(args).items()})


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
