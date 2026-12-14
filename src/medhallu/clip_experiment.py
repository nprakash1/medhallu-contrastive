"""Does comparing matched image-caption pairs help CLIP reject wrong captions?

The image version of the VitaminC experiment. Every loss sees the same cases in
the same batches; only the added term differs:

    normal      CLIP's contrastive loss against unrelated cases. The matched
                partner is left out, as it would be in ordinary random batches.
    matched     normal + ranking between the two versions of the same case
    mismatched  normal + the same ranking between two different cases (control)
    bce         normal + a yes/no loss on the same matched pairs

`bce` separates the effect of seeing matched pairs from the effect of ranking them.

Example:
    python -m medhallu.clip_experiment base     # untrained model on the test set
    python -m medhallu.clip_experiment tune     # learning rate, chosen on `normal`
    python -m medhallu.clip_experiment main
    python -m medhallu.clip_experiment report
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, CLIPModel, get_cosine_schedule_with_warmup

from .imagecap import Cases, load
from .report import t_interval
from .train import autocast_for, resolve_device, set_seed

LOSSES = ("normal", "matched", "mismatched", "bce")
MODELS = {  # alias: (Hugging Face id, revision)
    "clip-b32": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"),
    "clip-b16": ("openai/clip-vit-base-patch16", "57c216476eefef5ab752ec549e440a49ae4ae5f3"),
    "laion-b32": ("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", "1a25a446712ba5ee05982a381eed697ef9b435cf"),
    "biomedclip": ("microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", "9f341de24bfb00180f1b847274256e9b65a3a32e"),
}
SEEDS = (13, 42, 87, 101, 202)
TUNE_SEED = 0  # never reused in the main stage
LR_GRID = (1e-6, 3e-6, 1e-5, 3e-5)
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
MAX_SCALE = math.log(100)
METRICS = {"group": "all four right", "t2i": "right image", "i2t": "right caption", "pairwise_accuracy": "pairwise acc.", "auroc": "AUROC", "retrieval": "dev retrieval"}
COMPARISONS = [("matched", "normal"), ("mismatched", "normal"), ("bce", "normal"), ("matched", "mismatched"), ("matched", "bce")]


@dataclass
class ClipConfig:
    model: str = "clip-b32"
    loss: str = "normal"
    lam: float = 1.0
    seed: int = 13
    size: int | None = None  # training cases; None = all prepared
    lr: float = 1e-5
    epochs: int = 5
    batch_cases: int = 64
    weight_decay: float = 0.1
    warmup_ratio: float = 0.1
    evals_per_run: int = 10


# --- losses ------------------------------------------------------------------


def partner_index(n: int, pairing: str, device=None) -> torch.Tensor:
    """For each of 2n items, the other version: of its own case, or of the next one."""
    case, version = torch.arange(n, device=device).repeat(2), torch.arange(2, device=device).repeat_interleave(n)
    if pairing == "mismatched":
        case = (case + 1) % n
    return case + n * (1 - version)


def contrastive_loss(sim: torch.Tensor) -> torch.Tensor:
    """CLIP's loss over a batch laid out as [n originals, n edits], matched partners removed."""
    n = len(sim) // 2
    items = torch.arange(2 * n, device=sim.device)
    mask = torch.zeros_like(sim, dtype=torch.bool)
    mask[items, partner_index(n, "matched", sim.device)] = True
    sim = sim.masked_fill(mask, float("-inf"))
    return (F.cross_entropy(sim, items) + F.cross_entropy(sim.T, items)) / 2


def total_loss(sim: torch.Tensor, loss: str, lam: float, bias: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """sim[i, t] is the scaled similarity of image i and caption t."""
    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}")
    base = contrastive_loss(sim)
    if loss == "normal":
        return base, {"contrastive": base.item()}
    n = len(sim) // 2
    items, right = torch.arange(2 * n, device=sim.device), sim.diagonal()
    other = partner_index(n, "mismatched" if loss == "mismatched" else "matched", sim.device)
    wrong_caption, wrong_image = sim[items, other], sim[other, items]
    if loss == "bce":
        scores = torch.cat([right, right, wrong_caption, wrong_image]) + bias
        labels = torch.cat([torch.ones_like(right).repeat(2), torch.zeros_like(right).repeat(2)])
        extra = F.binary_cross_entropy_with_logits(scores, labels)
    else:
        extra = (F.softplus(wrong_caption - right).mean() + F.softplus(wrong_image - right).mean()) / 2
    return base + lam * extra, {"contrastive": base.item(), "extra": extra.item()}


# --- scoring -----------------------------------------------------------------


class Inputs:
    """Images and token ids of a split, flattened to [case * 2 + version]."""

    def __init__(self, cases: Cases, tokenizer, device):
        self.images, self.n, self.device = cases.images, len(cases), device
        enc = tokenizer([c for pair in cases.captions for c in pair], padding="max_length", truncation=True, max_length=min(tokenizer.model_max_length, 256), return_tensors="pt")
        self.ids, self.mask = enc["input_ids"], enc["attention_mask"]
        self.mean, self.std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))

    def batch(self, case: np.ndarray, version: np.ndarray) -> tuple[torch.Tensor, dict]:
        pixels = torch.from_numpy(self.images[case, version]).to(self.device).permute(0, 3, 1, 2).float() / 255
        row = torch.from_numpy(case * 2 + version)
        mask = self.mask[row]
        width = int(mask.sum(1).max())
        text = {"input_ids": self.ids[row, :width].to(self.device), "attention_mask": mask[:, :width].to(self.device)}
        return (pixels - self.mean) / self.std, text


def features(output) -> torch.Tensor:
    """Transformers 5 wraps projected features in an output object; version 4 returns the tensor."""
    return output if isinstance(output, torch.Tensor) else output.pooler_output


def embed(model, pixels, text) -> tuple[torch.Tensor, torch.Tensor]:
    image = features(model.get_image_features(pixel_values=pixels))
    caption = features(model.get_text_features(**text))
    return F.normalize(image.float(), dim=-1), F.normalize(caption.float(), dim=-1)


@torch.no_grad()
def embed_split(model, inputs: Inputs, autocast, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    case, version = np.repeat(np.arange(inputs.n), 2), np.tile([0, 1], inputs.n)
    out = []
    for i in range(0, len(case), batch):
        with autocast():
            image, caption = embed(model, *inputs.batch(case[i : i + batch], version[i : i + batch]))
        out.append((image.cpu().numpy(), caption.cpu().numpy()))
    return tuple(np.concatenate(x).reshape(inputs.n, 2, -1) for x in zip(*out))


def case_scores(image: np.ndarray, caption: np.ndarray) -> np.ndarray:
    """[cases, 2, 2]: entry (c, i, t) scores image i against caption t; i == t is right."""
    return np.einsum("cid,ctd->cit", image, caption)


def case_group(s: np.ndarray) -> np.ndarray:
    """For each case: are all four choices right?"""
    return (s[:, 0, 0] > s[:, 0, 1]) & (s[:, 1, 1] > s[:, 1, 0]) & (s[:, 0, 0] > s[:, 1, 0]) & (s[:, 1, 1] > s[:, 0, 1])


def score_metrics(s: np.ndarray) -> dict[str, float]:
    right_caption = np.stack([s[:, 0, 0] > s[:, 0, 1], s[:, 1, 1] > s[:, 1, 0]], 1)
    right_image = np.stack([s[:, 0, 0] > s[:, 1, 0], s[:, 1, 1] > s[:, 0, 1]], 1)
    i2t, t2i = right_caption.all(1), right_image.all(1)
    labels = np.broadcast_to(np.eye(2), s.shape)
    return {
        "n_cases": len(s), "i2t": float(i2t.mean()), "t2i": float(t2i.mean()), "group": float((i2t & t2i).mean()),
        "pairwise_accuracy": float(np.concatenate([right_caption, right_image]).mean()), "auroc": float(roc_auc_score(labels.ravel(), s.ravel())),
    }


def retrieval(image: np.ndarray, caption: np.ndarray) -> float:
    """Ordinary CLIP ability: find the right caption for a photo among all others, and back."""
    sim, items = image[:, 0] @ caption[:, 0].T, np.arange(len(image))
    return float(((sim.argmax(1) == items).mean() + (sim.argmax(0) == items).mean()) / 2)


def evaluate(model, inputs: Inputs, autocast) -> tuple[dict, np.ndarray]:
    image, caption = embed_split(model, inputs, autocast)
    scores = case_scores(image, caption)
    return {**score_metrics(scores), "retrieval": retrieval(image, caption)}, scores


# --- training ----------------------------------------------------------------


class OpenClip(torch.nn.Module):
    """Gives an open_clip model the two methods of CLIPModel that are used here."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    @property
    def logit_scale(self):
        return self.model.logit_scale

    def get_image_features(self, pixel_values):
        return self.model.encode_image(pixel_values)

    def get_text_features(self, input_ids, attention_mask):
        return self.model.encode_text(input_ids)  # open_clip builds the same mask from the padding ids


def load_biomedclip(device):
    """BiomedCLIP is published for open_clip only (pip install open_clip_torch)."""
    import open_clip
    from huggingface_hub import snapshot_download

    hf_id, revision = MODELS["biomedclip"]
    folder = snapshot_download(hf_id, revision=revision, allow_patterns=["open_clip*", "token*", "vocab.txt", "special_tokens_map.json"])
    model, tokenizer = open_clip.create_model(f"local-dir:{folder}"), AutoTokenizer.from_pretrained(folder)
    tokenizer.model_max_length = 256
    return OpenClip(model.float()).to(device), tokenizer


def load_model(name: str, device):
    if name == "biomedclip":
        return load_biomedclip(device)
    hf_id, revision = MODELS.get(name, (name, None))
    return CLIPModel.from_pretrained(hf_id, revision=revision, dtype=torch.float32).to(device), AutoTokenizer.from_pretrained(hf_id, revision=revision)


def optimizer_for(model, bias, cfg: ClipConfig):
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    plain = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": plain, "weight_decay": 0.0}, {"params": [bias], "weight_decay": 0.0, "lr": 1e-2}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.98), eps=1e-6)


def train_run(cfg: ClipConfig, data: dict[str, Cases], out: Path, device, precision: str = "auto", with_test: bool = True) -> dict:
    set_seed(cfg.seed)
    model, tokenizer = load_model(cfg.model, device)
    autocast, scaler = autocast_for(device, precision)
    if scaler is not None:
        raise SystemExit("Use fp32 or bf16: these short runs do not support loss scaling.")
    inputs = {k: Inputs(v, tokenizer, device) for k, v in data.items()}
    rng = np.random.default_rng(cfg.seed)
    pool = rng.permutation(inputs["train"].n)[: cfg.size]  # same seed, same cases and batches for every loss
    per_epoch = len(pool) // cfg.batch_cases
    total = per_epoch * cfg.epochs
    if total == 0:
        raise SystemExit(f"{len(pool)} cases do not fill one batch of {cfg.batch_cases}.")
    eval_steps = {round(total * (i + 1) / cfg.evals_per_run) for i in range(cfg.evals_per_run)} - {0}

    dev, scores = evaluate(model, inputs["dev"], autocast)
    # Start the yes/no threshold midway between right and wrong pairs, so `bce` is not spent learning it.
    bias = torch.nn.Parameter(torch.tensor(-float(scores.mean()) * model.logit_scale.exp().item(), device=device))
    optimizer = optimizer_for(model, bias, cfg)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total), total)
    history, best, start, step = [{"step": 0, **dev}], {"group": -1.0}, time.time(), 0
    for _ in range(cfg.epochs):
        order = rng.permutation(pool)
        for b in range(per_epoch):
            case = order[b * cfg.batch_cases : (b + 1) * cfg.batch_cases]
            model.train()
            with autocast():
                image, caption = embed(model, *inputs["train"].batch(np.tile(case, 2), np.repeat([0, 1], len(case))))
            loss, parts = total_loss(model.logit_scale.exp() * image @ caption.T, cfg.loss, cfg.lam, bias)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss became {loss.item()} at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                model.logit_scale.clamp_(0, MAX_SCALE)
            step += 1
            if step in eval_steps:
                dev, _ = evaluate(model, inputs["dev"], autocast)
                history.append({"step": step, **parts, **dev})
                print(f"  step {step}/{total} " + " ".join(f"{k}={v:.3f}" for k, v in parts.items()) + f" dev group={dev['group']:.3f}", flush=True)
                if dev["group"] > best["group"]:
                    best = {"group": dev["group"], "step": step, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    train_seconds = time.time() - start

    out.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(best["state"])
    result = {"config": asdict(cfg), "steps": total, "n_train": len(pool), "best_step": best["step"], "train_seconds": train_seconds, "device": device.type}
    result["dev"], _ = evaluate(model, inputs["dev"], autocast)
    if with_test:
        result["test"], result["test_by_kind"] = test_report(model, inputs["test"], data["test"], autocast, out)
    (out / "history.json").write_text(json.dumps(history))
    (out / "metrics.json").write_text(json.dumps(result, indent=2))  # written last: marks the run complete
    return result


def test_report(model, inputs, cases: Cases, autocast, out: Path) -> tuple[dict, dict]:
    overall, scores = evaluate(model, inputs, autocast)
    overall.pop("retrieval")  # BiVLC repeats photos, so ordinary retrieval is not defined on it
    np.savez_compressed(out / "scores_test.npz", scores=scores.astype(np.float32))
    kinds = [k.split("-")[0].split("+") for k in cases.kinds]  # a case can differ in several details
    return overall, {k: score_metrics(scores[np.array([k in c for c in kinds])]) for k in sorted({k for c in kinds for k in c})}


# --- stages ------------------------------------------------------------------


def run_once(args, data, device, loss: str, seed: int, lr: float, stage: str) -> dict:
    cfg = ClipConfig(model=args.model, loss=loss, lam=args.lam, seed=seed, size=args.size, lr=lr, epochs=args.epochs, batch_cases=args.batch_cases)
    detail = f"_lr{lr:g}" if stage == "tune" else ""
    out = Path(args.output_dir) / stage / f"{Path(args.model).name}_{loss}{detail}_s{seed}"
    if (out / "metrics.json").exists():
        done = json.loads((out / "metrics.json").read_text())
        if done["config"] != asdict(cfg):
            raise SystemExit(f"{out} was trained with different settings. Use a new --output-dir.")
        print(f"skip {out.name}", flush=True)
        return done
    print(f"=== {out.name}", flush=True)
    return train_run(cfg, data, out, device, args.precision, with_test=stage == "main")


def base(args, data, device) -> None:
    model, tokenizer = load_model(args.model, device)
    autocast, _ = autocast_for(device, args.precision)
    out = Path(args.output_dir) / "base" / Path(args.model).name
    out.mkdir(parents=True, exist_ok=True)
    result = {"dev": evaluate(model, Inputs(data["dev"], tokenizer, device), autocast)[0]}
    result["test"], result["test_by_kind"] = test_report(model, Inputs(data["test"], tokenizer, device), data["test"], autocast, out)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["test"], indent=2))


def tune(args, data, device) -> None:
    """The learning rate is chosen on `normal`, so any advantage goes to the baseline."""
    scores = {lr: run_once(args, data, device, "normal", TUNE_SEED, lr, "tune")["dev"]["group"] for lr in LR_GRID}
    tuned = {"model": args.model, "lr": max(scores, key=scores.get), "dev_group": {f"{k:g}": v for k, v in scores.items()}}
    (Path(args.output_dir) / f"tuned_{Path(args.model).name}.json").write_text(json.dumps(tuned, indent=2))
    print(json.dumps(tuned, indent=2))


def main_stage(args, data, device) -> None:
    path = Path(args.output_dir) / f"tuned_{Path(args.model).name}.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: run the `tune` stage first.")
    lr = json.loads(path.read_text())["lr"]
    grid = [(loss, seed) for seed in args.seeds for loss in args.losses]  # seed outermost: partial sweeps stay comparable
    index, count = (int(x) for x in args.shard.split("/"))
    for loss, seed in grid[index::count]:
        run_once(args, data, device, loss, seed, lr, "main")


def case_interval(root: Path, model: str, a: str, b: str, seeds, draws: int = 10000) -> tuple[float, float]:
    """95% bootstrap interval over test cases for `group`, averaging each case over seeds first."""

    def right(loss):
        runs = [np.load(root / "main" / f"{Path(model).name}_{loss}_s{s}" / "scores_test.npz")["scores"] for s in seeds]
        return np.mean([case_group(x) for x in runs], axis=0)

    d, rng = right(a) - right(b), np.random.default_rng(0)
    means = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(draws)]
    return tuple(np.percentile(means, [2.5, 97.5]))


def report(args) -> None:
    root, rows, lines = Path(args.output_dir), [], ["# Image-caption results", ""]
    for path in sorted(root.glob("main/*/metrics.json")):
        m = json.loads(path.read_text())
        rows.append({"model": m["config"]["model"], "loss": m["config"]["loss"], "seed": m["config"]["seed"], **m["test"], "retrieval": m["dev"]["retrieval"], "by_kind": m["test_by_kind"]})
    runs = pd.DataFrame(rows)
    runs.drop(columns="by_kind").to_csv(root / "runs.csv", index=False)
    names = {"normal": "normal", "matched": "normal + matched ranking", "mismatched": "normal + mismatched ranking", "bce": "normal + yes/no on matched pairs"}
    lines += [f"{runs['n_cases'].iloc[0]} test cases, mean ± SD over seeds. Primary metric: all four right (chance 0.167).", ""]
    lines += ["| model | training | seeds | " + " | ".join(METRICS.values()) + " |", "|---" * (3 + len(METRICS)) + "|"]
    for model, g in runs.groupby("model"):
        before = root / "base" / Path(model).name / "metrics.json"
        if before.exists():
            b = json.loads(before.read_text())
            b = {**b["test"], "retrieval": b["dev"]["retrieval"]}
            lines.append(f"| {model} | none | | " + " | ".join(f"{b[k]:.3f}" for k in METRICS) + " |")
        for loss in LOSSES:
            r = g[g["loss"] == loss]
            if len(r):
                lines.append(f"| {model} | {names[loss]} | {len(r)} | " + " | ".join(f"{r[k].mean():.3f}" + (f" ± {r[k].std(ddof=1):.3f}" if len(r) > 1 else "") for k in METRICS) + " |")
    lines += ["", "Differences between runs with the same seed, with 95% CIs across seeds. The last column", "instead resamples the test cases, which matters most when the test set is small.", "", "| model | comparison | metric | seeds | difference | 95% CI | 95% CI over test cases |", "|---|---|---|---|---|---|---|"]
    for model, g in runs.groupby("model"):
        for a, b in COMPARISONS:
            for k in METRICS:
                wide = g.pivot(index="seed", columns="loss", values=k)
                if not {a, b} <= set(wide):
                    continue
                paired = (wide[a] - wide[b]).dropna()
                d = paired.to_numpy()
                if len(d):
                    mean, lo, hi = t_interval(d)
                    cases = "[{:+.3f}, {:+.3f}]".format(*case_interval(root, model, a, b, paired.index)) if k == "group" else ""
                    lines.append(f"| {model} | {a} − {b} | {METRICS[k]} | {len(d)} | {mean:+.3f} | " + ("n/a" if np.isnan(lo) else f"[{lo:+.3f}, {hi:+.3f}]") + f" | {cases} |")
    lines += ["", "All four right by type of detail, mean over seeds.", "", "| model | detail | cases | none | " + " | ".join(LOSSES) + " |", "|---" * (4 + len(LOSSES)) + "|"]
    for model, g in runs.groupby("model"):
        before = root / "base" / Path(model).name / "metrics.json"
        none = json.loads(before.read_text())["test_by_kind"] if before.exists() else {}
        for kind, first in g["by_kind"].iloc[0].items():
            cells = [f"{none[kind]['group']:.3f}" if kind in none else ""]
            cells += [f"{np.mean([m[kind]['group'] for m in g[g['loss'] == x]['by_kind']]):.3f}" if (g["loss"] == x).any() else "" for x in LOSSES]
            lines.append(f"| {model} | {kind} | {first['n_cases']} | " + " | ".join(cells) + " |")
    (root / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("base", "tune", "main", "report"))
    p.add_argument("--data", default="data/imagecap")
    p.add_argument("--output-dir", default="results/imagecap")
    p.add_argument("--model", default="clip-b32", help=f"{', '.join(MODELS)}, or a Hugging Face CLIP id")
    p.add_argument("--losses", nargs="*", choices=LOSSES, default=list(LOSSES))
    p.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    p.add_argument("--size", type=int, default=None, help="training cases per run (default: all prepared)")
    p.add_argument("--lam", type=float, default=1.0, help="weight of the added term")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-cases", type=int, default=64)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
    args = p.parse_args(argv)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if args.stage == "report":
        return report(args)
    device = resolve_device(args.device)
    data = {split: load(args.data, split) for split in ("train", "dev", "test")}
    {"base": base, "tune": tune, "main": main_stage}[args.stage](args, data, device)


if __name__ == "__main__":
    main()
