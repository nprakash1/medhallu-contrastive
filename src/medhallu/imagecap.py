"""Matched image-caption cases: TROHN-Img for training, BiVLC for testing.

Every case holds two images and two captions that differ in one detail:

    version 0: a COCO photo and its human caption
    version 1: an edited caption and an image generated to fit it

Each image is right for one caption and wrong for the other, so a model that
reads only the caption, or looks only at the image, scores at chance.

Prepared cases are stored as `<split>.npy` (uint8, [cases, 2, 224, 224, 3], with
CLIP's resize and center crop already applied) and `<split>.json` (captions).

Example:
    python -m medhallu.imagecap --train 3000 --dev 500
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

TRAIN_REPO, TRAIN_REVISION, TRAIN_SHARDS = "imirandam/TROHN-Img", "bc53e576d281913caedc9bddad35d66bd718d8ab", 16
TEST_REPO, TEST_REVISION, TEST_SHARDS = "imirandam/BiVLC", "618ad54047c6bc3807226ce15de6b5ca027c4255", 2
# BiVLC's photos come from COCO val2017. Training photos are only ever fetched
# from train2017, so the two sets cannot share a photo.
PHOTO_URL = "http://images.cocodataset.org/train2017/{}"
SIZE = 224


@dataclass
class Cases:
    images: np.ndarray  # uint8 [n, 2, SIZE, SIZE, 3]
    captions: list[tuple[str, str]]
    kinds: list[str]
    ids: list[str]

    def __len__(self) -> int:
        return len(self.captions)


def normalize(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(" .")


def to_array(data: bytes) -> np.ndarray:
    """CLIP preprocessing without the normalization: bicubic resize, center crop."""
    image = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = image.size
    size = (SIZE, int(SIZE * h / w)) if w <= h else (int(SIZE * w / h), SIZE)
    image = image.resize(size, Image.BICUBIC)
    left, top = round((size[0] - SIZE) / 2), round((size[1] - SIZE) / 2)
    return np.asarray(image.crop((left, top, left + SIZE, top + SIZE)), dtype=np.uint8)


class DownloadFailed(Exception):
    """A photo that still fails after several tries."""


def fetch_photo(name: str, tries: int = 4) -> bytes | None:
    """A train2017 photo, or None when that split does not contain it."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(PHOTO_URL.format(name), timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            error = e
        except OSError as e:  # timeouts and dropped connections
            error = e
        time.sleep(2**attempt)
    raise DownloadFailed(name) from error


def shard_rows(repo: str, revision: str, pattern: str, count: int):
    from huggingface_hub import hf_hub_download

    for i in range(count):
        path = hf_hub_download(repo, pattern.format(i, count), repo_type="dataset", revision=revision)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            yield from batch.to_pylist()


def save(root: Path, split: str, images: np.ndarray, meta: list[dict]) -> None:
    np.save(root / f"{split}.npy", images)
    (root / f"{split}.json").write_text(json.dumps(meta))  # written last: marks the split complete


def prepare_test(root: Path, workers: int) -> None:
    rows = list(shard_rows(TEST_REPO, TEST_REVISION, "data/test-{:05d}-of-{:05d}.parquet", TEST_SHARDS))
    with ThreadPoolExecutor(workers) as pool:
        images = np.stack(list(pool.map(lambda r: np.stack([to_array(r[k]["bytes"]) for k in ("image", "negative_image")]), rows)))
    meta = [
        {"id": f"bivlc_{i}", "captions": [r["caption"], r["negative_caption"]], "kind": f"{r['type']}-{r['subtype']}"}
        for i, r in enumerate(rows)
    ]
    save(root, "test", images, meta)


def prepare_train(root: Path, n_train: int, n_dev: int, workers: int) -> None:
    """One case per photo: a photo used twice in a batch would be its own wrong answer."""
    test = json.loads((root / "test.json").read_text())
    blocked = {normalize(c) for m in test for c in m["captions"]}
    wanted = n_train + n_dev
    images = np.lib.format.open_memmap(root / "pool.npy", mode="w+", dtype=np.uint8, shape=(wanted, 2, SIZE, SIZE, 3))
    meta, seen, skipped = [], set(), {"caption_in_test": 0, "photo_not_in_train2017": 0, "download_failed": 0}

    def build(row):
        try:
            photo = fetch_photo(row["image_id"])
        except DownloadFailed:
            return "download_failed"
        if photo is None:
            return "photo_not_in_train2017"
        return np.stack([to_array(photo), to_array(row["negative_image"]["bytes"])])

    def flush(rows, pool):
        for row, pair in zip(rows, pool.map(build, rows)):
            if isinstance(pair, str):
                skipped[pair] += 1
            elif len(meta) < wanted:
                images[len(meta)] = pair
                meta.append({"id": row["image_id"], "captions": [row["caption"], row["negative_caption"]], "kind": "trohn"})
        if skipped["download_failed"] > 100:
            raise SystemExit("More than 100 photos failed to download. Check the connection and run this again.")

    with ThreadPoolExecutor(workers) as pool:
        chunk = []
        for row in shard_rows(TRAIN_REPO, TRAIN_REVISION, "data/train-{:05d}-of-{:05d}.parquet", TRAIN_SHARDS):
            if row["image_id"] in seen:
                continue
            seen.add(row["image_id"])
            if normalize(row["caption"]) in blocked or normalize(row["negative_caption"]) in blocked:
                skipped["caption_in_test"] += 1
                continue
            chunk.append(row)
            if len(chunk) == min(256, wanted - len(meta)):
                flush(chunk, pool)
                chunk = []
                print(f"{len(meta)}/{wanted} cases", flush=True)
                if len(meta) == wanted:
                    break
        else:
            raise SystemExit(f"Only {len(meta)} cases available, {wanted} requested.")
    save(root, "dev", images[:n_dev], meta[:n_dev])
    save(root, "train", images[n_dev:], meta[n_dev:])
    (root / "pool.npy").unlink()
    (root / "report.json").write_text(json.dumps({"train": n_train, "dev": n_dev, "test": len(test), "skipped": skipped}, indent=2))


def load(root: str | Path, split: str) -> Cases:
    root = Path(root)
    meta = json.loads((root / f"{split}.json").read_text())
    images = np.load(root / f"{split}.npy", mmap_mode="r")
    if len(images) != len(meta):
        raise ValueError(f"{split}: {len(images)} images but {len(meta)} caption pairs")
    return Cases(images, [tuple(m["captions"]) for m in meta], [m["kind"] for m in meta], [m["id"] for m in meta])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/imagecap")
    p.add_argument("--train", type=int, default=3000, help="training cases (one COCO photo each)")
    p.add_argument("--dev", type=int, default=500)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args(argv)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "test.json").exists():
        prepare_test(root, args.workers)
    if not (root / "train.json").exists():
        prepare_train(root, args.train, args.dev, args.workers)
    print((root / "report.json").read_text())


if __name__ == "__main__":
    main()
