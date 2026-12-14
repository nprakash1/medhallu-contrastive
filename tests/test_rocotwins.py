import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from medhallu import rocotwins as rt
from medhallu.imagecap import load, normalize


def bag(caption):
    return set(rt.words(caption))


@pytest.mark.parametrize("a,b", [
    ("Chest radiograph showing right-sided pleural effusion", "Chest x-ray showing right sided pleural effusions"),
    ("CT scan of the hepatic tumour", "Computed tomography of the liver mass"),
    ("Chest x-ray showing bilateral infiltrates", "Chest X-ray showing bilateral consolidation"),
    ("CT of the kidney with a mass (yellow arrow), day 3", "CT of the kidney with a mass (red arrow), day 29"),
    ("CT of the kidney", "CT of the kidney with a fracture on the left"),  # only one caption names something new
])
def test_captions_that_mean_the_same_are_not_twins(a, b):
    assert rt.difference(bag(a), bag(b)) == []


@pytest.mark.parametrize("a,b,kinds", [
    ("CT of the left kidney", "CT of the right kidney", ["side"]),
    ("Axial CT of the liver", "Coronal MRI of the liver", ["modality", "view"]),
    ("Ultrasound of right brachiocephalic vein with thrombus", "Ultrasound of right subclavian vein with thrombus", ["anatomy"]),
    ("T1-weighted MRI of the brain", "T2 weighted MR image of the brain", ["sequence"]),
    ("Chest x-ray with a fracture", "Chest x-ray with a pneumothorax", ["finding"]),
])
def test_difference_names_the_detail(a, b, kinds):
    assert rt.difference(bag(a), bag(b)) == kinds


def test_clean_removes_only_bracketed_marks():
    assert rt.clean("CT (axial) of the\nliver (red  arrow), with a mass [white arrowheads].") == "CT (axial) of the liver, with a mass."


def test_find_twins_uses_each_image_once_and_prefers_closest():
    captions = ["Axial CT scan of the left kidney", "Axial CT scan of the right kidney", "Axial CT scan of the right kidney stone", "Photo of something else entirely", "Photo of something else here"]
    twins = rt.find_twins([{"image_id": str(i), "caption": c} for i, c in enumerate(captions)])
    assert [(t["a"], t["b"], t["kind"]) for t in twins] == [("0", "1", "side")]


def test_stored_pairs_do_not_share_images_across_cases_or_splits():
    pairs = rt.read_pairs()
    images = [p[v] for p in pairs for v in ("a", "b")]
    assert len(images) == len(set(images))
    for p in pairs:
        assert p["kind"] and float(p["overlap"]) >= rt.MIN_OVERLAP
        from_train = {"_train_" in p[v] for v in ("a", "b")}
        assert from_train == {p["split"] != "test"}


def jpeg(seed):
    pixels = np.random.default_rng(seed).integers(0, 255, (8, 8, 3), np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels).resize((300, 260), Image.NEAREST).save(out, "PNG")
    return out.getvalue()


def test_shards_to_cases(tmp_path):
    """Images and captions stay aligned; repeated images and images of test cases are dropped."""
    seeds = {"t0": 1, "t1": 2, "d0": 3, "d1": 4, "a0": 5, "a1": 6, "b0": 7, "b1": 7, "c0": 1, "c1": 8, "unused": 9}
    table = [{"image_id": i, "image": {"bytes": jpeg(s)}, "caption": f"caption  {i}\n"} for i, s in seeds.items()]
    pq.write_table(pa.Table.from_pylist(table), tmp_path / "x.parquet", row_group_size=2)
    pairs = [{"split": s, "a": a, "b": b, "kind": "side"} for s, a, b in (("test", "t0", "t1"), ("dev", "d0", "d1"), ("train", "a0", "a1"), ("train", "b0", "b1"), ("train", "c0", "c1"))]
    images = rt.read_shard(tmp_path / "x.parquet", set(seeds) - {"unused"})
    assert set(images) == set(seeds) - {"unused"}
    report = rt.build_splits(pairs, images, tmp_path)
    assert report["train"] == {"cases": 1, "same_image_twice": 1, "image_in_test": 1, "kinds": {"side": 1}}
    train = load(tmp_path, "train")
    assert train.captions == [("caption a0", "caption a1")] and train.ids == ["a0|a1"]
    assert (train.images[0, 1] == images["a1"][0]).all()
    assert json.loads((tmp_path / "report.json").read_text()) == report


def test_prepare_reads_every_file_and_reports_missing_images(tmp_path, monkeypatch):
    pairs = [{"split": s, "a": f"{s}a", "b": f"{s}b", "kind": "side"} for s in ("test", "dev", "train")]
    files = {}
    for k, p in enumerate(pairs):
        files[f"{k}.parquet"] = tmp_path / f"{k}.parquet"
        table = [{"image_id": p[v], "image": {"bytes": jpeg(2 * k + i)}, "caption": p[v]} for i, v in enumerate(("a", "b"))]
        pq.write_table(pa.Table.from_pylist(table), files[f"{k}.parquet"])
    monkeypatch.setattr(rt, "read_pairs", lambda: pairs)
    monkeypatch.setattr(rt, "shards", lambda: sorted(files))
    monkeypatch.setattr(rt, "download_shard", lambda name, wanted: rt.read_shard(files[name], wanted))
    rt.main(["prepare", "--root", str(tmp_path / "out")])
    assert load(tmp_path / "out", "dev").captions == [("deva", "devb")]
    monkeypatch.setattr(rt, "shards", lambda: sorted(files)[:2])
    with pytest.raises(SystemExit, match="2 images were not found"):
        rt.prepare(tmp_path / "other", 2)


def test_pairs_exclude_training_captions_that_appear_in_test(monkeypatch):
    monkeypatch.setattr(rt, "DEV_CASES", 0)
    row = lambda i, c: {"image_id": i, "caption": c}  # noqa: E731
    rows = {"train": [row("a", "Axial CT scan of the left kidney"), row("b", "Axial CT scan of the right kidney"), row("c", "Axial CT scan of the LEFT kidney."), row("f", "Axial CT scan of something else")],
            "validation": [row("d", "Axial CT scan of the left kidney")], "test": [row("e", "Axial CT scan of the right kidney stone")]}
    assert normalize(rows["train"][2]["caption"]) == normalize(rows["validation"][0]["caption"])
    assert [p for p in rt.choose_pairs(rows) if p["split"] != "test"] == []
