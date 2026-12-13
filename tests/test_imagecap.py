import io
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from medhallu import clip_experiment as ce
from medhallu import imagecap


def sim_for(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(2 * n, 2 * n, generator=g) * 3).requires_grad_()


def test_partner_index_matched_and_mismatched():
    # layout: [case0 v0, case1 v0, case2 v0, case0 v1, case1 v1, case2 v1]
    assert ce.partner_index(3, "matched").tolist() == [3, 4, 5, 0, 1, 2]
    assert ce.partner_index(3, "mismatched").tolist() == [4, 5, 3, 1, 2, 0]


def test_normal_loss_never_uses_the_matched_partner():
    sim = sim_for(4)
    ce.total_loss(sim, "normal", 1.0, torch.tensor(0.0))[0].backward()
    items, partner = torch.arange(8), ce.partner_index(4, "matched")
    assert (sim.grad[items, partner] == 0).all()
    others = torch.ones(8, 8, dtype=torch.bool)
    others[items, partner] = False
    assert (sim.grad[others] != 0).all()


def test_normal_loss_equals_clip_loss_on_batches_without_partners():
    """Masking a partner must equal a batch in which it is absent."""
    sim = sim_for(3).detach()
    partner = ce.partner_index(3, "matched")
    rows = []
    for i in range(6):
        keep = [j for j in range(6) if j != partner[i]]
        target = torch.tensor([keep.index(i)])
        rows.append((F.cross_entropy(sim[i, keep][None], target) + F.cross_entropy(sim[keep, i][None], target)) / 2)
    assert torch.isclose(ce.contrastive_loss(sim), torch.stack(rows).mean())


@pytest.mark.parametrize("loss,pairing", [("matched", "matched"), ("mismatched", "mismatched")])
def test_ranking_term_matches_formula(loss, pairing):
    sim, n = sim_for(4).detach(), 4
    expected = []
    for i, j in enumerate(ce.partner_index(n, pairing).tolist()):
        expected += [F.softplus(sim[i, j] - sim[i, i]), F.softplus(sim[j, i] - sim[i, i])]
    total, _ = ce.total_loss(sim, loss, 2.0, torch.tensor(0.0))
    assert torch.isclose(total, ce.contrastive_loss(sim) + 2 * torch.stack(expected).mean())


def test_bce_term_labels_and_bias():
    n, sim = 2, torch.full((4, 4), 25.0)
    sim[torch.arange(4), torch.arange(4)] = 35.0  # right pairs above the threshold of 30, wrong ones below
    good = ce.total_loss(sim, "bce", 1.0, torch.tensor(-30.0))[0] - ce.contrastive_loss(sim)
    bad = ce.total_loss(sim, "bce", 1.0, torch.tensor(0.0))[0] - ce.contrastive_loss(sim)
    assert good < 0.02 < bad


def test_scores_and_metrics():
    s = np.zeros((4, 2, 2))
    s[0] = [[2, 1], [1, 2]]  # all right
    s[1] = [[2, 1], [3, 4]]  # right captions; photo 1 wins caption 0
    s[2] = [[1, 2], [0, 3]]  # right images; photo 0 prefers caption 1
    s[3] = [[1, 2], [2, 1]]  # all wrong
    m = ce.score_metrics(s)
    assert (m["i2t"], m["t2i"], m["group"]) == (0.5, 0.5, 0.25)
    assert m["pairwise_accuracy"] == pytest.approx((4 + 3 + 3 + 0) / 16)


def test_photo_download_retries_then_gives_up(monkeypatch):
    calls = []

    def broken(url, timeout):
        calls.append(url)
        raise TimeoutError

    monkeypatch.setattr(imagecap.urllib.request, "urlopen", broken)
    monkeypatch.setattr(imagecap.time, "sleep", lambda s: None)
    with pytest.raises(imagecap.DownloadFailed):
        imagecap.fetch_photo("x.jpg")
    assert len(calls) == 4


@pytest.mark.parametrize("blind", ["caption", "image"])
def test_one_sided_scores_are_at_chance(blind):
    r = np.random.default_rng(0).normal(size=(500, 2))
    s = np.broadcast_to(r[:, None, :] if blind == "caption" else r[:, :, None], (500, 2, 2))
    m = ce.score_metrics(s)
    assert m["auroc"] == pytest.approx(0.5) and m["group"] == 0 and (m["i2t"] == 0 and m["t2i"] == 0)


def test_case_scores_orientation():
    image, caption = np.zeros((1, 2, 2)), np.zeros((1, 2, 2))
    image[0, 0], image[0, 1] = [1, 0], [0, 1]
    caption[0, 0], caption[0, 1] = [1, 0], [1, 0]
    assert ce.case_scores(image, caption)[0].tolist() == [[1, 1], [0, 0]]


def png(color, size=(300, 200)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "PNG")
    return buffer.getvalue()


def test_to_array_crops_to_square():
    assert imagecap.to_array(png((255, 0, 0))).shape == (224, 224, 3)
    assert imagecap.to_array(png((255, 0, 0), (200, 500)))[0, 0].tolist() == [255, 0, 0]


def test_prepare_keeps_one_case_per_photo_and_drops_overlap(tmp_path, monkeypatch):
    def rows(repo, *_):
        if repo == imagecap.TEST_REPO:
            for i in range(3):
                yield {"image": {"bytes": png("red")}, "negative_image": {"bytes": png("blue")}, "caption": f"test {i}", "negative_caption": f"edit {i}", "type": "replace", "subtype": "obj"}
        else:
            yield {"image_id": "dup.jpg", "caption": "a", "negative_caption": "b", "negative_image": {"bytes": png("blue")}}
            yield {"image_id": "dup.jpg", "caption": "c", "negative_caption": "d", "negative_image": {"bytes": png("blue")}}
            yield {"image_id": "leak.jpg", "caption": "Test 1.", "negative_caption": "x", "negative_image": {"bytes": png("blue")}}
            yield {"image_id": "val.jpg", "caption": "v", "negative_caption": "w", "negative_image": {"bytes": png("blue")}}
            yield {"image_id": "flaky.jpg", "caption": "f", "negative_caption": "g", "negative_image": {"bytes": png("blue")}}
            for i in range(20):
                yield {"image_id": f"{i}.jpg", "caption": f"p{i}", "negative_caption": f"q{i}", "negative_image": {"bytes": png((0, 0, i))}}

    monkeypatch.setattr(imagecap, "shard_rows", rows)

    def fetch(name):
        if name == "flaky.jpg":
            raise imagecap.DownloadFailed(name)
        return None if name == "val.jpg" else png("red")

    monkeypatch.setattr(imagecap, "fetch_photo", fetch)
    imagecap.main(["--root", str(tmp_path), "--train", "8", "--dev", "2"])
    train, dev, test = (imagecap.load(tmp_path, s) for s in ("train", "dev", "test"))
    assert (len(train), len(dev), len(test)) == (8, 2, 3)
    ids = train.ids + dev.ids
    assert len(set(ids)) == 10 and not {"leak.jpg", "val.jpg", "flaky.jpg"} & set(ids) and ids.count("dup.jpg") == 1
    assert json.loads((tmp_path / "report.json").read_text())["skipped"] == {"caption_in_test": 1, "photo_not_in_train2017": 1, "download_failed": 1}
    for cases in (train, dev):  # images and captions stay aligned
        for k, (caption, _) in enumerate(cases.captions):
            if caption.startswith("p"):
                assert cases.images[k, 1, 0, 0, 2] == int(caption[1:]) and cases.images[k, 0, 0, 0, 0] == 255


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers import AutoTokenizer, CLIPConfig, CLIPModel

    root = tmp_path_factory.mktemp("clip")
    tok = AutoTokenizer.from_pretrained(ce.MODELS["clip-b32"][0], revision=ce.MODELS["clip-b32"][1])
    small = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2}
    text = {**small, "vocab_size": len(tok), "bos_token_id": tok.bos_token_id, "eos_token_id": tok.eos_token_id, "pad_token_id": tok.pad_token_id}
    torch.manual_seed(0)
    CLIPModel(CLIPConfig(text_config=text, vision_config={**small, "image_size": 224, "patch_size": 56}, projection_dim=16)).save_pretrained(root / "model")
    tok.save_pretrained(root / "model")
    colors = {"red": (255, 0, 0), "blue": (0, 0, 255), "green": (0, 255, 0), "white": (255, 255, 255)}
    data = root / "data"
    data.mkdir()
    rng = np.random.default_rng(0)
    for split, n in (("train", 64), ("dev", 16), ("test", 16)):
        names = [list(rng.permutation(list(colors)))[:2] for _ in range(n)]
        images = np.stack([np.stack([np.full((224, 224, 3), colors[c], np.uint8) for c in pair]) for pair in names])
        imagecap.save(data, split, images, [{"id": f"{split}{i}", "captions": [f"a {a} wall", f"a {b} wall"], "kind": ["replace-att", "add-obj"][i % 2]} for i, (a, b) in enumerate(names)])
    return root


def test_stages_run_and_resume(tiny, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ce, "LR_GRID", (1e-3, 3e-3))
    common = ["--data", str(tiny / "data"), "--output-dir", str(tmp_path), "--model", str(tiny / "model"), "--epochs", "2", "--batch-cases", "16", "--device", "cpu"]
    for stage in ("base", "tune"):
        ce.main([stage, *common])
    ce.main(["main", *common, "--seeds", "13", "--precision", "bf16"])  # what Colab GPUs use
    ce.main(["main", *common, "--seeds", "42"])
    runs = sorted((tmp_path / "main").glob("*/metrics.json"))
    assert len(runs) == 8
    m = json.loads(runs[0].read_text())
    assert m["steps"] == 8 and set(m["test_by_kind"]) == {"add", "replace"}
    saved = np.load(runs[0].parent / "scores_test.npz")["scores"]
    assert ce.score_metrics(saved)["group"] == m["test"]["group"]
    capsys.readouterr()
    ce.main(["main", *common, "--seeds", "13", "42"])
    assert capsys.readouterr().out.count("skip") == 8
    ce.main(["report", "--output-dir", str(tmp_path)])
    assert "matched − normal" in (tmp_path / "results.md").read_text()
    with pytest.raises(SystemExit, match="different settings"):
        ce.main(["main", *common, "--seeds", "13", "--lam", "2"])


def test_losses_share_batches(tiny, tmp_path, monkeypatch):
    seen = {}
    data = {s: imagecap.load(tiny / "data", s) for s in ("train", "dev", "test")}
    original = ce.Inputs.batch
    for loss in ce.LOSSES:
        log = seen.setdefault(loss, [])
        monkeypatch.setattr(ce.Inputs, "batch", lambda self, case, version, log=log: (log.append(case.tolist()) if self.n == 64 else None, original(self, case, version))[1])
        ce.train_run(ce.ClipConfig(model=str(tiny / "model"), loss=loss, epochs=1, batch_cases=16), data, tmp_path / loss, torch.device("cpu"), with_test=False)
    assert seen["normal"] and all(v == seen["normal"] for v in seen.values())
