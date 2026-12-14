"""Matched radiology cases from ROCOv2: the medical version of imagecap.py.

Every case holds two real images whose captions are worded alike but differ in a
medical detail of the same type (left/right, CT/MRI, liver/kidney, ...):

    A: Ultrasound of right brachiocephalic vein with thrombus
    B: Ultrasound of right subclavian vein with thrombus

Nothing is generated or edited. The choice of pairs uses captions only, never a
model's scores, and is stored in `roco_twins.csv` so that every run uses the same
cases. Cases are saved in the same format as imagecap.py, so clip_experiment.py
trains on them unchanged.

Example:
    python -m medhallu.rocotwins prepare --root data/rocotwins   # downloads 18.6 GB, keeps about 1.4 GB
    python -m medhallu.rocotwins pairs                           # rebuild roco_twins.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .imagecap import normalize, save, to_array

REPO, REVISION = "eltorio/ROCOv2-radiology", "80ffeef4eb8d34d27cb5c2815305f1d8aee8a83c"
PAIRS = Path(__file__).with_name("roco_twins.csv")
MIN_OVERLAP = 0.4  # share of words two captions must have in common
MAX_DETAILS = 3  # medical words that only one caption of a pair has
MIN_WORDS, MAX_WORDS = 4, 45
DEV_CASES = 400
SAME_IMAGE = 0.99  # correlation of two 32x32 grayscale thumbnails

# --- reading a caption ---------------------------------------------------------

# Different names for one thing must not count as a difference between captions.
PHRASES = [
    (r"\b(contrast[- ]enhanced |multi[- ]?detector |cone[- ]beam )?(computed|computerized|computerised|computer|computed axial) tomograph(y|ic)( scan)?\b", "ct"),
    (r"\b(cect|hrct|ncct|mdct|cbct)\b", "ct"),
    (r"\bpositron emission( tomography)?\b", "pet"),
    (r"\bmagnetic resonance( imaging| image)?\b|\bmr\b", "mri"),
    (r"\bx[- ]?rays?\b|\bradiograph(s|y|ic)?\b|\bcxr\b|\bplain films?\b|\broentgenogram\b", "xray"),
    (r"\b(ultrasonograph(y|ic)|ultrasonogram|sonograph(y|ic)|sonogram|usg|ultrasounds)\b", "ultrasound"),
    (r"\b(trans(thoracic|esophageal|oesophageal) )?echocardiogra(phy|m|ms|phic)\b|\becho\b", "echo"),
    (r"\bangiogra(m|ms|phic|phy)\b", "angiography"),
    (r"\bleft[- ]sided\b", "left"),
    (r"\bright[- ]sided\b", "right"),
    (r"\bboth\b|\bbilaterally\b", "bilateral"),
    (r"\bpre[- ]?operative(ly)?\b|\bbefore (surgery|operation)\b", "preoperative"),
    (r"\bpost[- ]?operative(ly)?\b|\bafter (surgery|operation)\b", "postoperative"),
    (r"\bt1([- ]?w(eighted)?|wi)?\b", "t1"),
    (r"\bt2([- ]?w(eighted)?|wi)?\b", "t2"),
    (r"\bdiffusion[- ]weighted( imaging)?\b", "dwi"),
    (r"\bground[- ]glass\b", "groundglass"),
    (r"\blymph nodes?\b", "lymphadenopathy"),
]
SAME = {
    "axial": "transverse transaxial", "anteroposterior": "ap frontal", "upper": "superior", "lower": "inferior", "middle": "mid",
    "liver": "hepatic", "kidney": "renal kidneys", "lung": "pulmonary lungs", "heart": "cardiac", "brain": "cerebral intracranial",
    "stomach": "gastric", "spleen": "splenic", "pancreas": "pancreatic", "chest": "thoracic thorax", "abdomen": "abdominal", "pelvis": "pelvic",
    "uterus": "uterine", "ovary": "ovarian ovaries", "breast": "mammary", "colon": "colonic", "intestine": "intestinal bowel",
    "spine": "spinal vertebral vertebra vertebrae", "neck": "cervical", "prostate": "prostatic", "esophagus": "oesophagus esophageal oesophageal",
    "duodenum": "duodenal", "mandible": "mandibular", "maxilla": "maxillary", "femur": "femoral", "tibia": "tibial", "humerus": "humeral",
    "aorta": "aortic", "atrium": "atrial", "ventricle": "ventricular", "pleura": "pleural", "pericardium": "pericardial",
    "mediastinum": "mediastinal", "trachea": "tracheal", "ureter": "ureteral ureteric", "testis": "testicular testes scrotal",
    "mass": "masses tumor tumour tumors tumours neoplasm nodule nodules nodular", "cyst": "cysts cystic", "effusion": "effusions",
    "fracture": "fractures fractured", "abscess": "abscesses", "stenosis": "stenotic narrowing stenoses", "occlusion": "occluded",
    "aneurysm": "aneurysms aneurysmal pseudoaneurysm pseudoaneurysms", "thrombus": "thrombosis thrombi thrombosed embolism embolus emboli",
    "calcification": "calcifications calcified", "dilatation": "dilated dilation", "hemorrhage": "haemorrhage bleeding hematoma haematoma",
    "opacity": "opacities opacification consolidation consolidations infiltrate infiltrates infiltration", "metastasis": "metastases metastatic",
    "edema": "oedema", "hernia": "herniation hernias", "normal": "unremarkable", "stone": "stones calculus calculi", "infarct": "infarction infarcts infarctions",
    "cavity": "cavitation cavitary cavities", "lymphadenopathy": "lymphadenopathies",
}
DETAILS = {
    "modality": "ct mri xray ultrasound echo angiography pet fluoroscopy scintigraphy mammography",
    "view": "axial coronal sagittal lateral anteroposterior oblique panoramic periapical apical parasternal",
    "side": "left right bilateral",
    "position": "upper lower anterior posterior proximal distal medial middle",
    "sequence": "t1 t2 flair dwi",
    "surgery": "preoperative postoperative",
    "anatomy": "liver kidney lung heart brain stomach spleen pancreas chest abdomen pelvis bladder uterus ovary breast colon intestine spine skull neck "
    "thyroid prostate esophagus duodenum mandible maxilla femur tibia humerus aorta atrium ventricle pleura pericardium mediastinum trachea ureter testis "
    "adrenal gallbladder parotid lumbar hip knee shoulder ankle wrist elbow foot hand rib sinus orbit carotid coronary iliac subclavian brachiocephalic "
    "jugular portal mesenteric mitral tricuspid lad rca appendix cecum rectum sacrum clavicle radius ulna fibula patella cerebellum temporal parietal "
    "occipital nasal tongue larynx placenta molar premolar incisor canine",
    "finding": "mass cyst effusion fracture abscess stenosis occlusion aneurysm thrombus calcification dilatation hemorrhage opacity groundglass metastasis "
    "edema hernia normal stone pneumothorax pneumonia pneumomediastinum pneumoperitoneum atelectasis cardiomegaly emphysema fibrosis dissection fistula "
    "lymphadenopathy ascites dislocation obstruction perforation stent catheter tube implant infarct intussusception regurgitation vegetation cavity "
    "bronchiectasis hydronephrosis pancreatitis appendicitis cholecystitis diverticulum polyp lipoma osteophyte",
}
MARKS = re.compile(r"\s*[(\[][^()\[\]]*(arrow|asterisk|star\b|circle)[^()\[\]]*[)\]]", re.I)
CANONICAL = {word: name for name, words in SAME.items() for word in words.split()}
KIND = {word: kind for kind, words in DETAILS.items() for word in words.split()}


def words(caption: str) -> list[str]:
    text = caption.lower()
    for pattern, name in PHRASES:
        text = re.sub(pattern, f" {name} ", text)
    return [CANONICAL.get(w, w) for w in re.findall(r"[a-z0-9]+", text)]


def clean(caption: str) -> str:
    """Drop bracketed notes on drawn marks, such as "(red arrow)": they can give a caption away."""
    return " ".join(MARKS.sub("", caption).split())


def difference(a: set[str], b: set[str]) -> list[str]:
    """The types of medical detail in which each caption names something the other does not."""
    only_a, only_b = ({w for w in x if w in KIND} for x in (a - b, b - a))
    if not only_a or not only_b or max(len(only_a), len(only_b)) > MAX_DETAILS:
        return []
    return sorted({KIND[w] for w in only_a} & {KIND[w] for w in only_b})


# --- choosing the pairs ----------------------------------------------------------


def neighbours(tokens: list[list[str]], top: int = 60, chunk: int = 1000) -> set[tuple[int, int]]:
    """Index pairs of similar captions, from TF-IDF over words and word pairs."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    same = lambda x: x  # noqa: E731
    x = TfidfVectorizer(tokenizer=same, preprocessor=same, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit_transform(tokens).astype(np.float32).tocsr()
    found = set()
    for start in range(0, len(tokens), chunk):
        sim = (x[start : start + chunk] @ x.T).tocsr()
        for k in range(sim.shape[0]):
            row = slice(sim.indptr[k], sim.indptr[k + 1])
            index, i = sim.indices[row], start + k
            found |= {(min(i, int(j)), max(i, int(j))) for j in index[np.argsort(-sim.data[row], kind="stable")[:top]] if j != i}
    return found


def find_twins(rows: list[dict]) -> list[dict]:
    """Closest captions first, each image used once."""
    captions = [clean(r["caption"]) for r in rows]
    tokens = [words(c) for c in captions]
    bags = [set(t) for t in tokens]
    usable = [MIN_WORDS <= len(c.split()) <= MAX_WORDS for c in captions]
    edges = []
    for i, j in neighbours(tokens):
        if usable[i] and usable[j]:
            overlap = len(bags[i] & bags[j]) / len(bags[i] | bags[j])
            kinds = difference(bags[i], bags[j]) if overlap >= MIN_OVERLAP else []
            if kinds:
                edges.append((-overlap, i, j, kinds))
    used, out = set(), []
    for overlap, i, j, kinds in sorted(edges):
        if not used & {i, j}:
            used |= {i, j}
            out.append({"a": rows[i]["image_id"], "b": rows[j]["image_id"], "kind": "+".join(kinds), "overlap": round(-overlap, 3)})
    return out


def shards() -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION)
    return sorted(f for f in files if f.endswith(".parquet"))


def read_captions() -> dict[str, list[dict]]:
    """Captions only: the image columns are not downloaded."""
    from huggingface_hub import HfFileSystem

    fs, rows = HfFileSystem(), {}
    for name in shards():
        with fs.open(f"datasets/{REPO}@{REVISION}/{name}", block_size=2**20) as f:
            rows.setdefault(Path(name).name.split("-")[0], []).extend(pq.ParquetFile(f).read(columns=["image_id", "caption"]).to_pylist())
    return rows


def choose_pairs(rows: dict[str, list[dict]]) -> list[dict]:
    """Test cases come from ROCOv2's validation and test images, the rest from its training images."""
    test_rows = rows["validation"] + rows["test"]
    test = find_twins(test_rows)
    test_captions = {normalize(clean(r["caption"])) for r in test_rows}
    train = find_twins([r for r in rows["train"] if normalize(clean(r["caption"])) not in test_captions])
    random.Random(0).shuffle(train)
    return [{"split": split, **t} for split, part in (("test", test), ("dev", train[:DEV_CASES]), ("train", train[DEV_CASES:])) for t in part]


def write_pairs(pairs: list[dict], path: Path = PAIRS) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "a", "b", "kind", "overlap"], lineterminator="\n")
        w.writeheader()
        w.writerows(pairs)


def read_pairs(path: Path = PAIRS) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# --- images ----------------------------------------------------------------------


def read_shard(path, wanted: set[str]) -> dict[str, tuple[np.ndarray, str]]:
    """The wanted images of one parquet file, skipping row groups that hold none."""
    file, found = pq.ParquetFile(path), {}
    for group in range(file.num_row_groups):
        if wanted.isdisjoint(file.read_row_group(group, columns=["image_id"])["image_id"].to_pylist()):
            continue
        for row in file.read_row_group(group, columns=["image_id", "image", "caption"]).to_pylist():
            if row["image_id"] in wanted:
                found[row["image_id"]] = (to_array(row["image"]["bytes"]), clean(row["caption"]))
    return found


def download_shard(name: str, wanted: set[str]) -> dict[str, tuple[np.ndarray, str]]:
    """Fetch one file, keep the wanted images, delete the file."""
    from huggingface_hub import hf_hub_download

    with tempfile.TemporaryDirectory() as tmp:
        return read_shard(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=tmp), wanted)


def thumbnails(images: np.ndarray) -> np.ndarray:
    """One unit vector per image, so that a dot product is a correlation."""
    gray = images.astype(np.float32).mean(-1)
    small = gray.reshape(len(gray), 32, 7, 32, 7).mean((2, 4)).reshape(len(gray), -1)
    small -= small.mean(1, keepdims=True)
    return small / np.maximum(np.linalg.norm(small, axis=1, keepdims=True), 1e-6)


def build_splits(pairs: list[dict], images: dict[str, tuple[np.ndarray, str]], root: Path) -> dict:
    """Drop cases whose two images are the same, or that show an image of a test case."""
    report, test_thumbs = {}, None
    for split in ("test", "dev", "train"):
        part = [p for p in pairs if p["split"] == split and p["a"] in images and p["b"] in images]
        pixels = np.stack([np.stack([images[p["a"]][0], images[p["b"]][0]]) for p in part])
        thumbs = np.stack([thumbnails(pixels[:, v]) for v in (0, 1)], 1)
        twin = np.einsum("cd,cd->c", thumbs[:, 0], thumbs[:, 1]) > SAME_IMAGE
        seen = np.zeros(len(part), bool)
        if test_thumbs is None:
            test_thumbs = thumbs[~twin].reshape(-1, thumbs.shape[-1])
        else:
            seen = np.stack([(thumbs[:, v] @ test_thumbs.T).max(1) for v in (0, 1)], 1).max(1) > SAME_IMAGE
        keep = np.flatnonzero(~(twin | seen))
        meta = [{"id": f"{part[i]['a']}|{part[i]['b']}", "captions": [images[part[i][v]][1] for v in ("a", "b")], "kind": part[i]["kind"]} for i in keep]
        save(root, split, pixels[keep], meta)
        report[split] = {"cases": len(keep), "same_image_twice": int(twin.sum()), "image_in_test": int((seen & ~twin).sum()), "kinds": dict(Counter(m["kind"].split("+")[0] for m in meta))}
    (root / "report.json").write_text(json.dumps(report, indent=2))
    return report


def prepare(root: Path, workers: int) -> None:
    pairs = read_pairs()
    wanted = {p[v] for p in pairs for v in ("a", "b")}
    names, images = shards(), {}
    with ThreadPoolExecutor(workers) as pool:
        for i, found in enumerate(pool.map(lambda n: download_shard(n, wanted), names), 1):
            images |= found
            print(f"{i}/{len(names)} files, {len(images)}/{len(wanted)} images", flush=True)
    if missing := wanted - set(images):
        raise SystemExit(f"{len(missing)} images were not found, for example {sorted(missing)[:3]}")
    build_splits(pairs, images, root)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("prepare", "pairs"))
    p.add_argument("--root", default="data/rocotwins")
    p.add_argument("--workers", type=int, default=4, help="files downloaded at the same time (about 450 MB each)")
    args = p.parse_args(argv)
    if args.stage == "pairs":
        pairs = choose_pairs(read_captions())
        write_pairs(pairs)
        print(Counter(x["split"] for x in pairs))
        return
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "report.json").exists():
        prepare(root, args.workers)
    print((root / "report.json").read_text())


if __name__ == "__main__":
    main()
