"""Check the notebooks, the saved results, and the numbers quoted in the README."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.build import EXPORTS, summarize

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "saved_results"
README = (ROOT / "README.md").read_text()


def test_increases_and_decreases_count_equally():
    values = np.array([[1, 1, 1, 0], [1, 1, 1, 0]], dtype=float)
    result = summarize(values, [np.array([0, 1, 2]), np.array([3])], paired=True)
    assert result["mean"] == result["case_low"] == result["case_high"] == 50


def test_notebooks_are_clean():
    paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(paths) == 11
    for path in paths:
        for cell in json.loads(path.read_text())["cells"]:
            if cell["cell_type"] == "code":
                assert not cell["outputs"] and cell["execution_count"] is None, path.name
                compile("".join(line for line in cell["source"] if not line.startswith("%")), path.name, "exec")
    assert "ALLOW_PAID_CALLS = False" in (ROOT / "notebooks/q3_label_check.ipynb").read_text()


def table_row(start):
    row = next(line for line in README.splitlines() if line.replace("*", "").startswith(f"| {start} |"))
    return [float(x) for x in re.findall(r"\d+\.\d", row)]


def test_readme_numbers():
    scores = pd.read_csv(SAVED / "q3_scores.csv").set_index(["encoder", "extra_negative", "test"]).accuracy
    for negative in ["Before fine-tuning", "Unrelated", "Similar topic", "Reversed", "Reversed, yes/no loss"]:
        saved = [scores["PubMedBERT", negative, test] for test in ["Reversal test", "Trial test", "Retrieval"]]
        shown = [float(x) for x in re.findall(r"\d+\.\d", next(
            line for line in README.splitlines() if re.fullmatch(rf"\| {re.escape(negative)} \|.*\d\.\d.*", line.replace("*", ""))))]
        assert shown == pytest.approx(saved, abs=.0501), negative
    for encoder, label in [("PubMedBERT", "Medical"), ("BioLinkBERT", "Medical"), ("RoBERTa", "General"), ("BERT-base", "General")]:
        saved = [scores[encoder, negative, test] for test in ["Reversal test", "Trial test"] for negative in ["Unrelated", "Reversed"]]
        assert table_row(f"{encoder} | {label} text") == pytest.approx(saved, abs=.0501), encoder
    qwen = pd.read_csv(SAVED / "q3_qwen.csv").set_index(["model", "passage", "test"]).accuracy["Qwen2.5 7B"]
    for passage, text in [("correct", "Qwen2.5-7B scores {:.1f} and\n{:.1f}"), ("none", "Qwen2.5-7B still scores {:.1f} and {:.1f}")]:
        assert text.format(*qwen[passage][["Reversal test", "Trial test"]]) in README


def test_readme_trial_training_numbers():
    scores = pd.read_csv(SAVED / "q3_trial_training_scores.csv").set_index(["encoder", "training", "extra_negative", "test"]).accuracy
    for encoder in ["PubMedBERT", "BioLinkBERT"]:
        for negative in ["Unrelated", "Reversed"]:
            saved = [scores[encoder, "5,452 trial findings", negative, test] for test in ["Trial test", "Trial test, wrong passage", "Reversal test"]]
            assert table_row(f"{encoder} | {negative}") == pytest.approx(saved, abs=.0501), (encoder, negative)


def test_readme_medcpt_numbers():
    d = pd.read_csv(SAVED / "q3_medcpt.csv")
    released = d[(d.model == "MedCPT search encoders") & (d.training == "As released")].set_index("test").accuracy
    assert "scores {:.1f} and {:.1f}.".format(released["Reversal test"], released["Trial test"]) in README


def test_links_point_to_files():
    for doc in [ROOT / "README.md", ROOT / "docs/methods.md"]:
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
            assert "://" in link or (doc.parent / link).exists(), link


@pytest.mark.skipif(not all((ROOT / "results/exports" / name).exists() for name in EXPORTS.values()), reason="raw scores are not in the repository")
def test_saved_results_rebuild_from_raw_scores(tmp_path):
    subprocess.run([sys.executable, ROOT / "analysis/build.py", "--target", tmp_path], check=True)
    for path in tmp_path.iterdir():
        if path.suffix in {".csv", ".md", ".sha256"}:
            assert path.read_bytes() == (SAVED / path.name).read_bytes(), path.name
