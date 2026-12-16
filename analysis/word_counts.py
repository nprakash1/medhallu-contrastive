"""Can the reversal test be solved by counting words?

A simple rule picks "increase" when the passage has more words for increases than
for decreases. This compares the rule with the trained encoders. Run build.py's
setup first. Downloads MedHallu (a few MB). Needs no GPU.

    python analysis/word_counts.py
"""
import ast
import json
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from build import EXPORTS, NEGATIVES, ROOT, load_scores

UP = r"\b(increas\w*|higher|greater|longer|elevat\w*|upregulat\w*|more|rose|rise\w*|positively)\b"
DOWN = r"\b(decreas\w*|lower\w*|less|reduc\w*|shorter|downregulat\w*|fewer|fell|declin\w*|negatively|inverse\w*)\b"


def reversal_test():
    """Rebuild the test set with the code of the main experiment's notebook."""
    notebook = json.loads((ROOT / "notebooks/q3_main_experiment.ipynb").read_text())
    code = next(s for s in ("".join(c["source"]) for c in notebook["cells"]) if "te=source('pqa_labeled')" in s)
    scope = dict(re=re, ast=ast, pd=pd, hf_hub_download=hf_hub_download)
    exec(code[code.index("rev='"):code.index("tr=source(")], scope)
    return scope["te"]


test = reversal_test()
cases, values = load_scores(ZipFile(ROOT / "results/exports" / EXPORTS["main"]), ["pubmed"], ["base", "random", "factual", "bce"])
assert list(cases.id[cases.split == "direction"]) == list(test.id)

up = test.y.to_numpy()
count = np.array([len(re.findall(UP, e, re.I)) - len(re.findall(DOWN, e, re.I)) for e in test.e])
rule = np.where(count == 0, .5, (count > 0) == up)
print(f"The rule alone scores {100 * np.mean([rule[up == k].mean() for k in (0, 1)]):.1f}% (increases and decreases weighted equally)")

rows = []
for group, score in [("points to the true conclusion", 1), ("tied", .5), ("points to the reversed conclusion", 0)]:
    row = {"word count": group, "cases": int((rule == score).sum())}
    for negative in ["base", "random", "factual", "bce"]:
        row[NEGATIVES[negative]] = round(100 * values["pubmed", negative, "direction"].mean(0)[rule == score].mean(), 1)
    rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(ROOT / "saved_results/q3_word_counts.csv", index=False)
print(table.to_string(index=False))
