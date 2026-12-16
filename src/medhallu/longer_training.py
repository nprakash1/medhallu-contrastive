"""VitaminC with 32,000 pairs and twice the training, for three encoders.

Checks whether the gain from the ranking loss at this size survives longer
training. Run ``medhallu.experiment tune`` first: BERT-base reuses its settings,
and the other encoders are tuned here. Results go to <results-dir>_8000steps,
_roberta and _pubmedbert.

Example:
    python -m medhallu.longer_training --results-dir results/vitaminc
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

MODELS = {"bert-base": "_8000steps", "FacebookAI/roberta-base": "_roberta", "pubmedbert": "_pubmedbert"}


def launch(setup: str, log: str, *args: str) -> subprocess.Popen:
    """Start medhallu.experiment in its own process, after changing one of its constants."""
    code = f"import sys, medhallu.experiment as e; {setup}; e.main(sys.argv[1:])"
    return subprocess.Popen([sys.executable, "-c", code, *args], stdout=open(log, "w"), stderr=subprocess.STDOUT)


def wait(processes: dict[str, subprocess.Popen]) -> None:
    failed = [log for log, process in processes.items() if process.wait()]
    if failed:
        raise SystemExit("\n".join(f"--- {log}\n" + "".join(open(log).readlines()[-20:]) for log in failed))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", required=True)
    p.add_argument("--parallel", type=int, default=3, help="runs at the same time on one GPU")
    args = p.parse_args(argv)
    results = os.path.normpath(args.results_dir)
    for model, suffix in MODELS.items():
        out = results + suffix
        os.makedirs(out, exist_ok=True)
        common = ["--model", model, "--output-dir", out]
        if model == "bert-base":
            shutil.copy(f"{results}/tuned.json", out)
        elif not os.path.exists(f"{out}/tuned.json"):
            print(model, "tuning...", flush=True)
            wait({f"{out}/tune.log": launch("e.LAMBDA_GRID = (1.0,)", f"{out}/tune.log", "tune", *common)})
        print(model, "training...", flush=True)
        wait({log: launch("e.EVALS_PER_RUN = 32", log, "main", *common, "--sizes", "32000", "--epochs", "4", "--shard", f"{i}/{args.parallel}")
              for i in range(args.parallel) for log in [f"{out}/models_{i}.log"]})
        subprocess.run([sys.executable, "-m", "medhallu.report", "--output-dir", out], check=True)


if __name__ == "__main__":
    main()
