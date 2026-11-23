#!/usr/bin/env bash
# Full experiment sweep. Run from the repo root on a GPU machine:
#   bash scripts/run_all.sh                 # everything
#   STAGES="main" SEEDS="13" bash scripts/run_all.sh
# Every run writes results/<run_name>/metrics.json; finished runs are skipped,
# so the script can be re-launched after an interruption.
set -euo pipefail

PYTHON=${PYTHON:-python}
OUT=${OUT:-results}
SEEDS=${SEEDS:-"13 42 87"}
MODELS=${MODELS:-"pubmedbert bert-base"}
LAMBDAS=${LAMBDAS:-"0 0.25 0.5 1"}
STAGES=${STAGES:-"baselines main ablations aggregate"}
EXTRA_ARGS=${EXTRA_ARGS:-}
export PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}"

train() {  # model lambda mode seed
    local name="${1}_${3}_lam${2}_s${4}"
    if [[ -f "$OUT/$name/metrics.json" ]]; then
        echo "skip $name"
        return
    fi
    $PYTHON -m medhallu.train --model "$1" --lambda-rank "$2" --input-mode "$3" --seed "$4" \
        --output-dir "$OUT" $EXTRA_ARGS
}

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

if has_stage baselines; then
    $PYTHON -m medhallu.baselines --output-dir "$OUT/baselines"
fi

# Main comparison: both encoders x lambda grid with full evidence.
# lambda = 0 is standard fine-tuning; lambda > 0 adds the pairwise ranking loss.
if has_stage main; then
    for seed in $SEEDS; do for model in $MODELS; do for lam in $LAMBDAS; do
        train "$model" "$lam" full "$seed"
    done; done; done
fi

# Evidence / style ablations (trained without evidence, or on the answer alone)
# for the standard loss and one contrastive setting. Test-time shuffled/removed
# evidence is evaluated automatically for every full-evidence run.
if has_stage ablations; then
    ABLATION_LAMBDAS=${ABLATION_LAMBDAS:-"0 0.5"}
    ABLATION_MODES=${ABLATION_MODES:-"no_evidence answer_only"}
    for seed in $SEEDS; do for lam in $ABLATION_LAMBDAS; do for mode in $ABLATION_MODES; do
        train pubmedbert "$lam" "$mode" "$seed"
    done; done; done
fi

if has_stage aggregate; then
    $PYTHON -m medhallu.aggregate --results-dir "$OUT"
fi
