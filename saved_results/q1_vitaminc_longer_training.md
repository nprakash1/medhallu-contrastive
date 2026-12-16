# VitaminC, 32,000 pairs, twice the training: BERT-base

Main test set: 9838 held-out pairs. Mean ± SD over seeds. Primary metrics: AUROC and macro-F1.

| training pairs | loss | seeds | AUROC | macro-F1 | pairwise acc. | ECE |
|---|---|---|---|---|---|---|
| 32000 | BCE | 5 | 0.966 ± 0.001 | 0.903 ± 0.003 | 0.964 ± 0.002 | 0.058 ± 0.003 |
| 32000 | BCE + matched ranking | 5 | 0.967 ± 0.002 | 0.904 ± 0.002 | 0.968 ± 0.001 | 0.062 ± 0.002 |
| 32000 | BCE + mismatched ranking | 5 | 0.965 ± 0.001 | 0.900 ± 0.003 | 0.964 ± 0.001 | 0.058 ± 0.003 |

## Paired comparisons

Difference with 95% CI across seeds. Intervals are not adjusted for the number of comparisons, so read the pattern across sizes, not one row.

| training pairs | comparison | metric | seeds | difference | 95% CI | reading |
|---|---|---|---|---|---|---|
| 32000 | matched − bce | AUROC | 5 | +0.001 | [-0.001, +0.003] | no clear difference |
| 32000 | matched − bce | macro-F1 | 5 | +0.001 | [-0.003, +0.005] | no clear difference |
| 32000 | matched − bce | pairwise acc. | 5 | +0.004 | [+0.001, +0.007] | higher |
| 32000 | mismatched − bce | AUROC | 5 | -0.001 | [-0.003, +0.001] | no clear difference |
| 32000 | mismatched − bce | macro-F1 | 5 | -0.004 | [-0.006, -0.001] | lower |
| 32000 | mismatched − bce | pairwise acc. | 5 | -0.001 | [-0.003, +0.002] | no clear difference |
| 32000 | matched − mismatched | AUROC | 5 | +0.002 | [+0.001, +0.004] | higher |
| 32000 | matched − mismatched | macro-F1 | 5 | +0.004 | [-0.001, +0.010] | no clear difference |
| 32000 | matched − mismatched | pairwise acc. | 5 | +0.005 | [+0.004, +0.006] | higher |

## Matched − BCE by test slice (AUROC)

| slice | pairs | training pairs | difference | 95% CI |
|---|---|---|---|---|
| edit size: 1-2 words | 6976 | 32000 | +0.001 | [-0.002, +0.003] |
| edit size: 3-5 words | 1970 | 32000 | +0.002 | [-0.000, +0.005] |
| edit size: 6+ words | 892 | 32000 | +0.000 | [-0.002, +0.002] |
| health topic | 2100 | 32000 | -0.001 | [-0.007, +0.005] |
| other topic | 7738 | 32000 | +0.001 | [-0.000, +0.003] |
| synthetic edits (not trained on) | 10358 | 32000 | +0.000 | [-0.003, +0.004] |

# VitaminC, 32,000 pairs, twice the training: RoBERTa

Main test set: 9838 held-out pairs. Mean ± SD over seeds. Primary metrics: AUROC and macro-F1.

| training pairs | loss | seeds | AUROC | macro-F1 | pairwise acc. | ECE |
|---|---|---|---|---|---|---|
| 32000 | BCE | 5 | 0.975 ± 0.001 | 0.919 ± 0.003 | 0.970 ± 0.001 | 0.053 ± 0.002 |
| 32000 | BCE + matched ranking | 5 | 0.974 ± 0.001 | 0.917 ± 0.002 | 0.971 ± 0.001 | 0.058 ± 0.002 |
| 32000 | BCE + mismatched ranking | 5 | 0.975 ± 0.001 | 0.918 ± 0.002 | 0.969 ± 0.001 | 0.053 ± 0.003 |

## Paired comparisons

Difference with 95% CI across seeds. Intervals are not adjusted for the number of comparisons, so read the pattern across sizes, not one row.

| training pairs | comparison | metric | seeds | difference | 95% CI | reading |
|---|---|---|---|---|---|---|
| 32000 | matched − bce | AUROC | 5 | -0.001 | [-0.002, +0.000] | no clear difference |
| 32000 | matched − bce | macro-F1 | 5 | -0.002 | [-0.004, +0.001] | no clear difference |
| 32000 | matched − bce | pairwise acc. | 5 | +0.001 | [-0.001, +0.002] | no clear difference |
| 32000 | mismatched − bce | AUROC | 5 | -0.000 | [-0.001, +0.001] | no clear difference |
| 32000 | mismatched − bce | macro-F1 | 5 | -0.001 | [-0.003, +0.001] | no clear difference |
| 32000 | mismatched − bce | pairwise acc. | 5 | -0.001 | [-0.003, +0.002] | no clear difference |
| 32000 | matched − mismatched | AUROC | 5 | -0.001 | [-0.002, +0.001] | no clear difference |
| 32000 | matched − mismatched | macro-F1 | 5 | -0.001 | [-0.003, +0.002] | no clear difference |
| 32000 | matched − mismatched | pairwise acc. | 5 | +0.002 | [+0.000, +0.003] | higher |

## Matched − BCE by test slice (AUROC)

| slice | pairs | training pairs | difference | 95% CI |
|---|---|---|---|---|
| edit size: 1-2 words | 6976 | 32000 | -0.001 | [-0.002, -0.000] |
| edit size: 3-5 words | 1970 | 32000 | -0.002 | [-0.004, +0.000] |
| edit size: 6+ words | 892 | 32000 | +0.001 | [-0.002, +0.004] |
| health topic | 2100 | 32000 | -0.002 | [-0.004, +0.000] |
| other topic | 7738 | 32000 | -0.001 | [-0.002, +0.000] |
| synthetic edits (not trained on) | 10358 | 32000 | -0.000 | [-0.003, +0.003] |

# VitaminC, 32,000 pairs, twice the training: PubMedBERT

Main test set: 9838 held-out pairs. Mean ± SD over seeds. Primary metrics: AUROC and macro-F1.

| training pairs | loss | seeds | AUROC | macro-F1 | pairwise acc. | ECE |
|---|---|---|---|---|---|---|
| 32000 | BCE | 5 | 0.979 ± 0.001 | 0.928 ± 0.002 | 0.974 ± 0.002 | 0.048 ± 0.009 |
| 32000 | BCE + matched ranking | 5 | 0.978 ± 0.001 | 0.927 ± 0.004 | 0.976 ± 0.001 | 0.051 ± 0.003 |
| 32000 | BCE + mismatched ranking | 5 | 0.979 ± 0.001 | 0.928 ± 0.002 | 0.974 ± 0.001 | 0.049 ± 0.005 |

## Paired comparisons

Difference with 95% CI across seeds. Intervals are not adjusted for the number of comparisons, so read the pattern across sizes, not one row.

| training pairs | comparison | metric | seeds | difference | 95% CI | reading |
|---|---|---|---|---|---|---|
| 32000 | matched − bce | AUROC | 5 | -0.001 | [-0.003, +0.001] | no clear difference |
| 32000 | matched − bce | macro-F1 | 5 | -0.001 | [-0.007, +0.004] | no clear difference |
| 32000 | matched − bce | pairwise acc. | 5 | +0.002 | [-0.000, +0.004] | no clear difference |
| 32000 | mismatched − bce | AUROC | 5 | -0.001 | [-0.002, +0.001] | no clear difference |
| 32000 | mismatched − bce | macro-F1 | 5 | -0.001 | [-0.005, +0.004] | no clear difference |
| 32000 | mismatched − bce | pairwise acc. | 5 | +0.000 | [-0.003, +0.003] | no clear difference |
| 32000 | matched − mismatched | AUROC | 5 | -0.001 | [-0.003, +0.002] | no clear difference |
| 32000 | matched − mismatched | macro-F1 | 5 | -0.000 | [-0.006, +0.005] | no clear difference |
| 32000 | matched − mismatched | pairwise acc. | 5 | +0.002 | [-0.001, +0.004] | no clear difference |

## Matched − BCE by test slice (AUROC)

| slice | pairs | training pairs | difference | 95% CI |
|---|---|---|---|---|
| edit size: 1-2 words | 6976 | 32000 | -0.001 | [-0.003, +0.000] |
| edit size: 3-5 words | 1970 | 32000 | -0.002 | [-0.003, -0.001] |
| edit size: 6+ words | 892 | 32000 | +0.002 | [-0.006, +0.009] |
| health topic | 2100 | 32000 | -0.001 | [-0.002, +0.000] |
| other topic | 7738 | 32000 | -0.001 | [-0.003, +0.001] |
| synthetic edits (not trained on) | 10358 | 32000 | -0.001 | [-0.011, +0.009] |
