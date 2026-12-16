# VitaminC results

Main test set: 9838 held-out pairs. Mean ± SD over seeds. Primary metrics: AUROC and macro-F1.

| training pairs | loss | seeds | AUROC | macro-F1 | pairwise acc. | ECE |
|---|---|---|---|---|---|---|
| 500 | BCE | 5 | 0.673 ± 0.007 | 0.608 ± 0.008 | 0.690 ± 0.026 | 0.132 ± 0.023 |
| 500 | BCE + matched ranking | 5 | 0.667 ± 0.015 | 0.604 ± 0.017 | 0.696 ± 0.033 | 0.124 ± 0.016 |
| 500 | BCE + mismatched ranking | 5 | 0.664 ± 0.007 | 0.600 ± 0.008 | 0.688 ± 0.025 | 0.127 ± 0.013 |
| 2000 | BCE | 5 | 0.785 ± 0.005 | 0.704 ± 0.003 | 0.785 ± 0.010 | 0.097 ± 0.017 |
| 2000 | BCE + matched ranking | 5 | 0.784 ± 0.005 | 0.706 ± 0.006 | 0.797 ± 0.009 | 0.098 ± 0.017 |
| 2000 | BCE + mismatched ranking | 5 | 0.770 ± 0.026 | 0.689 ± 0.023 | 0.776 ± 0.020 | 0.087 ± 0.011 |
| 8000 | BCE | 5 | 0.835 ± 0.004 | 0.745 ± 0.004 | 0.825 ± 0.011 | 0.050 ± 0.005 |
| 8000 | BCE + matched ranking | 5 | 0.835 ± 0.005 | 0.746 ± 0.004 | 0.836 ± 0.008 | 0.061 ± 0.009 |
| 8000 | BCE + mismatched ranking | 5 | 0.836 ± 0.002 | 0.744 ± 0.001 | 0.821 ± 0.003 | 0.053 ± 0.009 |
| 32000 | BCE | 5 | 0.903 ± 0.013 | 0.814 ± 0.017 | 0.913 ± 0.015 | 0.026 ± 0.005 |
| 32000 | BCE + matched ranking | 5 | 0.927 ± 0.012 | 0.845 ± 0.017 | 0.939 ± 0.011 | 0.041 ± 0.005 |
| 32000 | BCE + mismatched ranking | 5 | 0.904 ± 0.009 | 0.813 ± 0.012 | 0.915 ± 0.009 | 0.030 ± 0.004 |
| 70388 | BCE | 5 | 0.975 ± 0.001 | 0.917 ± 0.002 | 0.971 ± 0.001 | 0.033 ± 0.002 |
| 70388 | BCE + matched ranking | 5 | 0.976 ± 0.001 | 0.919 ± 0.002 | 0.975 ± 0.001 | 0.037 ± 0.003 |
| 70388 | BCE + mismatched ranking | 5 | 0.973 ± 0.002 | 0.914 ± 0.004 | 0.970 ± 0.002 | 0.036 ± 0.002 |

## Paired comparisons

Difference with 95% CI across seeds. Intervals are not adjusted for the number of comparisons, so read the pattern across sizes, not one row.

| training pairs | comparison | metric | seeds | difference | 95% CI | reading |
|---|---|---|---|---|---|---|
| 500 | matched − bce | AUROC | 5 | -0.006 | [-0.023, +0.011] | no clear difference |
| 500 | matched − bce | macro-F1 | 5 | -0.004 | [-0.022, +0.013] | no clear difference |
| 500 | matched − bce | pairwise acc. | 5 | +0.006 | [-0.004, +0.016] | no clear difference |
| 500 | mismatched − bce | AUROC | 5 | -0.009 | [-0.017, -0.002] | lower |
| 500 | mismatched − bce | macro-F1 | 5 | -0.008 | [-0.015, -0.001] | lower |
| 500 | mismatched − bce | pairwise acc. | 5 | -0.002 | [-0.010, +0.005] | no clear difference |
| 500 | matched − mismatched | AUROC | 5 | +0.004 | [-0.010, +0.017] | no clear difference |
| 500 | matched − mismatched | macro-F1 | 5 | +0.004 | [-0.010, +0.018] | no clear difference |
| 500 | matched − mismatched | pairwise acc. | 5 | +0.008 | [-0.004, +0.020] | no clear difference |
| 2000 | matched − bce | AUROC | 5 | -0.001 | [-0.005, +0.003] | no clear difference |
| 2000 | matched − bce | macro-F1 | 5 | +0.001 | [-0.004, +0.007] | no clear difference |
| 2000 | matched − bce | pairwise acc. | 5 | +0.012 | [+0.008, +0.016] | higher |
| 2000 | mismatched − bce | AUROC | 5 | -0.016 | [-0.042, +0.011] | no clear difference |
| 2000 | mismatched − bce | macro-F1 | 5 | -0.015 | [-0.041, +0.010] | no clear difference |
| 2000 | mismatched − bce | pairwise acc. | 5 | -0.009 | [-0.037, +0.020] | no clear difference |
| 2000 | matched − mismatched | AUROC | 5 | +0.015 | [-0.014, +0.043] | no clear difference |
| 2000 | matched − mismatched | macro-F1 | 5 | +0.017 | [-0.011, +0.045] | no clear difference |
| 2000 | matched − mismatched | pairwise acc. | 5 | +0.020 | [-0.005, +0.046] | no clear difference |
| 8000 | matched − bce | AUROC | 5 | +0.001 | [-0.003, +0.005] | no clear difference |
| 8000 | matched − bce | macro-F1 | 5 | +0.001 | [-0.000, +0.003] | no clear difference |
| 8000 | matched − bce | pairwise acc. | 5 | +0.011 | [+0.003, +0.019] | higher |
| 8000 | mismatched − bce | AUROC | 5 | +0.001 | [-0.004, +0.006] | no clear difference |
| 8000 | mismatched − bce | macro-F1 | 5 | -0.001 | [-0.006, +0.005] | no clear difference |
| 8000 | mismatched − bce | pairwise acc. | 5 | -0.003 | [-0.015, +0.009] | no clear difference |
| 8000 | matched − mismatched | AUROC | 5 | -0.000 | [-0.007, +0.007] | no clear difference |
| 8000 | matched − mismatched | macro-F1 | 5 | +0.002 | [-0.004, +0.008] | no clear difference |
| 8000 | matched − mismatched | pairwise acc. | 5 | +0.014 | [+0.004, +0.025] | higher |
| 32000 | matched − bce | AUROC | 5 | +0.023 | [+0.006, +0.041] | higher |
| 32000 | matched − bce | macro-F1 | 5 | +0.031 | [+0.007, +0.055] | higher |
| 32000 | matched − bce | pairwise acc. | 5 | +0.025 | [+0.008, +0.043] | higher |
| 32000 | mismatched − bce | AUROC | 5 | +0.000 | [-0.020, +0.021] | no clear difference |
| 32000 | mismatched − bce | macro-F1 | 5 | -0.001 | [-0.028, +0.027] | no clear difference |
| 32000 | mismatched − bce | pairwise acc. | 5 | +0.001 | [-0.022, +0.025] | no clear difference |
| 32000 | matched − mismatched | AUROC | 5 | +0.023 | [+0.010, +0.036] | higher |
| 32000 | matched − mismatched | macro-F1 | 5 | +0.032 | [+0.010, +0.053] | higher |
| 32000 | matched − mismatched | pairwise acc. | 5 | +0.024 | [+0.015, +0.033] | higher |
| 70388 | matched − bce | AUROC | 5 | +0.001 | [-0.000, +0.002] | no clear difference |
| 70388 | matched − bce | macro-F1 | 5 | +0.002 | [-0.000, +0.004] | no clear difference |
| 70388 | matched − bce | pairwise acc. | 5 | +0.004 | [+0.002, +0.006] | higher |
| 70388 | mismatched − bce | AUROC | 5 | -0.002 | [-0.004, +0.001] | no clear difference |
| 70388 | mismatched − bce | macro-F1 | 5 | -0.003 | [-0.008, +0.002] | no clear difference |
| 70388 | mismatched − bce | pairwise acc. | 5 | -0.001 | [-0.005, +0.003] | no clear difference |
| 70388 | matched − mismatched | AUROC | 5 | +0.002 | [+0.001, +0.004] | higher |
| 70388 | matched − mismatched | macro-F1 | 5 | +0.005 | [+0.001, +0.009] | higher |
| 70388 | matched − mismatched | pairwise acc. | 5 | +0.005 | [+0.003, +0.007] | higher |

## Matched − BCE by test slice (AUROC)

| slice | pairs | training pairs | difference | 95% CI |
|---|---|---|---|---|
| edit size: 1-2 words | 6976 | 500 | -0.005 | [-0.026, +0.015] |
| edit size: 1-2 words | 6976 | 2000 | -0.001 | [-0.004, +0.002] |
| edit size: 1-2 words | 6976 | 8000 | +0.000 | [-0.004, +0.004] |
| edit size: 1-2 words | 6976 | 32000 | +0.025 | [+0.005, +0.045] |
| edit size: 1-2 words | 6976 | 70388 | +0.001 | [-0.001, +0.002] |
| edit size: 3-5 words | 1970 | 500 | -0.008 | [-0.020, +0.005] |
| edit size: 3-5 words | 1970 | 2000 | -0.000 | [-0.004, +0.004] |
| edit size: 3-5 words | 1970 | 8000 | +0.001 | [-0.001, +0.004] |
| edit size: 3-5 words | 1970 | 32000 | +0.023 | [+0.007, +0.039] |
| edit size: 3-5 words | 1970 | 70388 | +0.001 | [-0.001, +0.003] |
| edit size: 6+ words | 892 | 500 | -0.004 | [-0.009, +0.002] |
| edit size: 6+ words | 892 | 2000 | -0.001 | [-0.009, +0.007] |
| edit size: 6+ words | 892 | 8000 | +0.004 | [-0.003, +0.011] |
| edit size: 6+ words | 892 | 32000 | +0.011 | [+0.007, +0.014] |
| edit size: 6+ words | 892 | 70388 | +0.003 | [+0.001, +0.004] |
| health topic | 2100 | 500 | +0.000 | [-0.027, +0.028] |
| health topic | 2100 | 2000 | +0.005 | [-0.009, +0.019] |
| health topic | 2100 | 8000 | +0.001 | [-0.010, +0.011] |
| health topic | 2100 | 32000 | +0.046 | [+0.006, +0.085] |
| health topic | 2100 | 70388 | +0.001 | [-0.001, +0.002] |
| other topic | 7738 | 500 | -0.006 | [-0.020, +0.008] |
| other topic | 7738 | 2000 | -0.002 | [-0.005, +0.001] |
| other topic | 7738 | 8000 | +0.001 | [-0.006, +0.007] |
| other topic | 7738 | 32000 | +0.019 | [+0.005, +0.032] |
| other topic | 7738 | 70388 | +0.001 | [-0.001, +0.002] |
| synthetic edits (not trained on) | 10358 | 500 | -0.009 | [-0.028, +0.010] |
| synthetic edits (not trained on) | 10358 | 2000 | -0.005 | [-0.016, +0.006] |
| synthetic edits (not trained on) | 10358 | 8000 | +0.002 | [-0.005, +0.009] |
| synthetic edits (not trained on) | 10358 | 32000 | -0.002 | [-0.009, +0.005] |
| synthetic edits (not trained on) | 10358 | 70388 | -0.001 | [-0.007, +0.005] |
