# Image-caption results

1499 test cases, mean ± SD over seeds. Primary metric: all four right (chance 0.167).

| model | training | seeds | all four right | right image | right caption | pairwise acc. | AUROC | dev retrieval |
|---|---|---|---|---|---|---|---|---|
| biomedclip | none | | 0.700 | 0.740 | 0.821 | 0.882 | 0.827 | 0.649 |
| biomedclip | normal | 5 | 0.711 ± 0.004 | 0.751 ± 0.005 | 0.821 ± 0.003 | 0.885 ± 0.002 | 0.831 ± 0.004 | 0.660 ± 0.005 |
| biomedclip | normal + matched ranking | 5 | 0.721 ± 0.006 | 0.761 ± 0.007 | 0.825 ± 0.005 | 0.888 ± 0.003 | 0.839 ± 0.002 | 0.658 ± 0.006 |
| biomedclip | normal + mismatched ranking | 5 | 0.711 ± 0.006 | 0.750 ± 0.006 | 0.822 ± 0.006 | 0.885 ± 0.002 | 0.831 ± 0.005 | 0.661 ± 0.006 |
| biomedclip | normal + yes/no on matched pairs | 5 | 0.723 ± 0.005 | 0.766 ± 0.005 | 0.821 ± 0.003 | 0.888 ± 0.002 | 0.859 ± 0.003 | 0.652 ± 0.005 |
| clip-b16 | none | | 0.176 | 0.241 | 0.309 | 0.606 | 0.583 | 0.071 |
| clip-b16 | normal | 5 | 0.469 ± 0.004 | 0.537 ± 0.007 | 0.616 ± 0.014 | 0.770 ± 0.003 | 0.715 ± 0.005 | 0.218 ± 0.015 |
| clip-b16 | normal + matched ranking | 5 | 0.499 ± 0.006 | 0.564 ± 0.004 | 0.625 ± 0.005 | 0.778 ± 0.002 | 0.735 ± 0.004 | 0.219 ± 0.013 |
| clip-b16 | normal + mismatched ranking | 5 | 0.469 ± 0.006 | 0.529 ± 0.006 | 0.618 ± 0.014 | 0.768 ± 0.005 | 0.714 ± 0.004 | 0.219 ± 0.010 |
| clip-b16 | normal + yes/no on matched pairs | 5 | 0.509 ± 0.012 | 0.569 ± 0.009 | 0.633 ± 0.008 | 0.782 ± 0.005 | 0.750 ± 0.006 | 0.225 ± 0.015 |

Differences between runs with the same seed, with 95% CIs across seeds. The last column
instead resamples the test cases, which matters most when the test set is small.

| model | comparison | metric | seeds | difference | 95% CI | 95% CI over test cases |
|---|---|---|---|---|---|---|
| biomedclip | matched − normal | all four right | 5 | +0.010 | [+0.005, +0.016] | [+0.005, +0.016] |
| biomedclip | matched − normal | right image | 5 | +0.010 | [+0.005, +0.015] |  |
| biomedclip | matched − normal | right caption | 5 | +0.004 | [+0.002, +0.006] |  |
| biomedclip | matched − normal | pairwise acc. | 5 | +0.003 | [+0.001, +0.005] |  |
| biomedclip | matched − normal | AUROC | 5 | +0.008 | [+0.004, +0.012] |  |
| biomedclip | matched − normal | dev retrieval | 5 | -0.002 | [-0.012, +0.009] |  |
| biomedclip | mismatched − normal | all four right | 5 | -0.000 | [-0.004, +0.003] | [-0.004, +0.003] |
| biomedclip | mismatched − normal | right image | 5 | -0.001 | [-0.004, +0.002] |  |
| biomedclip | mismatched − normal | right caption | 5 | +0.001 | [-0.004, +0.006] |  |
| biomedclip | mismatched − normal | pairwise acc. | 5 | +0.000 | [-0.001, +0.002] |  |
| biomedclip | mismatched − normal | AUROC | 5 | -0.000 | [-0.004, +0.004] |  |
| biomedclip | mismatched − normal | dev retrieval | 5 | +0.001 | [-0.002, +0.004] |  |
| biomedclip | bce − normal | all four right | 5 | +0.012 | [+0.007, +0.018] | [+0.006, +0.018] |
| biomedclip | bce − normal | right image | 5 | +0.015 | [+0.011, +0.020] |  |
| biomedclip | bce − normal | right caption | 5 | +0.000 | [-0.005, +0.005] |  |
| biomedclip | bce − normal | pairwise acc. | 5 | +0.003 | [+0.001, +0.005] |  |
| biomedclip | bce − normal | AUROC | 5 | +0.028 | [+0.021, +0.036] |  |
| biomedclip | bce − normal | dev retrieval | 5 | -0.008 | [-0.011, -0.004] |  |
| biomedclip | matched − mismatched | all four right | 5 | +0.011 | [+0.004, +0.017] | [+0.005, +0.017] |
| biomedclip | matched − mismatched | right image | 5 | +0.011 | [+0.006, +0.015] |  |
| biomedclip | matched − mismatched | right caption | 5 | +0.003 | [-0.002, +0.008] |  |
| biomedclip | matched − mismatched | pairwise acc. | 5 | +0.003 | [+0.000, +0.005] |  |
| biomedclip | matched − mismatched | AUROC | 5 | +0.008 | [+0.002, +0.014] |  |
| biomedclip | matched − mismatched | dev retrieval | 5 | -0.003 | [-0.013, +0.008] |  |
| biomedclip | matched − bce | all four right | 5 | -0.002 | [-0.007, +0.004] | [-0.007, +0.004] |
| biomedclip | matched − bce | right image | 5 | -0.005 | [-0.013, +0.002] |  |
| biomedclip | matched − bce | right caption | 5 | +0.004 | [-0.002, +0.010] |  |
| biomedclip | matched − bce | pairwise acc. | 5 | -0.000 | [-0.003, +0.003] |  |
| biomedclip | matched − bce | AUROC | 5 | -0.020 | [-0.024, -0.016] |  |
| biomedclip | matched − bce | dev retrieval | 5 | +0.006 | [-0.005, +0.017] |  |
| clip-b16 | matched − normal | all four right | 5 | +0.030 | [+0.024, +0.035] | [+0.021, +0.039] |
| clip-b16 | matched − normal | right image | 5 | +0.028 | [+0.022, +0.033] |  |
| clip-b16 | matched − normal | right caption | 5 | +0.009 | [-0.007, +0.025] |  |
| clip-b16 | matched − normal | pairwise acc. | 5 | +0.008 | [+0.006, +0.011] |  |
| clip-b16 | matched − normal | AUROC | 5 | +0.019 | [+0.010, +0.029] |  |
| clip-b16 | matched − normal | dev retrieval | 5 | +0.002 | [-0.021, +0.025] |  |
| clip-b16 | mismatched − normal | all four right | 5 | -0.001 | [-0.011, +0.010] | [-0.010, +0.008] |
| clip-b16 | mismatched − normal | right image | 5 | -0.008 | [-0.013, -0.003] |  |
| clip-b16 | mismatched − normal | right caption | 5 | +0.003 | [-0.018, +0.023] |  |
| clip-b16 | mismatched − normal | pairwise acc. | 5 | -0.002 | [-0.007, +0.003] |  |
| clip-b16 | mismatched − normal | AUROC | 5 | -0.001 | [-0.008, +0.005] |  |
| clip-b16 | mismatched − normal | dev retrieval | 5 | +0.002 | [-0.025, +0.029] |  |
| clip-b16 | bce − normal | all four right | 5 | +0.040 | [+0.023, +0.057] | [+0.030, +0.050] |
| clip-b16 | bce − normal | right image | 5 | +0.033 | [+0.018, +0.048] |  |
| clip-b16 | bce − normal | right caption | 5 | +0.017 | [-0.008, +0.042] |  |
| clip-b16 | bce − normal | pairwise acc. | 5 | +0.012 | [+0.002, +0.022] |  |
| clip-b16 | bce − normal | AUROC | 5 | +0.035 | [+0.024, +0.046] |  |
| clip-b16 | bce − normal | dev retrieval | 5 | +0.007 | [-0.028, +0.042] |  |
| clip-b16 | matched − mismatched | all four right | 5 | +0.031 | [+0.020, +0.041] | [+0.021, +0.040] |
| clip-b16 | matched − mismatched | right image | 5 | +0.035 | [+0.028, +0.043] |  |
| clip-b16 | matched − mismatched | right caption | 5 | +0.007 | [-0.012, +0.026] |  |
| clip-b16 | matched − mismatched | pairwise acc. | 5 | +0.010 | [+0.005, +0.016] |  |
| clip-b16 | matched − mismatched | AUROC | 5 | +0.021 | [+0.013, +0.029] |  |
| clip-b16 | matched − mismatched | dev retrieval | 5 | +0.000 | [-0.027, +0.027] |  |
| clip-b16 | matched − bce | all four right | 5 | -0.010 | [-0.025, +0.005] | [-0.019, -0.001] |
| clip-b16 | matched − bce | right image | 5 | -0.005 | [-0.019, +0.009] |  |
| clip-b16 | matched − bce | right caption | 5 | -0.008 | [-0.017, +0.002] |  |
| clip-b16 | matched − bce | pairwise acc. | 5 | -0.003 | [-0.011, +0.004] |  |
| clip-b16 | matched − bce | AUROC | 5 | -0.015 | [-0.026, -0.004] |  |
| clip-b16 | matched − bce | dev retrieval | 5 | -0.005 | [-0.034, +0.024] |  |

All four right by type of detail, mean over seeds.

| model | detail | cases | none | normal | matched | mismatched | bce |
|---|---|---|---|---|---|---|---|
| biomedclip | anatomy | 365 | 0.707 | 0.721 | 0.723 | 0.718 | 0.723 |
| biomedclip | finding | 285 | 0.614 | 0.606 | 0.611 | 0.615 | 0.618 |
| biomedclip | modality | 253 | 0.945 | 0.952 | 0.952 | 0.951 | 0.955 |
| biomedclip | position | 67 | 0.537 | 0.519 | 0.519 | 0.519 | 0.493 |
| biomedclip | sequence | 38 | 0.605 | 0.611 | 0.642 | 0.621 | 0.658 |
| biomedclip | side | 200 | 0.500 | 0.537 | 0.550 | 0.530 | 0.537 |
| biomedclip | surgery | 17 | 0.412 | 0.318 | 0.294 | 0.329 | 0.318 |
| biomedclip | view | 385 | 0.787 | 0.802 | 0.826 | 0.801 | 0.836 |
| clip-b16 | anatomy | 365 | 0.241 | 0.456 | 0.474 | 0.458 | 0.464 |
| clip-b16 | finding | 285 | 0.088 | 0.270 | 0.264 | 0.279 | 0.273 |
| clip-b16 | modality | 253 | 0.534 | 0.875 | 0.885 | 0.880 | 0.893 |
| clip-b16 | position | 67 | 0.075 | 0.278 | 0.310 | 0.304 | 0.316 |
| clip-b16 | sequence | 38 | 0.079 | 0.195 | 0.226 | 0.184 | 0.242 |
| clip-b16 | side | 200 | 0.050 | 0.203 | 0.211 | 0.199 | 0.230 |
| clip-b16 | surgery | 17 | 0.059 | 0.106 | 0.165 | 0.106 | 0.153 |
| clip-b16 | view | 385 | 0.065 | 0.625 | 0.715 | 0.604 | 0.735 |
