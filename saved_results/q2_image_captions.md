# Image-caption results

2933 BiVLC test cases, mean ± SD over seeds. Primary metric: all four right (chance 0.167).

| model | training | seeds | all four right | right image | right caption | pairwise acc. | AUROC | dev retrieval |
|---|---|---|---|---|---|---|---|---|
| clip-b16 | none | | 0.514 | 0.542 | 0.776 | 0.822 | 0.730 | 0.506 |
| clip-b16 | normal | 5 | 0.625 ± 0.005 | 0.649 ± 0.003 | 0.834 ± 0.002 | 0.866 ± 0.001 | 0.800 ± 0.001 | 0.640 ± 0.004 |
| clip-b16 | normal + matched ranking | 5 | 0.683 ± 0.003 | 0.704 ± 0.002 | 0.870 ± 0.004 | 0.889 ± 0.001 | 0.831 ± 0.001 | 0.624 ± 0.003 |
| clip-b16 | normal + mismatched ranking | 5 | 0.629 ± 0.004 | 0.653 ± 0.003 | 0.834 ± 0.003 | 0.867 ± 0.001 | 0.801 ± 0.001 | 0.642 ± 0.004 |
| clip-b16 | normal + yes/no on matched pairs | 5 | 0.677 ± 0.001 | 0.698 ± 0.002 | 0.870 ± 0.002 | 0.887 ± 0.001 | 0.853 ± 0.001 | 0.610 ± 0.004 |
| clip-b32 | none | | 0.491 | 0.525 | 0.759 | 0.815 | 0.727 | 0.508 |
| clip-b32 | normal | 5 | 0.600 ± 0.004 | 0.629 ± 0.003 | 0.821 ± 0.004 | 0.858 ± 0.002 | 0.789 ± 0.003 | 0.610 ± 0.006 |
| clip-b32 | normal + matched ranking | 5 | 0.656 ± 0.004 | 0.688 ± 0.005 | 0.858 ± 0.002 | 0.882 ± 0.002 | 0.826 ± 0.002 | 0.591 ± 0.006 |
| clip-b32 | normal + mismatched ranking | 5 | 0.600 ± 0.007 | 0.627 ± 0.006 | 0.822 ± 0.002 | 0.858 ± 0.002 | 0.788 ± 0.003 | 0.610 ± 0.009 |
| clip-b32 | normal + yes/no on matched pairs | 5 | 0.662 ± 0.003 | 0.687 ± 0.004 | 0.861 ± 0.004 | 0.883 ± 0.001 | 0.847 ± 0.001 | 0.580 ± 0.008 |
| laion-b32 | none | | 0.494 | 0.513 | 0.814 | 0.825 | 0.754 | 0.553 |
| laion-b32 | normal | 5 | 0.623 ± 0.004 | 0.651 ± 0.004 | 0.833 ± 0.001 | 0.867 ± 0.001 | 0.798 ± 0.002 | 0.610 ± 0.006 |
| laion-b32 | normal + matched ranking | 5 | 0.671 ± 0.003 | 0.700 ± 0.005 | 0.865 ± 0.007 | 0.887 ± 0.001 | 0.832 ± 0.002 | 0.589 ± 0.005 |
| laion-b32 | normal + mismatched ranking | 5 | 0.623 ± 0.005 | 0.650 ± 0.005 | 0.837 ± 0.003 | 0.868 ± 0.001 | 0.799 ± 0.001 | 0.610 ± 0.004 |
| laion-b32 | normal + yes/no on matched pairs | 5 | 0.671 ± 0.005 | 0.695 ± 0.004 | 0.864 ± 0.004 | 0.885 ± 0.001 | 0.854 ± 0.002 | 0.576 ± 0.008 |

Differences between runs with the same seed, with 95% CIs across seeds.

| model | comparison | metric | seeds | difference | 95% CI |
|---|---|---|---|---|---|
| clip-b16 | matched − normal | all four right | 5 | +0.058 | [+0.051, +0.065] |
| clip-b16 | matched − normal | right image | 5 | +0.055 | [+0.052, +0.059] |
| clip-b16 | matched − normal | right caption | 5 | +0.037 | [+0.030, +0.043] |
| clip-b16 | matched − normal | pairwise acc. | 5 | +0.023 | [+0.021, +0.026] |
| clip-b16 | matched − normal | AUROC | 5 | +0.032 | [+0.029, +0.034] |
| clip-b16 | matched − normal | dev retrieval | 5 | -0.017 | [-0.022, -0.011] |
| clip-b16 | mismatched − normal | all four right | 5 | +0.004 | [-0.001, +0.009] |
| clip-b16 | mismatched − normal | right image | 5 | +0.004 | [-0.001, +0.009] |
| clip-b16 | mismatched − normal | right caption | 5 | +0.000 | [-0.003, +0.004] |
| clip-b16 | mismatched − normal | pairwise acc. | 5 | +0.001 | [+0.000, +0.002] |
| clip-b16 | mismatched − normal | AUROC | 5 | +0.001 | [-0.000, +0.002] |
| clip-b16 | mismatched − normal | dev retrieval | 5 | +0.001 | [-0.006, +0.008] |
| clip-b16 | bce − normal | all four right | 5 | +0.052 | [+0.047, +0.058] |
| clip-b16 | bce − normal | right image | 5 | +0.049 | [+0.046, +0.052] |
| clip-b16 | bce − normal | right caption | 5 | +0.036 | [+0.032, +0.040] |
| clip-b16 | bce − normal | pairwise acc. | 5 | +0.021 | [+0.019, +0.023] |
| clip-b16 | bce − normal | AUROC | 5 | +0.054 | [+0.052, +0.056] |
| clip-b16 | bce − normal | dev retrieval | 5 | -0.031 | [-0.035, -0.026] |
| clip-b16 | matched − mismatched | all four right | 5 | +0.054 | [+0.050, +0.059] |
| clip-b16 | matched − mismatched | right image | 5 | +0.051 | [+0.049, +0.054] |
| clip-b16 | matched − mismatched | right caption | 5 | +0.036 | [+0.030, +0.043] |
| clip-b16 | matched − mismatched | pairwise acc. | 5 | +0.022 | [+0.021, +0.024] |
| clip-b16 | matched − mismatched | AUROC | 5 | +0.031 | [+0.029, +0.033] |
| clip-b16 | matched − mismatched | dev retrieval | 5 | -0.018 | [-0.024, -0.012] |
| clip-b16 | matched − bce | all four right | 5 | +0.006 | [+0.002, +0.010] |
| clip-b16 | matched − bce | right image | 5 | +0.006 | [+0.003, +0.009] |
| clip-b16 | matched − bce | right caption | 5 | +0.000 | [-0.004, +0.005] |
| clip-b16 | matched − bce | pairwise acc. | 5 | +0.003 | [+0.001, +0.004] |
| clip-b16 | matched − bce | AUROC | 5 | -0.022 | [-0.023, -0.021] |
| clip-b16 | matched − bce | dev retrieval | 5 | +0.014 | [+0.008, +0.020] |
| clip-b32 | matched − normal | all four right | 5 | +0.056 | [+0.049, +0.063] |
| clip-b32 | matched − normal | right image | 5 | +0.059 | [+0.050, +0.067] |
| clip-b32 | matched − normal | right caption | 5 | +0.036 | [+0.030, +0.043] |
| clip-b32 | matched − normal | pairwise acc. | 5 | +0.024 | [+0.020, +0.028] |
| clip-b32 | matched − normal | AUROC | 5 | +0.038 | [+0.033, +0.043] |
| clip-b32 | matched − normal | dev retrieval | 5 | -0.019 | [-0.023, -0.015] |
| clip-b32 | mismatched − normal | all four right | 5 | -0.001 | [-0.005, +0.004] |
| clip-b32 | mismatched − normal | right image | 5 | -0.002 | [-0.008, +0.004] |
| clip-b32 | mismatched − normal | right caption | 5 | +0.000 | [-0.003, +0.004] |
| clip-b32 | mismatched − normal | pairwise acc. | 5 | -0.000 | [-0.003, +0.002] |
| clip-b32 | mismatched − normal | AUROC | 5 | -0.001 | [-0.006, +0.005] |
| clip-b32 | mismatched − normal | dev retrieval | 5 | -0.001 | [-0.013, +0.011] |
| clip-b32 | bce − normal | all four right | 5 | +0.062 | [+0.056, +0.068] |
| clip-b32 | bce − normal | right image | 5 | +0.058 | [+0.051, +0.066] |
| clip-b32 | bce − normal | right caption | 5 | +0.040 | [+0.031, +0.048] |
| clip-b32 | bce − normal | pairwise acc. | 5 | +0.025 | [+0.021, +0.028] |
| clip-b32 | bce − normal | AUROC | 5 | +0.059 | [+0.055, +0.063] |
| clip-b32 | bce − normal | dev retrieval | 5 | -0.031 | [-0.038, -0.023] |
| clip-b32 | matched − mismatched | all four right | 5 | +0.057 | [+0.048, +0.065] |
| clip-b32 | matched − mismatched | right image | 5 | +0.061 | [+0.051, +0.070] |
| clip-b32 | matched − mismatched | right caption | 5 | +0.036 | [+0.032, +0.040] |
| clip-b32 | matched − mismatched | pairwise acc. | 5 | +0.024 | [+0.022, +0.027] |
| clip-b32 | matched − mismatched | AUROC | 5 | +0.038 | [+0.034, +0.043] |
| clip-b32 | matched − mismatched | dev retrieval | 5 | -0.018 | [-0.026, -0.010] |
| clip-b32 | matched − bce | all four right | 5 | -0.006 | [-0.009, -0.003] |
| clip-b32 | matched − bce | right image | 5 | +0.000 | [-0.003, +0.004] |
| clip-b32 | matched − bce | right caption | 5 | -0.003 | [-0.009, +0.002] |
| clip-b32 | matched − bce | pairwise acc. | 5 | -0.001 | [-0.002, +0.001] |
| clip-b32 | matched − bce | AUROC | 5 | -0.021 | [-0.024, -0.018] |
| clip-b32 | matched − bce | dev retrieval | 5 | +0.012 | [+0.008, +0.016] |
| laion-b32 | matched − normal | all four right | 5 | +0.049 | [+0.043, +0.054] |
| laion-b32 | matched − normal | right image | 5 | +0.049 | [+0.041, +0.058] |
| laion-b32 | matched − normal | right caption | 5 | +0.032 | [+0.024, +0.040] |
| laion-b32 | matched − normal | pairwise acc. | 5 | +0.020 | [+0.019, +0.022] |
| laion-b32 | matched − normal | AUROC | 5 | +0.034 | [+0.030, +0.038] |
| laion-b32 | matched − normal | dev retrieval | 5 | -0.021 | [-0.029, -0.013] |
| laion-b32 | mismatched − normal | all four right | 5 | +0.000 | [-0.006, +0.006] |
| laion-b32 | mismatched − normal | right image | 5 | -0.000 | [-0.008, +0.007] |
| laion-b32 | mismatched − normal | right caption | 5 | +0.004 | [+0.002, +0.007] |
| laion-b32 | mismatched − normal | pairwise acc. | 5 | +0.001 | [-0.000, +0.003] |
| laion-b32 | mismatched − normal | AUROC | 5 | +0.001 | [-0.001, +0.003] |
| laion-b32 | mismatched − normal | dev retrieval | 5 | -0.000 | [-0.005, +0.004] |
| laion-b32 | bce − normal | all four right | 5 | +0.048 | [+0.036, +0.060] |
| laion-b32 | bce − normal | right image | 5 | +0.044 | [+0.035, +0.053] |
| laion-b32 | bce − normal | right caption | 5 | +0.031 | [+0.025, +0.037] |
| laion-b32 | bce − normal | pairwise acc. | 5 | +0.018 | [+0.016, +0.020] |
| laion-b32 | bce − normal | AUROC | 5 | +0.056 | [+0.052, +0.060] |
| laion-b32 | bce − normal | dev retrieval | 5 | -0.034 | [-0.045, -0.023] |
| laion-b32 | matched − mismatched | all four right | 5 | +0.049 | [+0.040, +0.057] |
| laion-b32 | matched − mismatched | right image | 5 | +0.050 | [+0.042, +0.057] |
| laion-b32 | matched − mismatched | right caption | 5 | +0.028 | [+0.022, +0.034] |
| laion-b32 | matched − mismatched | pairwise acc. | 5 | +0.019 | [+0.017, +0.021] |
| laion-b32 | matched − mismatched | AUROC | 5 | +0.033 | [+0.031, +0.035] |
| laion-b32 | matched − mismatched | dev retrieval | 5 | -0.021 | [-0.028, -0.013] |
| laion-b32 | matched − bce | all four right | 5 | +0.001 | [-0.007, +0.008] |
| laion-b32 | matched − bce | right image | 5 | +0.005 | [-0.001, +0.010] |
| laion-b32 | matched − bce | right caption | 5 | +0.001 | [-0.005, +0.007] |
| laion-b32 | matched − bce | pairwise acc. | 5 | +0.002 | [+0.001, +0.003] |
| laion-b32 | matched − bce | AUROC | 5 | -0.022 | [-0.024, -0.019] |
| laion-b32 | matched − bce | dev retrieval | 5 | +0.013 | [+0.005, +0.022] |
