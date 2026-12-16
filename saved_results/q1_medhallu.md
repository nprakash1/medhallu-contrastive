# Results (pqa_labeled test set; thresholds chosen on dev)

| model | input | λ | seeds | dev sel. | length_matched_macro_f1 | length_matched_auroc | macro_f1 | hallucination_f1 | auroc | pairwise_accuracy | hard_hallucination_f1 | ece |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bert-base | full | 0 | 1 | 0.994 | 0.897 | 0.956 | 0.954 | 0.954 | 0.991 | 0.988 | 0.956 | 0.041 |
| bert-base | full | 0.25 | 1 | 0.994 | 0.888 | 0.956 | 0.953 | 0.953 | 0.991 | 0.987 | 0.955 | 0.042 |
| bert-base | full | 0.5 | 1 | 0.993 | 0.893 | 0.956 | 0.948 | 0.948 | 0.990 | 0.987 | 0.943 | 0.037 |
| bert-base | full | 1 | 1 | 0.993 | 0.886 | 0.954 | 0.946 | 0.945 | 0.989 | 0.987 | 0.940 | 0.040 |
| length_only | length_only | – | 1 | 0.685 | 0.512 | 0.534 | 0.710 | 0.696 | 0.740 | 0.800 | 0.701 | 0.105 |
| pubmedbert | answer_only | 0 | 1 | 0.993 | 0.888 | 0.964 | 0.955 | 0.955 | 0.993 | 0.994 | 0.957 | 0.037 |
| pubmedbert | full | 0 | 1 | 0.996 | 0.929 | 0.980 | 0.970 | 0.970 | 0.996 | 0.992 | 0.967 | 0.028 |
| pubmedbert | full | 0.25 | 1 | 0.996 | 0.921 | 0.981 | 0.968 | 0.968 | 0.996 | 0.993 | 0.965 | 0.029 |
| pubmedbert | full | 0.5 | 1 | 0.996 | 0.933 | 0.979 | 0.966 | 0.966 | 0.995 | 0.994 | 0.965 | 0.030 |
| pubmedbert | full | 1 | 1 | 0.996 | 0.925 | 0.980 | 0.966 | 0.966 | 0.995 | 0.993 | 0.965 | 0.029 |
| tfidf_lr_answer_only | answer_only | – | 1 | 0.980 | 0.856 | 0.939 | 0.915 | 0.911 | 0.980 | 0.984 | 0.907 | 0.041 |
| tfidf_lr_full | full | – | 1 | 0.982 | 0.854 | 0.937 | 0.921 | 0.918 | 0.980 | 0.983 | 0.920 | 0.043 |

## Test-time evidence ablations (models trained with full evidence)

| model | λ | no_evidence_macro_f1 | no_evidence_auroc | shuffled_evidence_macro_f1 | shuffled_evidence_auroc |
|---|---|---|---|---|---|
| bert-base | 0 | 0.941 | 0.987 | 0.952 | 0.990 |
| bert-base | 0.25 | 0.939 | 0.987 | 0.950 | 0.990 |
| bert-base | 0.5 | 0.939 | 0.987 | 0.949 | 0.991 |
| bert-base | 1 | 0.936 | 0.985 | 0.948 | 0.990 |
| pubmedbert | 0 | 0.923 | 0.979 | 0.873 | 0.987 |
| pubmedbert | 0.25 | 0.910 | 0.977 | 0.828 | 0.985 |
| pubmedbert | 0.5 | 0.849 | 0.976 | 0.895 | 0.984 |
| pubmedbert | 1 | 0.908 | 0.974 | 0.844 | 0.984 |

## Contrastive (dev-selected λ) minus standard (λ = 0), paired bootstrap over test questions

| model | input | λ | seeds | metric | contrastive | standard | diff | 95% CI | p |
|---|---|---|---|---|---|---|---|---|---|
| bert-base | full | 0.25 | 1 | length_matched_macro_f1 | 0.886 | 0.897 | -0.011 | [-0.025, +0.004] | 0.158 |
| bert-base | full | 0.25 | 1 | length_matched_auroc | 0.956 | 0.956 | -0.000 | [-0.005, +0.005] | 0.946 |
| bert-base | full | 0.25 | 1 | length_matched_pairwise_accuracy | 0.944 | 0.946 | -0.002 | [-0.021, +0.016] | 0.892 |
| bert-base | full | 0.25 | 1 | macro_f1 | 0.953 | 0.955 | -0.002 | [-0.008, +0.003] | 0.408 |
| bert-base | full | 0.25 | 1 | hallucination_f1 | 0.953 | 0.955 | -0.002 | [-0.008, +0.003] | 0.420 |
| bert-base | full | 0.25 | 1 | auroc | 0.991 | 0.991 | -0.000 | [-0.002, +0.001] | 0.524 |
| bert-base | full | 0.25 | 1 | pairwise_accuracy | 0.987 | 0.988 | -0.001 | [-0.005, +0.004] | 0.892 |
| bert-base | full | 0.25 | 1 | hard_hallucination_f1 | 0.955 | 0.956 | -0.001 | [-0.010, +0.009] | 0.856 |
| bert-base | full | 0.25 | 1 | hard_macro_f1 | 0.955 | 0.956 | -0.001 | [-0.010, +0.009] | 0.840 |
| bert-base | full | 0.25 | 1 | shuffled_evidence_auroc_drop | 0.001 | 0.001 | -0.000 | [-0.001, +0.001] | 0.748 |
| bert-base | full | 0.25 | 1 | shuffled_evidence_pairwise_drop | -0.004 | -0.004 | +0.001 | [-0.004, +0.006] | 0.718 |
| pubmedbert | full | 0.25 | 1 | length_matched_macro_f1 | 0.921 | 0.929 | -0.009 | [-0.021, +0.002] | 0.166 |
| pubmedbert | full | 0.25 | 1 | length_matched_auroc | 0.981 | 0.980 | +0.001 | [-0.002, +0.004] | 0.682 |
| pubmedbert | full | 0.25 | 1 | length_matched_pairwise_accuracy | 0.970 | 0.966 | +0.004 | [+0.000, +0.016] | 0.710 |
| pubmedbert | full | 0.25 | 1 | macro_f1 | 0.968 | 0.970 | -0.002 | [-0.007, +0.003] | 0.448 |
| pubmedbert | full | 0.25 | 1 | hallucination_f1 | 0.968 | 0.970 | -0.002 | [-0.007, +0.003] | 0.458 |
| pubmedbert | full | 0.25 | 1 | auroc | 0.996 | 0.996 | +0.000 | [-0.000, +0.001] | 0.876 |
| pubmedbert | full | 0.25 | 1 | pairwise_accuracy | 0.993 | 0.992 | +0.001 | [+0.000, +0.004] | 0.710 |
| pubmedbert | full | 0.25 | 1 | hard_hallucination_f1 | 0.965 | 0.967 | -0.002 | [-0.011, +0.007] | 0.662 |
| pubmedbert | full | 0.25 | 1 | hard_macro_f1 | 0.964 | 0.967 | -0.002 | [-0.011, +0.006] | 0.562 |
| pubmedbert | full | 0.25 | 1 | shuffled_evidence_auroc_drop | 0.010 | 0.009 | +0.002 | [+0.000, +0.003] | 0.026 |
| pubmedbert | full | 0.25 | 1 | shuffled_evidence_pairwise_drop | -0.001 | -0.001 | -0.000 | [-0.005, +0.005] | 0.942 |
