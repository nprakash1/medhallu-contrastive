# VitaminC shortcut checks

Trained on all training pairs. 0.5 is chance on both metrics.

| baseline | real AUROC | real pair acc. | synthetic AUROC | synthetic pair acc. |
|---|---|---|---|---|
| claim only (TF-IDF) | 0.500 | 0.500 | 0.500 | 0.500 |
| passage only (TF-IDF) | 0.500 | 0.500 | 0.500 | 0.500 |
| passage length only | 0.500 | 0.500 | 0.500 | 0.500 |
| claim + passage, no interaction (TF-IDF) | 0.500 | 0.500 | 0.500 | 0.500 |
| word and number overlap | 0.598 | 0.670 | 0.658 | 0.707 |

# Truncation

| split | pairs | limit | median tokens | 99th pct. | evidence shortened | any text cut | % |
|---|---|---|---|---|---|---|---|
| vitaminc/train | 70388 | 256 | 50 | 124 | 8 | 8 | 0.01 |
| vitaminc/dev | 2000 | 256 | 50 | 125 | 2 | 2 | 0.10 |
| vitaminc/test | 9838 | 256 | 50 | 117 | 2 | 2 | 0.02 |
| medhallu/train | 8099 | 512 | 350 | 627 | 367 | 394 | 4.86 |
| medhallu/dev | 900 | 512 | 344 | 576 | 30 | 34 | 3.78 |
| medhallu/test | 1000 | 512 | 347 | 591 | 39 | 39 | 3.90 |
