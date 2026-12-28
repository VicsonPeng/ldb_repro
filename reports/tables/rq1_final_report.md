# RQ1 analysis (results/rq1_final)

success criterion: success_strict

items: 200  rows: 5000  groups: attribute=96, object=72, structural=32

## Success / quality / latency per group and n (mean over alpha)

|                    |   success |   CS_L |   LPIPS_bg |   sec |
|:-------------------|----------:|-------:|-----------:|------:|
| ('attribute', 4)   |     0.029 | 19.881 |      3.395 | 0.135 |
| ('attribute', 8)   |     0.077 | 20.877 |      3.396 | 0.231 |
| ('attribute', 13)  |     0.142 | 21.661 |      3.603 | 0.353 |
| ('attribute', 18)  |     0.285 | 22.654 |      3.816 | 0.474 |
| ('attribute', 23)  |     0.467 | 23.869 |      3.776 | 0.594 |
| ('object', 4)      |     0.039 | 17.541 |      3.491 | 0.136 |
| ('object', 8)      |     0.147 | 18.593 |      3.531 | 0.234 |
| ('object', 13)     |     0.283 | 20.019 |      3.803 | 0.357 |
| ('object', 18)     |     0.447 | 21.452 |      4.031 | 0.477 |
| ('object', 23)     |     0.6   | 22.751 |      3.882 | 0.598 |
| ('structural', 4)  |     0.025 | 19.291 |      3.291 | 0.135 |
| ('structural', 8)  |     0.1   | 20.476 |      3.259 | 0.232 |
| ('structural', 13) |     0.194 | 21.005 |      3.353 | 0.352 |
| ('structural', 18) |     0.388 | 21.53  |      3.491 | 0.475 |
| ('structural', 23) |     0.556 | 22.183 |      3.44  | 0.595 |

## Best alpha per group and n

|                    |   success@best_alpha |   best_alpha |
|:-------------------|---------------------:|-------------:|
| ('attribute', 4)   |                0.042 |         0.5  |
| ('attribute', 8)   |                0.177 |         0.75 |
| ('attribute', 13)  |                0.198 |         0.5  |
| ('attribute', 18)  |                0.375 |         0.75 |
| ('attribute', 23)  |                0.521 |         0.5  |
| ('object', 4)      |                0.069 |         0.75 |
| ('object', 8)      |                0.208 |         0.75 |
| ('object', 13)     |                0.361 |         0.5  |
| ('object', 18)     |                0.597 |         0.25 |
| ('object', 23)     |                0.694 |         0.25 |
| ('structural', 4)  |                0.094 |         0.75 |
| ('structural', 8)  |                0.281 |         0.75 |
| ('structural', 13) |                0.312 |         0.75 |
| ('structural', 18) |                0.5   |         0.5  |
| ('structural', 23) |                0.656 |         0.5  |

![success heatmap](../fig/rq1_final_heatmap_success.png)

## Per-item sensitivity

never successful in the grid: 39 / 200

| group      |   min_n_median |   grid_success |    D1 |    D2 |
|:-----------|---------------:|---------------:|------:|------:|
| attribute  |           18   |          0.2   | 0.144 | 0.303 |
| object     |           15.5 |          0.303 | 0.171 | 0.228 |
| structural |           13   |          0.252 | 0.087 | 0.315 |

## Do pre-edit descriptors explain sensitivity?

- Spearman(min_n, D1) = -0.040 (p = 0.615, n = 161)
- Spearman(min_n, D2) = 0.203 (p = 0.00995, n = 161)
- Kruskal-Wallis min_n ~ group: H = 1.47, p = 0.48
- Spearman(grid_success, D1) = 0.085 (p = 0.229, n = 200)
- Spearman(grid_success, D2) = -0.219 (p = 0.00185, n = 200)
- Kruskal-Wallis grid_success ~ group: H = 7.62, p = 0.0222

## Logistic regression (cluster-robust by item)

```
                         Coef.  Std.Err.        z   P>|z|  [0.025  0.975]
Intercept              -3.3772    0.3494  -9.6651  0.0000 -4.0621 -2.6924
C(group)[T.object]      0.4994    0.2246   2.2233  0.0262  0.0591  0.9396
C(group)[T.structural]  0.5128    0.2805   1.8281  0.0675 -0.0370  1.0626
D1                      2.3619    1.5275   1.5463  0.1220 -0.6319  5.3557
D2                     -2.0060    0.4199  -4.7775  0.0000 -2.8290 -1.1831
n                       0.1728    0.0098  17.6622  0.0000  0.1536  0.1920
alpha                  -0.6121    0.1420  -4.3112  0.0000 -0.8904 -0.3338
```
