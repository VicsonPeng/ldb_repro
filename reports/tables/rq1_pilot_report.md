# RQ1 analysis (results/rq1_pilot)

success criterion: success_strict

items: 30  rows: 750  groups: attribute=18, object=6, structural=6

## Success / quality / latency per group and n (mean over alpha)

|                    |   success |   CS_L |   LPIPS_bg |   sec |
|:-------------------|----------:|-------:|-----------:|------:|
| ('attribute', 4)   |     0.033 | 21.714 |      2.894 | 0.134 |
| ('attribute', 8)   |     0.056 | 22.745 |      2.859 | 0.229 |
| ('attribute', 13)  |     0.178 | 23.8   |      3.027 | 0.349 |
| ('attribute', 18)  |     0.411 | 24.943 |      3.219 | 0.471 |
| ('attribute', 23)  |     0.556 | 26.73  |      3.191 | 0.591 |
| ('object', 4)      |     0     | 15.462 |      2.71  | 0.135 |
| ('object', 8)      |     0.033 | 17.081 |      2.704 | 0.228 |
| ('object', 13)     |     0.167 | 18.915 |      2.94  | 0.347 |
| ('object', 18)     |     0.467 | 21.867 |      3.257 | 0.468 |
| ('object', 23)     |     0.767 | 22.982 |      3.436 | 0.595 |
| ('structural', 4)  |     0.067 | 17.433 |      3.32  | 0.133 |
| ('structural', 8)  |     0.1   | 18.508 |      3.189 | 0.228 |
| ('structural', 13) |     0.2   | 19.771 |      3.264 | 0.347 |
| ('structural', 18) |     0.333 | 20.168 |      3.23  | 0.468 |
| ('structural', 23) |     0.633 | 21.832 |      3.304 | 0.585 |

## Best alpha per group and n

|                    |   success@best_alpha |   best_alpha |
|:-------------------|---------------------:|-------------:|
| ('attribute', 4)   |                0.111 |         0.75 |
| ('attribute', 8)   |                0.222 |         0.75 |
| ('attribute', 13)  |                0.333 |         0.5  |
| ('attribute', 18)  |                0.611 |         0.25 |
| ('attribute', 23)  |                0.667 |         0.25 |
| ('object', 4)      |                0     |         0.25 |
| ('object', 8)      |                0.167 |         0.5  |
| ('object', 13)     |                0.333 |         0.5  |
| ('object', 18)     |                0.833 |         0.5  |
| ('object', 23)     |                1     |         0.75 |
| ('structural', 4)  |                0.167 |         0.25 |
| ('structural', 8)  |                0.167 |         0.25 |
| ('structural', 13) |                0.333 |         0.75 |
| ('structural', 18) |                0.5   |         0.5  |
| ('structural', 23) |                0.667 |         0.25 |

![success heatmap](../fig/rq1_pilot_heatmap_success.png)

## Per-item sensitivity

never successful in the grid: 6 / 30

| group      |   min_n_median |   grid_success |    D1 |    D2 |
|:-----------|---------------:|---------------:|------:|------:|
| attribute  |           15.5 |          0.247 | 0.151 | 0.47  |
| object     |           15.5 |          0.287 | 0.154 | 0.205 |
| structural |           20.5 |          0.267 | 0.088 | 0.168 |

## Do pre-edit descriptors explain sensitivity?

- Spearman(min_n, D1) = -0.312 (p = 0.138, n = 24)
- Spearman(min_n, D2) = -0.076 (p = 0.726, n = 24)
- Kruskal-Wallis min_n ~ group: H = 0.70, p = 0.704
- Spearman(grid_success, D1) = 0.395 (p = 0.0309, n = 30)
- Spearman(grid_success, D2) = -0.231 (p = 0.22, n = 30)
- Kruskal-Wallis grid_success ~ group: H = 0.11, p = 0.947

## Logistic regression (cluster-robust by item)

```
                          Coef.  Std.Err.       z   P>|z|  [0.025   0.975]
Intercept               -4.8756    1.0035 -4.8586  0.0000 -6.8424  -2.9088
C(group)[T.object]      -0.4048    0.4364 -0.9277  0.3536 -1.2602   0.4505
C(group)[T.structural]   0.4238    0.9045  0.4685  0.6394 -1.3491   2.1967
D1                      16.4492    4.1641  3.9503  0.0001  8.2878  24.6107
D2                      -3.0738    0.8246 -3.7275  0.0002 -4.6900  -1.4576
n                        0.2521    0.0418  6.0359  0.0000  0.1703   0.3340
alpha                   -1.9824    0.4392 -4.5132  0.0000 -2.8433  -1.1215
```
