# RQ2 summary

Success = `success_vlm`. 35 cases, 3 seeds, 95% CI from 1000 case-level resamples.

## 1 success

| | overlap auto | overlap cache | separate auto | separate cache |
|---|---|---|---|---|
| L1/L1_added | 55.6 [33.3, 77.8] | 55.6 [33.3, 77.8] | 51.0 [29.4, 70.6] | 51.0 [29.4, 70.6] |
| L1L2/L2_added | 22.2 [11.1, 35.2] | 29.6 [13.0, 50.0] | 41.2 [21.6, 58.8] | 41.2 [21.6, 58.8] |
| hide/L2_rebuilt | 37.0 [18.5, 57.4] | 37.0 [18.5, 57.4] | 43.1 [23.5, 62.8] | 43.1 [23.5, 62.8] |
| revise/L1_revised | 53.7 [33.3, 75.9] | 48.1 [27.8, 68.6] | 58.8 [39.2, 78.4] | 58.8 [39.2, 78.4] |
| revise/L2_rebuilt | 29.6 [13.0, 48.1] | 29.6 [13.0, 50.0] | 49.0 [29.4, 68.6] | 49.0 [29.4, 68.6] |
| hide/L1 gone | 98.1 [94.4, 100.0] | 98.1 [94.4, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| revise/both layers | 14.8 [3.7, 29.7] | 9.3 [0.0, 22.3] | 27.5 [13.7, 45.1] | 27.5 [13.7, 45.1] |

## 2 conditional

| | overlap auto | overlap cache | separate auto | separate cache |
|---|---|---|---|---|
| L1 kept after adding L2 (L1 had worked) | 90.0 [75.0, 100.0] (n=30) | 63.3 [38.1, 87.9] (n=30) | 88.5 [74.1, 100.0] (n=26) | 88.5 [74.1, 100.0] (n=26) |
| L1 gone after hiding (L1 had worked) | 96.7 [88.9, 100.0] (n=30) | 96.7 [88.9, 100.0] (n=30) | 100.0 [100.0, 100.0] (n=26) | 100.0 [100.0, 100.0] (n=26) |
| L2 still works after hide (L2 had worked) | 66.7 [30.0, 92.3] (n=12) | 75.0 [41.7, 100.0] (n=16) | 90.5 [70.6, 100.0] (n=21) | 90.5 [70.6, 100.0] (n=21) |
| L2 still works after revise (L2 had worked) | 50.0 [11.1, 80.0] (n=12) | 87.5 [62.4, 100.0] (n=16) | 100.0 [100.0, 100.0] (n=21) | 100.0 [100.0, 100.0] (n=21) |

## 3 L2 and hide

| | overlap auto | overlap cache | separate auto | separate cache |
|---|---|---|---|---|
| worked before and after | 14.8 [3.7, 27.8] | 22.2 [7.4, 42.6] | 37.3 [17.6, 56.9] | 37.3 [17.6, 56.9] |
| lost by the change | 7.4 [1.9, 13.0] | 7.4 [0.0, 16.7] | 3.9 [0.0, 9.8] | 3.9 [0.0, 9.8] |
| gained by the change | 22.2 [9.3, 35.2] | 14.8 [3.7, 27.8] | 5.9 [0.0, 11.8] | 5.9 [0.0, 11.8] |
| failed before and after | 55.6 [35.2, 74.1] | 55.6 [35.2, 75.9] | 52.9 [33.3, 72.5] | 52.9 [33.3, 72.5] |

## 3 L2 and revise

| | overlap auto | overlap cache | separate auto | separate cache |
|---|---|---|---|---|
| worked before and after | 11.1 [1.9, 24.1] | 25.9 [9.3, 46.3] | 41.2 [21.6, 58.8] | 41.2 [21.6, 58.8] |
| lost by the change | 11.1 [3.7, 18.5] | 3.7 [0.0, 9.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| gained by the change | 18.5 [7.4, 31.5] | 3.7 [0.0, 9.3] | 7.8 [0.0, 17.6] | 7.8 [0.0, 17.6] |
| failed before and after | 59.3 [42.6, 75.9] | 66.7 [46.3, 83.3] | 51.0 [31.4, 70.6] | 51.0 [31.4, 70.6] |

## 4 LPIPS x100

| | overlap auto | overlap cache | separate auto | separate cache |
|---|---|---|---|---|
| L1L2/L2_added LPIPS_bg | 2.5 [1.9, 3.2] | 2.4 [1.8, 3.0] | 3.5 [2.8, 4.3] | 3.5 [2.8, 4.3] |
| hide/L2_rebuilt LPIPS_bg | 1.8 [1.3, 2.4] | 1.8 [1.3, 2.4] | 3.2 [2.5, 4.0] | 3.2 [2.5, 4.0] |
| revise/L2_rebuilt LPIPS_bg | 2.5 [1.9, 3.2] | 2.3 [1.8, 3.0] | 3.5 [2.8, 4.4] | 3.5 [2.8, 4.4] |
| L1L2/L1_kept LPIPS_r1_vs_L1 | 0.5 [0.3, 0.6] | 0.7 [0.5, 1.0] | 0.2 [0.1, 0.3] | 0.2 [0.1, 0.3] |
| hide/L1_absent LPIPS_r1_vs_base | 1.3 [0.8, 1.7] | 1.3 [0.8, 1.7] | 0.7 [0.4, 1.0] | 0.7 [0.4, 1.0] |

## 5 cache - auto (LPIPS x100)

| | overlap  | separate  |
|---|---|---|
| L1L2/L2_added LPIPS_bg | -0.1 [-0.2, 0.0] | 0.0 [0.0, 0.0] |
| hide/L2_rebuilt LPIPS_bg | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| revise/L2_rebuilt LPIPS_bg | -0.1 [-0.3, -0.0] | 0.0 [0.0, 0.0] |
| L1L2/L1_kept LPIPS_r1_vs_L1 | 0.2 [0.1, 0.4] | -0.0 [-0.0, 0.0] |
| hide/L1_absent LPIPS_r1_vs_base | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |

## 5 cache - auto (points)

| | overlap  | separate  |
|---|---|---|
| L1/L1_added | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| L1L2/L1_kept | -16.7 [-33.3, -3.7] | 0.0 [0.0, 0.0] |
| L1L2/L2_added | 7.4 [-5.6, 22.2] | 0.0 [0.0, 0.0] |
| hide/L2_rebuilt | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| revise/L1_revised | -5.6 [-13.0, 0.0] | 0.0 [0.0, 0.0] |
| revise/L2_rebuilt | 0.0 [-13.0, 13.0] | 0.0 [0.0, 0.0] |
