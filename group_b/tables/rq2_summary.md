# RQ2 summary

Success = `success`  (CLIP margin: auxiliary only). 35 cases, 3 seeds, 95% CI from 1000 case-level resamples.

## 1 success

| | overlap auto | overlap cache | separate auto | separate cache |
|---|---|---|---|---|
| L1/L1_added | 94.4 [83.3, 100.0] | 94.4 [83.3, 100.0] | 78.4 [60.8, 92.2] | 78.4 [60.8, 92.2] |
| L1L2/L2_added | 83.3 [66.7, 96.3] | 83.3 [66.7, 98.1] | 76.5 [60.7, 90.2] | 76.5 [60.7, 90.2] |
| hide/L2_rebuilt | 79.6 [61.1, 94.4] | 79.6 [61.1, 94.4] | 70.6 [51.0, 88.2] | 70.6 [51.0, 88.2] |
| revise/L1_revised | 92.6 [81.5, 100.0] | 88.9 [74.1, 100.0] | 86.3 [70.6, 98.0] | 86.3 [70.6, 98.0] |
| revise/L2_rebuilt | 77.8 [59.3, 92.6] | 81.5 [61.1, 98.1] | 76.5 [60.7, 90.2] | 76.5 [60.7, 90.2] |
| hide/L1 gone | 83.3 [68.5, 96.3] | 83.3 [68.5, 96.3] | 80.4 [60.8, 98.0] | 80.4 [60.8, 98.0] |
| revise/both layers | 70.4 [50.0, 88.9] | 70.4 [48.1, 87.0] | 68.6 [49.0, 86.3] | 68.6 [49.0, 86.3] |

## 2 conditional

| | overlap auto | overlap cache | separate auto | separate cache |
|---|---|---|---|---|
| L1 kept after adding L2 (L1 had worked) | 92.2 [77.8, 100.0] (n=51) | 94.1 [84.3, 100.0] (n=51) | 97.5 [91.7, 100.0] (n=40) | 97.5 [91.7, 100.0] (n=40) |
| L1 gone after hiding (L1 had worked) | 82.4 [66.7, 96.1] (n=51) | 82.4 [66.7, 96.1] (n=51) | 75.0 [52.6, 96.8] (n=40) | 75.0 [52.6, 96.8] (n=40) |
| L2 still works after hide (L2 had worked) | 91.1 [73.5, 100.0] (n=45) | 91.1 [79.6, 100.0] (n=45) | 89.7 [76.5, 100.0] (n=39) | 89.7 [76.5, 100.0] (n=39) |
| L2 still works after revise (L2 had worked) | 88.9 [72.7, 100.0] (n=45) | 97.8 [90.7, 100.0] (n=45) | 100.0 [100.0, 100.0] (n=39) | 100.0 [100.0, 100.0] (n=39) |

## 3 L2 and hide

| | overlap auto | overlap cache | separate auto | separate cache |
|---|---|---|---|---|
| worked before and after | 75.9 [57.4, 92.6] | 75.9 [57.4, 92.6] | 68.6 [49.0, 86.3] | 68.6 [49.0, 86.3] |
| lost by the change | 7.4 [0.0, 22.2] | 7.4 [0.0, 16.7] | 7.8 [0.0, 17.6] | 7.8 [0.0, 17.6] |
| gained by the change | 3.7 [0.0, 9.3] | 3.7 [0.0, 9.3] | 2.0 [0.0, 5.9] | 2.0 [0.0, 5.9] |
| failed before and after | 13.0 [0.0, 27.8] | 13.0 [0.0, 27.8] | 21.6 [7.8, 39.2] | 21.6 [7.8, 39.2] |

## 3 L2 and revise

| | overlap auto | overlap cache | separate auto | separate cache |
|---|---|---|---|---|
| worked before and after | 74.1 [55.6, 90.7] | 81.5 [61.1, 98.1] | 76.5 [60.7, 90.2] | 76.5 [60.7, 90.2] |
| lost by the change | 9.3 [0.0, 24.1] | 1.9 [0.0, 7.4] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| gained by the change | 3.7 [0.0, 9.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| failed before and after | 13.0 [0.0, 29.6] | 16.7 [1.9, 33.3] | 23.5 [9.8, 39.3] | 23.5 [9.8, 39.3] |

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
| L1L2/L1_kept | 1.9 [0.0, 5.6] | 0.0 [0.0, 0.0] |
| L1L2/L2_added | 0.0 [-13.0, 13.0] | 0.0 [0.0, 0.0] |
| hide/L2_rebuilt | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| revise/L1_revised | -3.7 [-9.3, 0.0] | 0.0 [0.0, 0.0] |
| revise/L2_rebuilt | 3.7 [-3.7, 11.1] | 0.0 [0.0, 0.0] |

## 6 change inside layer 2 (0-255)

| | overlap auto | overlap cache | separate auto | separate cache |
|---|---|---|---|---|
| L1L2 -> hide | 41.3 [36.7, 45.3] | 35.7 [31.3, 40.1] | 26.7 [20.7, 33.7] | 26.7 [20.7, 33.7] |
| L1L2 -> revise | 40.4 [35.8, 45.1] | 4.4 [3.1, 5.8] | 1.9 [1.4, 2.4] | 1.9 [1.4, 2.4] |
