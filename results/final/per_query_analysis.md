# Per-query analysis of geometric re-ranking

Source: `results/final/vlad_k64_per_query.csv` (500 queries)

## Overall

| | Value |
|---|---:|
| mAP before re-ranking | 0.5886 |
| mAP after re-ranking | 0.6384 |
| Queries improved | 100 (20.0%) |
| Queries unchanged | 356 (71.2%) |
| Queries worse | 44 (8.8%) |
| Average AP gain of improved queries | +0.3691 |
| Average AP loss of worse queries | -0.2729 |
| Queries with perfect AP (1.0) before / after | 207 / 246 |

## By number of correct images per query

| Correct images | Queries | mAP before | mAP after | Gain | Improved | Worse |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 267 | 0.6247 | 0.6801 | +0.0554 | 30 | 13 |
| 2 | 111 | 0.6028 | 0.6498 | +0.0470 | 26 | 9 |
| 3 | 64 | 0.5455 | 0.5766 | +0.0311 | 18 | 11 |
| 4+ | 58 | 0.4428 | 0.4929 | +0.0501 | 26 | 11 |

## 10 most improved queries

| Query | Correct images | AP before | AP after | Change |
|---|---:|---:|---:|---:|
| 102100.jpg | 1 | 0.053 | 1.000 | +0.947 |
| 129900.jpg | 1 | 0.053 | 1.000 | +0.947 |
| 113300.jpg | 1 | 0.059 | 1.000 | +0.941 |
| 113700.jpg | 1 | 0.059 | 1.000 | +0.941 |
| 112800.jpg | 1 | 0.077 | 1.000 | +0.923 |
| 107300.jpg | 1 | 0.100 | 1.000 | +0.900 |
| 146700.jpg | 1 | 0.111 | 1.000 | +0.889 |
| 116200.jpg | 1 | 0.125 | 1.000 | +0.875 |
| 128500.jpg | 2 | 0.125 | 1.000 | +0.875 |
| 133100.jpg | 1 | 0.125 | 1.000 | +0.875 |

## 10 queries that got worse

| Query | Correct images | AP before | AP after | Change |
|---|---:|---:|---:|---:|
| 123500.jpg | 1 | 1.000 | 0.167 | -0.833 |
| 137200.jpg | 1 | 1.000 | 0.200 | -0.800 |
| 142300.jpg | 2 | 1.000 | 0.216 | -0.784 |
| 137900.jpg | 1 | 1.000 | 0.250 | -0.750 |
| 142200.jpg | 1 | 1.000 | 0.250 | -0.750 |
| 108600.jpg | 1 | 1.000 | 0.333 | -0.667 |
| 141500.jpg | 1 | 1.000 | 0.333 | -0.667 |
| 109100.jpg | 1 | 1.000 | 0.500 | -0.500 |
| 113800.jpg | 1 | 1.000 | 0.500 | -0.500 |
| 141300.jpg | 4 | 0.761 | 0.303 | -0.458 |
