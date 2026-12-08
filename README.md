# Image Search Using VLAD

**Course:** CSS 587 - Computer Vision  
**Students:** Nityasree Bellamkonda & Meghana Reddy Gavinolla  
**Semester:** Autumn 2026

## Project Overview

This project implements an image retrieval system using the
Vector of Locally Aggregated Descriptors (VLAD). Given a query image,
it returns the five most similar images from the INRIA Holidays dataset.

The search has two stages:

1. **VLAD retrieval (fast):** every image is one vector; the whole
   database is ranked by similarity to the query.
2. **Geometric re-ranking (careful):** the top candidates are checked with
   SIFT matching + RANSAC and re-ranked by the number of geometrically
   consistent matches (inliers).

## Research Paper

H. Jégou, M. Douze, C. Schmid, and P. Pérez, "Aggregating Local Descriptors
into a Compact Image Representation," CVPR 2010 (extended in IEEE TPAMI 2012).

## Pipeline

    Images -> SIFT (cached) -> k-means vocabulary -> VLAD encoding
           -> power + L2 normalization -> ranking -> geometric re-ranking -> top 5

## Code Structure

| File | What it does |
|---|---|
| `src/HolidaysDataset.*` | Lists Holidays images; queries and ground truth come from the file names |
| `src/FeatureExtractor.*` | SIFT (images resized to 1024 px), RootSIFT option, on-disk feature cache |
| `src/Codebook.*` | k-means visual vocabulary; nearest visual word for each descriptor |
| `src/Encoders.*` | `VLADEncoder` (residual sums, power and intra-normalization, L2) and `BowEncoder` (tf-idf baseline) |
| `src/Retrieval.*` | `ImageIndex` (all vectors in one matrix, ranking) and `Evaluator` (mAP, precision@5) |
| `src/GeometricVerifier.*` | Ratio-test matching, RANSAC (homography or fundamental matrix), scoring, re-ranking, match drawing |
| `apps/vlad_search.cpp` | Main program: `extract`, `vocab`, `evaluate`, `search` |
| `apps/verify_pair.cpp` | Tests the verifier on image pairs |
| `apps/eval_verifier.cpp` | Evaluates the verifier on Holidays (pair test, threshold tuning, simulated shortlist) |
| `src/main.cpp` | First SIFT test on the sample image (`sift_demo`) |

## Build

On macOS with Homebrew OpenCV:

    cmake -S . -B build
    cmake --build build

If OpenCV is installed elsewhere, add `-DOpenCV_DIR=<path to lib/cmake/opencv4>`
to the first command.

## Data

Download the INRIA Holidays images (`jpg1.tar.gz` and `jpg2.tar.gz`) from
https://lear.inrialpes.fr/~jegou/data.php.html and extract them so the images
are in `data/holidays/jpg/` (this folder is not committed).

    mkdir -p data/holidays
    tar -xzf jpg1.tar.gz -C data/holidays
    tar -xzf jpg2.tar.gz -C data/holidays

## Running

    # 1. SIFT for all images (cached in cache/, done once)
    ./build/vlad_search extract  --images data/holidays/jpg

    # 2. Visual vocabulary (K = 64)
    ./build/vlad_search vocab    --images data/holidays/jpg --k 64

    # 3. Evaluation: mAP and precision@5
    ./build/vlad_search evaluate --images data/holidays/jpg --vocab cache/vocab_k64.yml
    ./build/vlad_search evaluate --images data/holidays/jpg --vocab cache/vocab_k64.yml --rerank 20

    # 4. Search with a result grid (green = correct, red = wrong)
    ./build/vlad_search search   --images data/holidays/jpg --vocab cache/vocab_k64.yml --query 100000.jpg --rerank 20

Useful options: `--method bow` (Bag-of-Words baseline), `--power 1` (turn off
power normalization), `--rootsift`, `--intra`, `--train-images DIR` (learn the
vocabulary on a separate image set), `--csv FILE` (per-query results).
See the top of `apps/vlad_search.cpp` for the full list.

## Experiments

| Experiment | Command |
|---|---|
| VLAD vs. Bag-of-Words | `evaluate ... --method vlad` vs. `--method bow` (with a larger K for BoW) |
| Vocabulary size | `vocab --k 16 / 32 / 64 / 128 / 256`, then `evaluate` |
| Power normalization | `evaluate ... --power 1` vs. default `0.5` |
| RootSIFT, intra-normalization | `vocab ... --rootsift` + `evaluate ... --rootsift`, and `--intra` |
| Geometric re-ranking | `evaluate ... --rerank 20` (precision@5 and mAP before vs. after) |
| Verifier settings | `./build/eval_verifier --images data/holidays/jpg --queries 100` |

## Results So Far

### SIFT on the sample image

616 keypoints, descriptor matrix 616 x 128.

![SIFT Keypoints](results/sift_keypoints.jpg)

### Geometric verification self-test

A warped copy of the sample image: 243 good matches, 227 inliers (accepted).
An unrelated image: 1 match, 0 inliers (rejected).

![Geometric verification self-test](results/selftest_same.jpg)

## Progress Log

See [`docs/progress.md`](docs/progress.md).

## Final Evaluation

The final evaluation uses the complete INRIA Holidays dataset
containing 1,491 images and 500 queries. The visual vocabulary
is trained separately using 2,020 Caltech-101 images.

### Main Results

| Method | mAP | Precision@5 |
|---|---:|---:|
| VLAD (K=64) | 58.86% | 21.76% |
| VLAD + Homography | 63.84% | 23.60% |
| VLAD + Fundamental Matrix | 66.57% | 24.64% |
| RootSIFT + VLAD + Homography | 66.18% | 24.76% |
| VLAD + Ratio-weighted Homography | 62.51% | 23.20% |

Geometric verification improves overall retrieval accuracy.
The fundamental matrix achieves the highest mAP among the
tested configurations.

### Reproducing the Experiments

Download and extract the Holidays and Caltech-101 datasets.
Place the Caltech-101 category folders inside
`data/raw/caltech/101_ObjectCategories/`.

```bash
python3 scripts/prepare_training.py

./build/vlad_search extract --images data/holidays/jpg --cache cache/final

./build/vlad_search vocab --images data/holidays/jpg --train-images data/raw/training --cache cache/final --k 64 --sample 100000

mkdir -p results/final

./build/vlad_search evaluate --images data/holidays/jpg --cache cache/final --vocab cache/final/vocab_k64.yml --rerank 20 --csv results/final/vlad_k64_per_query.csv | tee results/final/vlad_k64_rerank20.txt

bash scripts/run_final_experiments.sh

python3 scripts/summarize_final.py
python3 scripts/generate_examples.py
```

### Experimental Results

- [Complete Results](results/final/summary.md)
- [Results CSV](results/final/summary.csv)
- [Per-query Evaluation](results/final/vlad_k64_per_query.csv)

### Vocabulary Size Comparison

![Vocabulary Comparison](results/final/vocabulary_comparison.png)

### Retrieval Method Comparison

![Method Comparison](results/final/method_comparison.png)

### Accuracy and Runtime Trade-off

![Reranking Trade-off](results/final/reranking_tradeoff.png)

### Successful Retrieval Example

![Improved Retrieval](results/final/comparison_improved.png)

### Failure Case

![Failure Case](results/final/comparison_failure.png)

### Geometric Feature Matching

![Geometric Matches](results/final/geometric_matches.jpg)

### External Query Demonstration

The system also supports query images outside the indexed dataset.
This example uses a cropped version of a Holidays image to
demonstrate external query functionality.

![External Query](results/final/external_query_result.jpg)