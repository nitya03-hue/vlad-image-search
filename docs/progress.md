# Project Progress Log

## November 16, 2026

### Completed

- Set up the VLAD image search project in VS Code.
- Configured CMake and OpenCV 4.5.5.
- Implemented image loading and grayscale conversion.
- Implemented SIFT keypoint detection and descriptor extraction.
- Tested the implementation using a sample photograph.

### Results

- Keypoints detected: 616
- Descriptor matrix: 616 x 128
- Output: results/sift_keypoints.jpg

### Next Steps

1. Process multiple images.
2. Collect SIFT descriptors for clustering.
3. Implement k-means to generate a visual vocabulary.
4. Begin VLAD encoding.

## November 23, 2026

### Completed

- Implemented the `GeometricVerifier` class for stage 2 (re-ranking):
  - Descriptor matching with `knnMatch` (k = 2) and Lowe's ratio test (0.75).
  - Model fitting with RANSAC: `cv::findHomography` by default, `cv::findFundamentalMat` as an option for 3D scenes.
  - Score = number of inliers when the model is valid (at least 8 inliers).
  - Re-ranking of candidates with a stable sort, so ties keep their VLAD order.
  - Visualization of matches (inliers green, outliers red).
- Added the `verify_pair` test program with three modes: `selftest`, `pair`, `rerank`.
- Added CMake targets `geometric_verifier` (library) and `verify_pair` (program).

### Results

| Test | Good matches | Inliers | Decision |
|---|---|---|---|
| Sample image vs. warped copy (15° rotation, 0.8 scale, perspective) | 243 | 227 | Accepted |
| Sample image vs. unrelated texture | 1 | 0 | Rejected |

- Re-ranking test: the unrelated image was placed first (as if VLAD got it wrong); after re-ranking, the correct image moved to rank 1.
- Output images: `results/selftest_same.jpg`, `results/selftest_unrelated.jpg`.

### Next Steps

1. Run `verify_pair` on real Holidays pairs (same scene and different scenes).
2. Tune the ratio threshold and RANSAC threshold.
3. Compare homography vs. fundamental matrix.
4. Connect the verifier to the VLAD top-20 list after VLAD encoding is ready.

## December 1, 2026

### Completed

- Built the full retrieval pipeline in C++ / OpenCV:
  - `HolidaysDataset`: loads Holidays; queries and correct matches come from the file names.
  - `FeatureExtractor`: SIFT on images resized to 1024 px (up to 2,000 keypoints), RootSIFT option, and a binary on-disk cache so SIFT runs only once per image.
  - `Codebook`: k-means visual vocabulary (k-means++ init) on sampled descriptors; nearest-word assignment.
  - `VLADEncoder`: residual sums per visual word, power normalization (alpha = 0.5), optional intra-normalization, L2 normalization.
  - `BowEncoder`: tf-idf Bag-of-Words baseline.
  - `ImageIndex` and `Evaluator`: ranking of the whole database, mAP and precision@5 with the Holidays protocol (the query is removed from its own results).
  - Geometric re-ranking of the VLAD top R plugged into evaluation and search.
- New main program `vlad_search` with `extract`, `vocab`, `evaluate` and `search` commands (`search` saves a result grid: green = correct, red = wrong).
- Added `eval_verifier` to test the verifier on Holidays pairs and tune its settings.
- Reorganized CMake: one core library (`vlad_core`) shared by all programs.

### Testing

- Checked every command end to end on a small synthetic dataset (30 scenes, 74 images,
  vocabulary learned on a separate set of 15 images). Power normalization raised mAP from
  0.81 to 1.00 there, and VLAD (K = 16) beat BoW (K = 200, mAP 0.74). These numbers only
  confirm the code works; the real results will come from Holidays.

### Next Steps

1. Run `extract`, `vocab` and `evaluate` on the full Holidays dataset.
2. Experiments: VLAD vs. BoW, K = 16 to 256, power normalization on/off, RootSIFT, intra-normalization.
3. Geometric re-ranking of the top 20: precision@5 and mAP before vs. after, added time.
4. Result figures and the demo video.

## December 1, 2026 (evening): first results on Holidays

Dataset: first part of INRIA Holidays (jpg1): 812 images, 300 queries. SIFT on images
resized to 1024 px (average 1,767 keypoints). The vocabulary was learned on the same images
(no separate training set yet), so numbers are somewhat optimistic.

| Method | mAP | precision@5 |
|---|---|---|
| BoW, K = 64 | 0.455 | 0.158 |
| BoW, K = 1000 | 0.597 | 0.201 |
| VLAD, K = 64 (power + L2) | 0.684 | 0.230 |
| VLAD, K = 64, no power normalization | 0.656 | 0.226 |
| VLAD, K = 64 + intra-normalization | 0.694 | 0.238 |
| VLAD, K = 64 + RootSIFT | 0.703 | 0.239 |
| VLAD, K = 64 + geometric re-ranking (top 20) | 0.752 | 0.249 |
| VLAD, K = 64 + RootSIFT + geometric re-ranking | 0.776 | 0.261 |

VLAD vocabulary size: K = 16: 0.637, 32: 0.674, 64: 0.684, 128: 0.708, 256: 0.725 mAP.

Findings:
- VLAD clearly beats Bag-of-Words, even BoW with a 1,000-word vocabulary.
- Larger vocabularies help, at the cost of memory (8 KB to 128 KB per image).
- Power normalization adds 2.8 mAP points.
- Geometric re-ranking of the top 20 adds 6.8 mAP points for about 150 ms per query (VLAD search alone takes about 0.2 ms).
- Best setting so far: RootSIFT + VLAD (K = 64) + re-ranking, mAP 0.776.

Next steps:
1. Finish downloading jpg2 and re-run all experiments on the full 1,491 images.
2. Learn the vocabulary on a separate image set.
3. Result figures and demo video.


## December 7, 2026

**Contributor: Nityasree Bellamkonda**

### Dataset Preparation and Feature Extraction

- Downloaded and extracted both parts of the INRIA Holidays dataset.
- Verified the complete dataset of 1,491 images and 500 queries.
- Downloaded Caltech-101 for independent vocabulary training.
- Prepared a separate training dataset of 2,020 images using reproducible random sampling across 101 object categories.
- Extracted and cached SIFT descriptors for the complete Holidays dataset.
- Trained the visual vocabularies using independent training images to avoid training on the evaluation dataset.

### Implementation and Improvements

- Integrated configurable homography and fundamental matrix estimation into the main retrieval pipeline
- Implemented optional inlier-ratio-weighted scoring.
- Updated the command-line interface to support the new verification options.
- Extended the retrieval pipeline to accept external query images.
- Updated the search visualization to handle external images without known ground-truth labels.
- Rebuilt and tested the modified C++ implementation using CMake and OpenCV.

### Experimental Evaluation

- Repeated the preliminary experiments on the complete Holidays dataset.
- Evaluated VLAD vocabulary sizes of 16, 32, 64, 128, and 256.
- Compared VLAD against Bag-of-Words with vocabulary sizes of 64 and 1,000.
- Evaluated the effects of power normalization and intra-normalization.
- Compared standard SIFT and RootSIFT descriptors.
- Compared homography and fundamental matrix-based geometric verification.
- Evaluated inlier-count and inlier-ratio-weighted scoring.
- Compared re-ranking depths of 5, 10, 20, and 50 candidates.
- Recorded mAP, precision@5, search time, re-ranking time, and vector size.
- Saved individual query results for further performance analysis.

### Automation and Reproducibility

- Added `prepare_training.py` for reproducible training dataset preparation.
- Added `run_final_experiments.sh` to automate experimental evaluation.
- Added `summarize_final.py` to consolidate results and generate graphs.
- Added `generate_examples.py` to identify and visualize successful and unsuccessful re-ranking cases.
- Organized final experimental outputs separately from preliminary results.

### Visualization and Testing

- Generated vocabulary size comparison graphs.
- Generated retrieval accuracy comparison graphs.
- Generated accuracy versus runtime trade-off graphs.
- Created before-and-after retrieval comparisons.
- Identified successful retrieval improvements and failure cases.
- Visualized geometrically consistent and inconsistent feature matches.
- Tested external query functionality using a cropped dataset image.
- Verified generated images, CSV files, and experimental outputs.

### Key Findings

- Baseline VLAD achieved 58.86% mAP.
- Homography re-ranking improved mAP to 63.84%.
- Fundamental matrix re-ranking achieved 66.57% mAP, an improvement of 7.71 percentage points over baseline VLAD.
- RootSIFT with geometric verification achieved 66.18% mAP.
- Increasing re-ranking depth from 5 to 50 improved mAP from 61.28% to 66.08%, with additional computational cost.
- Inlier-ratio-weighted scoring performed worse than inlier-count scoring in the tested configuration.
- Selected failure cases demonstrated that geometric verification does not improve every individual query.

### Documentation

- Updated the README with final evaluation results.
- Documented the independent vocabulary training procedure.
- Added experiment reproduction instructions and result visualizations.
- Recorded implementation changes and experimental observations.

### Next Steps

- Complete resource and AI usage documentation.
- Record the demonstration video.
- Prepare the final report.
## December 10, 2026

### Completed

- Added `scripts/analyze_per_query.py`, a per-query analysis of geometric re-ranking. It reads the
  per-query CSV from `vlad_search evaluate --csv` and reports how many queries improved, got worse
  or stayed the same, the gain by number of correct images, and the most improved and worst queries.
- Generated `results/final/per_query_analysis.md` and `results/final/per_query_ap_change.png`
  (VLAD K = 64, homography re-ranking of the top 20, full Holidays dataset).
- Removed stray backup files from `results/final/` and added `*~` to `.gitignore`.

### Findings

- Re-ranking improved 100 of 500 queries (20%), left 356 unchanged (71%) and made 44 worse (8.8%).
- When it helps, the gain is large: +0.37 AP on average, often moving the correct image from
  rank 10-20 to rank 1. The number of queries with perfect AP rose from 207 to 246.
- Most of the queries that got worse had the correct image at rank 1 already, but a wrong candidate
  received more inliers. These are useful failure cases for the report.

### Next Steps

1. Look at the worst queries visually to explain why the wrong images got more inliers.
2. Final report and demonstration video.
