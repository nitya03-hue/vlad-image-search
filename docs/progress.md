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
  - `FeatureExtractor`: SIFT on images resized to 1024 px (up to 2,000 keypoints), RootSIFT option,
    and a binary on-disk cache so SIFT runs only once per image.
  - `Codebook`: k-means visual vocabulary (k-means++ init) on sampled descriptors; nearest-word assignment.
  - `VLADEncoder`: residual sums per visual word, power normalization (alpha = 0.5), optional
    intra-normalization, L2 normalization.
  - `BowEncoder`: tf-idf Bag-of-Words baseline.
  - `ImageIndex` and `Evaluator`: ranking of the whole database, mAP and precision@5 with the
    Holidays protocol (the query is removed from its own results).
  - Geometric re-ranking of the VLAD top R plugged into evaluation and search.
- New main program `vlad_search` with `extract`, `vocab`, `evaluate` and `search` commands
  (`search` saves a result grid: green = correct, red = wrong).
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
- Geometric re-ranking of the top 20 adds 6.8 mAP points for about 150 ms per query
  (VLAD search alone takes about 0.2 ms).
- Best setting so far: RootSIFT + VLAD (K = 64) + re-ranking, mAP 0.776.

Next steps:
1. Finish downloading jpg2 and re-run all experiments on the full 1,491 images.
2. Learn the vocabulary on a separate image set.
3. Result figures and demo video.
