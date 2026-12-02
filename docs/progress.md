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
