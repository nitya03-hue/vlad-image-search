// FeatureExtractor.h
// SIFT keypoints and descriptors, with an on-disk cache so each image is
// processed only once.
//
// Cache file per image (<cache>/<id>.sift, binary):
//   int32 n, int32 128, then n keypoints (x, y, size, angle, response as float,
//   octave as int32), then n x 128 descriptor bytes (SIFT values fit in 0..255).

#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

struct ImageFeatures {
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;  // N x 128, CV_32F
};

class FeatureExtractor {
public:
    // maxSize: shrink images so the longer side is at most this (0 = keep).
    // maxFeatures: keep at most this many keypoints (0 = all).
    FeatureExtractor(int maxSize = 1024, int maxFeatures = 2000);

    // Runs SIFT on an image file.
    ImageFeatures extract(const std::string& imagePath) const;

    // Loads from the cache if present, otherwise extracts and saves.
    ImageFeatures getCached(const std::string& imagePath, const std::string& cacheFile) const;

    // RootSIFT: L1-normalize each row, then take the square root (Arandjelovic & Zisserman, 2012).
    static void toRootSift(cv::Mat& descriptors);

    static bool save(const std::string& file, const ImageFeatures& f);
    static bool load(const std::string& file, ImageFeatures& f);

private:
    int maxSize_;
    cv::Ptr<cv::SIFT> sift_;
};
