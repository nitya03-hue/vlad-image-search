// Codebook.h
// The visual vocabulary: K cluster centers learned with k-means.

#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

class Codebook {
public:
    // Learns K centers from a sample of descriptors (one row each, CV_32F).
    void train(const cv::Mat& samples, int K, int attempts = 1, int maxIterations = 50);

    // Index of the nearest center for every descriptor row.
    std::vector<int> assign(const cv::Mat& descriptors) const;

    bool save(const std::string& file) const;
    bool load(const std::string& file);

    int size() const { return centers_.rows; }
    int dim() const { return centers_.cols; }
    const cv::Mat& centers() const { return centers_; }

private:
    cv::Mat centers_;  // K x D, CV_32F
};
