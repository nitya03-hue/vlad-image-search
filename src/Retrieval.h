// Retrieval.h
// ImageIndex:  all database vectors stacked in one matrix (one row per image).
// Evaluator:   mean average precision and precision at k, Holidays protocol
//              (the query itself is removed from its own result list).

#pragma once

#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

class ImageIndex {
public:
    void add(int imageIndex, const cv::Mat& vector);

    // All database images ranked by similarity (dot product of unit vectors,
    // equivalent to ranking by L2 distance). Best first.
    std::vector<std::pair<int, float>> search(const cv::Mat& query) const;

    int size() const { return vectors_.rows; }
    size_t bytesPerImage() const { return vectors_.empty() ? 0 : vectors_.cols * sizeof(float); }

private:
    cv::Mat vectors_;        // N x D, CV_32F
    std::vector<int> ids_;   // row -> dataset index
};

class Evaluator {
public:
    // Average precision of a ranked list (dataset indices) given the relevant set.
    static double averagePrecision(const std::vector<int>& ranked, const std::vector<int>& relevant);

    // Fraction of the first k results that are relevant.
    static double precisionAt(const std::vector<int>& ranked, const std::vector<int>& relevant, int k);
};
