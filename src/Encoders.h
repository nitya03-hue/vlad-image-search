// Encoders.h
// Turns an image's descriptors into one fixed-length vector.
//   VLADEncoder: sum of residuals (x - c) per visual word (Jegou et al., 2010).
//   BowEncoder:  tf-idf weighted histogram of visual words (Sivic & Zisserman, 2003).
// Both return a 1 x D, CV_32F row with unit L2 norm.

#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "Codebook.h"

class VLADEncoder {
public:
    struct Params {
        float powerAlpha = 0.5f;   // power normalization exponent; 1.0 = off
        bool intraNorm = false;    // L2-normalize each word's block (Arandjelovic & Zisserman, 2013)
    };

    VLADEncoder(const Codebook& codebook, const Params& params) : codebook_(codebook), params_(params) {}

    // Output length: K x D (e.g. 64 x 128 = 8,192).
    cv::Mat encode(const cv::Mat& descriptors) const;

    int length() const { return codebook_.size() * codebook_.dim(); }

private:
    const Codebook& codebook_;
    Params params_;
};

class BowEncoder {
public:
    explicit BowEncoder(const Codebook& codebook) : codebook_(codebook) {}

    // Raw counts per visual word (1 x K).
    cv::Mat histogram(const cv::Mat& descriptors) const;

    // idf weights from the database histograms (one row per image).
    void fitIdf(const cv::Mat& histograms);

    // tf-idf weighting + L2 normalization of a raw histogram.
    cv::Mat weight(const cv::Mat& histogram) const;

private:
    const Codebook& codebook_;
    cv::Mat idf_;  // 1 x K
};
