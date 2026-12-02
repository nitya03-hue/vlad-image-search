// Encoders.cpp

#include "Encoders.h"

#include <cmath>

cv::Mat VLADEncoder::encode(const cv::Mat& descriptors) const {
    const int K = codebook_.size(), D = codebook_.dim();
    cv::Mat v = cv::Mat::zeros(K, D, CV_32F);
    std::vector<int> words = codebook_.assign(descriptors);

    // Sum of residuals for each visual word.
    for (int i = 0; i < descriptors.rows; ++i) {
        int k = words[i];
        if (k < 0) continue;
        v.row(k) += descriptors.row(i) - codebook_.centers().row(k);
    }

    // Optional intra-normalization: each word's block gets unit length.
    if (params_.intraNorm) {
        for (int k = 0; k < K; ++k) {
            double n = cv::norm(v.row(k));
            if (n > 0) v.row(k) /= n;
        }
    }

    v = v.reshape(1, 1);  // 1 x (K*D)

    // Power normalization: sign(z) * |z|^alpha, reduces "bursty" features.
    if (params_.powerAlpha != 1.0f) {
        float* p = v.ptr<float>(0);
        for (int i = 0; i < v.cols; ++i) {
            float z = p[i];
            p[i] = (z >= 0 ? 1.0f : -1.0f) * std::pow(std::fabs(z), params_.powerAlpha);
        }
    }

    // L2 normalization.
    double n = cv::norm(v);
    if (n > 0) v /= n;
    return v.clone();
}

cv::Mat BowEncoder::histogram(const cv::Mat& descriptors) const {
    cv::Mat h = cv::Mat::zeros(1, codebook_.size(), CV_32F);
    for (int k : codebook_.assign(descriptors))
        if (k >= 0) h.at<float>(0, k) += 1.0f;
    return h;
}

void BowEncoder::fitIdf(const cv::Mat& histograms) {
    const int N = histograms.rows, K = histograms.cols;
    idf_ = cv::Mat::zeros(1, K, CV_32F);
    for (int k = 0; k < K; ++k) {
        int df = cv::countNonZero(histograms.col(k));
        idf_.at<float>(0, k) = static_cast<float>(std::log((N + 1.0) / (df + 1.0)));
    }
}

cv::Mat BowEncoder::weight(const cv::Mat& histogram) const {
    cv::Mat w;
    double total = cv::sum(histogram)[0];
    w = total > 0 ? histogram / total : histogram.clone();  // term frequency
    if (!idf_.empty()) w = w.mul(idf_);
    double n = cv::norm(w);
    if (n > 0) w /= n;
    return w;
}
