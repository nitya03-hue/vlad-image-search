// Codebook.cpp

#include "Codebook.h"

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

void Codebook::train(const cv::Mat& samples, int K, int attempts, int maxIterations) {
    cv::Mat labels;
    cv::TermCriteria crit(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, maxIterations, 1e-4);
    cv::kmeans(samples, K, labels, crit, attempts, cv::KMEANS_PP_CENTERS, centers_);
    centers_.convertTo(centers_, CV_32F);
}

std::vector<int> Codebook::assign(const cv::Mat& descriptors) const {
    std::vector<int> words(descriptors.rows, -1);
    if (descriptors.empty() || centers_.empty()) return words;
    cv::BFMatcher matcher(cv::NORM_L2);
    std::vector<cv::DMatch> matches;
    matcher.match(descriptors, centers_, matches);
    for (const auto& m : matches) words[m.queryIdx] = m.trainIdx;
    return words;
}

bool Codebook::save(const std::string& file) const {
    cv::FileStorage fs(file, cv::FileStorage::WRITE);
    if (!fs.isOpened()) return false;
    fs << "centers" << centers_;
    return true;
}

bool Codebook::load(const std::string& file) {
    cv::FileStorage fs(file, cv::FileStorage::READ);
    if (!fs.isOpened()) return false;
    fs["centers"] >> centers_;
    return !centers_.empty();
}
