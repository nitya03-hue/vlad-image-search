// Retrieval.cpp

#include "Retrieval.h"

#include <algorithm>
#include <unordered_set>

void ImageIndex::add(int imageIndex, const cv::Mat& vector) {
    vectors_.push_back(vector);
    ids_.push_back(imageIndex);
}

std::vector<std::pair<int, float>> ImageIndex::search(const cv::Mat& query) const {
    cv::Mat sims = vectors_ * query.t();  // N x 1
    std::vector<std::pair<int, float>> out(ids_.size());
    for (size_t i = 0; i < ids_.size(); ++i) out[i] = {ids_[i], sims.at<float>(static_cast<int>(i), 0)};
    std::stable_sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    return out;
}

double Evaluator::averagePrecision(const std::vector<int>& ranked, const std::vector<int>& relevant) {
    if (relevant.empty()) return 0.0;
    std::unordered_set<int> rel(relevant.begin(), relevant.end());
    double sum = 0.0;
    int hits = 0;
    for (size_t i = 0; i < ranked.size(); ++i) {
        if (rel.count(ranked[i])) {
            ++hits;
            sum += static_cast<double>(hits) / (i + 1);
        }
    }
    return sum / relevant.size();
}

double Evaluator::precisionAt(const std::vector<int>& ranked, const std::vector<int>& relevant, int k) {
    std::unordered_set<int> rel(relevant.begin(), relevant.end());
    int hits = 0;
    for (int i = 0; i < k && i < static_cast<int>(ranked.size()); ++i) hits += rel.count(ranked[i]) ? 1 : 0;
    return static_cast<double>(hits) / k;
}
