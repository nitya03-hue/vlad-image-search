// FeatureExtractor.cpp

#include "FeatureExtractor.h"

#include <cstdint>
#include <filesystem>
#include <fstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

FeatureExtractor::FeatureExtractor(int maxSize, int maxFeatures)
    : maxSize_(maxSize), sift_(cv::SIFT::create(maxFeatures)) {}

ImageFeatures FeatureExtractor::extract(const std::string& imagePath) const {
    ImageFeatures f;
    // IMREAD_GRAYSCALE also applies the EXIF orientation tag if the file has one.
    cv::Mat gray = cv::imread(imagePath, cv::IMREAD_GRAYSCALE);
    if (gray.empty()) return f;
    int longer = std::max(gray.cols, gray.rows);
    if (maxSize_ > 0 && longer > maxSize_) {
        double s = static_cast<double>(maxSize_) / longer;
        cv::resize(gray, gray, cv::Size(), s, s, cv::INTER_AREA);
    }
    sift_->detectAndCompute(gray, cv::noArray(), f.keypoints, f.descriptors);
    if (f.descriptors.empty()) f.descriptors = cv::Mat(0, 128, CV_32F);
    else f.descriptors.convertTo(f.descriptors, CV_32F);
    return f;
}

ImageFeatures FeatureExtractor::getCached(const std::string& imagePath, const std::string& cacheFile) const {
    ImageFeatures f;
    if (load(cacheFile, f)) return f;
    f = extract(imagePath);
    save(cacheFile, f);
    return f;
}

void FeatureExtractor::toRootSift(cv::Mat& d) {
    for (int r = 0; r < d.rows; ++r) {
        cv::Mat row = d.row(r);
        double l1 = cv::norm(row, cv::NORM_L1);
        if (l1 > 0) row /= l1;
        cv::sqrt(row, row);
    }
}

bool FeatureExtractor::save(const std::string& file, const ImageFeatures& f) {
    std::filesystem::path p(file);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(file, std::ios::binary);
    if (!out) return false;
    int32_t n = static_cast<int32_t>(f.keypoints.size()), dim = 128;
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    for (const auto& k : f.keypoints) {
        float v[5] = {k.pt.x, k.pt.y, k.size, k.angle, k.response};
        int32_t oct = k.octave;
        out.write(reinterpret_cast<const char*>(v), sizeof(v));
        out.write(reinterpret_cast<const char*>(&oct), sizeof(oct));
    }
    cv::Mat bytes;
    f.descriptors.convertTo(bytes, CV_8U);  // SIFT values are 0..255
    if (!bytes.isContinuous()) bytes = bytes.clone();
    out.write(reinterpret_cast<const char*>(bytes.data), static_cast<std::streamsize>(bytes.total()));
    return static_cast<bool>(out);
}

bool FeatureExtractor::load(const std::string& file, ImageFeatures& f) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return false;
    int32_t n = 0, dim = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(n));
    in.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    if (!in || n < 0 || dim != 128) return false;
    f.keypoints.resize(n);
    for (int i = 0; i < n; ++i) {
        float v[5];
        int32_t oct;
        in.read(reinterpret_cast<char*>(v), sizeof(v));
        in.read(reinterpret_cast<char*>(&oct), sizeof(oct));
        f.keypoints[i] = cv::KeyPoint(v[0], v[1], v[2], v[3], v[4], oct);
    }
    cv::Mat bytes(n, 128, CV_8U);
    if (n > 0) in.read(reinterpret_cast<char*>(bytes.data), static_cast<std::streamsize>(bytes.total()));
    if (!in) return false;
    bytes.convertTo(f.descriptors, CV_32F);
    return true;
}
