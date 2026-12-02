// HolidaysDataset.cpp

#include "HolidaysDataset.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;

bool HolidaysDataset::load(const std::string& folder) {
    images_.clear();
    if (!fs::is_directory(folder)) {
        std::cerr << "Image folder not found: " << folder << std::endl;
        return false;
    }
    for (const auto& e : fs::directory_iterator(folder)) {
        if (!e.is_regular_file()) continue;
        std::string ext = e.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
        std::string stem = e.path().stem().string();
        if ((ext != ".jpg" && ext != ".jpeg") || stem.empty() ||
            !std::all_of(stem.begin(), stem.end(), [](unsigned char c) { return std::isdigit(c); }))
            continue;
        HolidaysImage img;
        img.id = std::stoi(stem);
        img.name = e.path().filename().string();
        img.path = e.path().string();
        images_.push_back(img);
    }
    std::sort(images_.begin(), images_.end(),
              [](const HolidaysImage& a, const HolidaysImage& b) { return a.id < b.id; });
    return !images_.empty();
}

std::vector<int> HolidaysDataset::queries() const {
    std::vector<int> q;
    for (int i = 0; i < size(); ++i)
        if (images_[i].isQuery() && !relevant(i).empty()) q.push_back(i);
    return q;
}

std::vector<int> HolidaysDataset::relevant(int queryIndex) const {
    std::vector<int> r;
    for (int i = 0; i < size(); ++i)
        if (i != queryIndex && images_[i].scene() == images_[queryIndex].scene()) r.push_back(i);
    return r;
}
