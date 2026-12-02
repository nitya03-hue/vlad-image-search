// HolidaysDataset.h
// Lists the INRIA Holidays images and gives the ground truth.
//
// Holidays file names encode the ground truth: 100000.jpg, 100001.jpg, ...
// show the same scene (scene = id / 100), and the first image of each scene
// (id % 100 == 0) is the query.

#pragma once

#include <string>
#include <vector>

struct HolidaysImage {
    int id = 0;            // numeric file name, e.g. 100000
    std::string name;      // "100000.jpg"
    std::string path;      // full path
    int scene() const { return id / 100; }
    bool isQuery() const { return id % 100 == 0; }
};

class HolidaysDataset {
public:
    // Reads every numeric .jpg in the folder, sorted by id.
    bool load(const std::string& folder);

    const std::vector<HolidaysImage>& images() const { return images_; }
    int size() const { return static_cast<int>(images_.size()); }

    // Indices of query images that have at least one correct match.
    std::vector<int> queries() const;

    // Indices of the correct matches for a query (same scene, query excluded).
    std::vector<int> relevant(int queryIndex) const;

    bool sameScene(int a, int b) const { return images_[a].scene() == images_[b].scene(); }

private:
    std::vector<HolidaysImage> images_;
};
