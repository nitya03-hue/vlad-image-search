// eval_verifier.cpp
// Evaluates the GeometricVerifier on the INRIA Holidays dataset.
//
// What it measures, for each setting (ratio test value, model type):
//   1. Pair test: every query against its true matches (positives) and against
//      random images from other scenes (negatives): inliers, acceptance rate.
//   2. Threshold tuning: the minimum inlier count that best separates the two.
//   3. Re-ranking test: a simulated top-20 shortlist (true matches + random wrong
//      images, in random order) is re-ranked; precision at 5 before vs. after.
//      This stands in for the VLAD shortlist until VLAD encoding is ready.
//
// Usage:
//   eval_verifier --images data/holidays/jpg [--queries 100] [--shortlist 20]
//                 [--max-features 2000] [--seed 1] [--out results/eval]
//
// Holidays file names encode the ground truth: images with the same id / 100
// show the same scene, and id % 100 == 0 is the query.
//

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "GeometricVerifier.h"

namespace fs = std::filesystem;

namespace {

struct Image {
    int id = 0;
    std::string path;
    int group() const { return id / 100; }
    bool isQuery() const { return id % 100 == 0; }
};

struct Features {
    std::vector<cv::KeyPoint> kps;
    cv::Mat desc;
};

struct Setting {
    std::string name;
    float ratio;
    GeometricVerifier::Model model;
};

struct PairRecord {
    int query, cand;
    bool positive;
    VerificationResult r;
};

std::map<std::string, std::string> parseOptions(int argc, char** argv) {
    std::map<std::string, std::string> opts;
    for (int i = 1; i + 1 < argc; ++i) {
        std::string key = argv[i];
        if (key.rfind("--", 0) == 0) opts[key.substr(2)] = argv[++i];
    }
    return opts;
}

std::vector<Image> loadDataset(const std::string& dir) {
    std::vector<Image> images;
    for (const auto& e : fs::directory_iterator(dir)) {
        std::string ext = e.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        std::string stem = e.path().stem().string();
        if ((ext == ".jpg" || ext == ".jpeg") && !stem.empty() &&
            std::all_of(stem.begin(), stem.end(), ::isdigit)) {
            images.push_back({std::stoi(stem), e.path().string()});
        }
    }
    std::sort(images.begin(), images.end(), [](const Image& a, const Image& b) { return a.id < b.id; });
    return images;
}

// SIFT on a grayscale image whose longer side is at most 1024 px. Cached per image.
class FeatureCache {
public:
    FeatureCache(const std::vector<Image>& images, int maxFeatures)
        : images_(images), sift_(cv::SIFT::create(maxFeatures)) {}

    const Features& get(int index) {
        auto it = cache_.find(index);
        if (it != cache_.end()) return it->second;
        Features f;
        cv::Mat gray = cv::imread(images_[index].path, cv::IMREAD_GRAYSCALE);
        if (!gray.empty()) {
            int longer = std::max(gray.cols, gray.rows);
            if (longer > 1024) {
                double s = 1024.0 / longer;
                cv::resize(gray, gray, cv::Size(), s, s, cv::INTER_AREA);
            }
            sift_->detectAndCompute(gray, cv::noArray(), f.kps, f.desc);
            if (!f.desc.empty()) f.desc.convertTo(f.desc, CV_32F);
        }
        return cache_.emplace(index, std::move(f)).first->second;
    }
    size_t size() const { return cache_.size(); }

private:
    const std::vector<Image>& images_;
    cv::Ptr<cv::SIFT> sift_;
    std::map<int, Features> cache_;
};

double mean(const std::vector<double>& v) {
    return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / v.size();
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Average precision of a ranked list of relevance flags, out of totalRelevant.
double averagePrecision(const std::vector<bool>& relevant, int totalRelevant) {
    if (totalRelevant == 0) return 0.0;
    double sum = 0.0;
    int hits = 0;
    for (size_t i = 0; i < relevant.size(); ++i) {
        if (relevant[i]) { ++hits; sum += static_cast<double>(hits) / (i + 1); }
    }
    return sum / totalRelevant;
}

double precisionAt(const std::vector<bool>& relevant, size_t k) {
    size_t n = std::min(k, relevant.size());
    if (n == 0) return 0.0;
    return static_cast<double>(std::count(relevant.begin(), relevant.begin() + n, true)) / k;
}

}  // namespace

int main(int argc, char** argv) {
    auto opts = parseOptions(argc, argv);
    if (!opts.count("images")) {
        std::cout << "Usage: eval_verifier --images <holidays jpg folder> [--queries 100] [--shortlist 20]\n"
                  << "                     [--max-features 2000] [--seed 1] [--out results/eval]\n";
        return 0;
    }
    const std::string dir = opts["images"];
    const int maxQueries = opts.count("queries") ? std::stoi(opts["queries"]) : 100;
    const int shortlist = opts.count("shortlist") ? std::stoi(opts["shortlist"]) : 20;
    const int maxFeatures = opts.count("max-features") ? std::stoi(opts["max-features"]) : 2000;
    const unsigned seed = opts.count("seed") ? std::stoul(opts["seed"]) : 1;
    const std::string outPrefix = opts.count("out") ? opts["out"] : "results/eval";

    std::vector<Image> images = loadDataset(dir);
    if (images.empty()) { std::cerr << "No Holidays images found in " << dir << std::endl; return 1; }

    // Group images by scene.
    std::map<int, std::vector<int>> groups;
    for (int i = 0; i < static_cast<int>(images.size()); ++i) groups[images[i].group()].push_back(i);

    // Queries that have at least one true match.
    std::vector<int> queries;
    for (int i = 0; i < static_cast<int>(images.size()); ++i)
        if (images[i].isQuery() && groups[images[i].group()].size() > 1) queries.push_back(i);

    std::mt19937 rng(seed);
    std::shuffle(queries.begin(), queries.end(), rng);
    if (static_cast<int>(queries.size()) > maxQueries) queries.resize(maxQueries);
    std::sort(queries.begin(), queries.end());

    std::cout << "Images: " << images.size() << "  scenes: " << groups.size()
              << "  queries used: " << queries.size() << "  shortlist: " << shortlist << std::endl;

    // Build each query's simulated shortlist once, so every setting sees the same lists.
    std::vector<std::vector<int>> lists(queries.size());
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        int q = queries[qi];
        std::vector<int> cands;
        for (int idx : groups[images[q].group()]) if (idx != q) cands.push_back(idx);
        if (static_cast<int>(cands.size()) > shortlist) cands.resize(shortlist);
        std::uniform_int_distribution<int> pick(0, static_cast<int>(images.size()) - 1);
        while (static_cast<int>(cands.size()) < shortlist) {
            int c = pick(rng);
            if (images[c].group() != images[q].group() &&
                std::find(cands.begin(), cands.end(), c) == cands.end()) cands.push_back(c);
        }
        std::shuffle(cands.begin(), cands.end(), rng);  // random order = a weak shortlist
        lists[qi] = cands;
    }

    const std::vector<Setting> settings = {
        {"H ratio=0.75", 0.75f, GeometricVerifier::Model::Homography},
        {"H ratio=0.70", 0.70f, GeometricVerifier::Model::Homography},
        {"H ratio=0.80", 0.80f, GeometricVerifier::Model::Homography},
        {"F ratio=0.75", 0.75f, GeometricVerifier::Model::Fundamental},
    };

    FeatureCache features(images, maxFeatures);
    std::ofstream csv(outPrefix + "_pairs.csv");
    csv << "setting,query_id,candidate_id,same_scene,good_matches,inliers,inlier_ratio,valid,ms\n";
    std::ofstream summary(outPrefix + "_summary.txt");

    auto report = [&](const std::string& line) { std::cout << line << std::endl; summary << line << "\n"; };

    for (const auto& st : settings) {
        GeometricVerifier::Params p;
        p.ratio = st.ratio;
        p.model = st.model;
        GeometricVerifier verifier(p);

        std::vector<PairRecord> recs;
        double p5Before = 0, p5After = 0, apBefore = 0, apAfter = 0, msPerQuery = 0;
        auto t0 = std::chrono::steady_clock::now();

        for (size_t qi = 0; qi < queries.size(); ++qi) {
            int q = queries[qi];
            const Features& qf = features.get(q);
            std::vector<Candidate> cands;
            std::vector<bool> before;
            int totalRel = 0;
            for (size_t r = 0; r < lists[qi].size(); ++r) {
                int c = lists[qi][r];
                const Features& cf = features.get(c);
                Candidate cand;
                cand.imageId = c;
                cand.vladDistance = static_cast<double>(r);
                cand.keypoints = cf.kps;
                cand.descriptors = cf.desc;
                cands.push_back(cand);
                bool pos = images[c].group() == images[q].group();
                before.push_back(pos);
                totalRel += pos;
            }

            auto tq = std::chrono::steady_clock::now();
            std::vector<RankedResult> ranked = verifier.rerank(qf.kps, qf.desc, cands);
            msPerQuery += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq).count();

            std::vector<bool> after;
            for (const auto& rr : ranked) {
                bool pos = images[rr.imageId].group() == images[q].group();
                after.push_back(pos);
                recs.push_back({images[q].id, images[rr.imageId].id, pos, rr.verification});
                const auto& v = rr.verification;
                csv << st.name << "," << images[q].id << "," << images[rr.imageId].id << "," << pos << ","
                    << v.numGoodMatches << "," << v.numInliers << "," << v.inlierRatio << ","
                    << v.validModel << "," << v.millis << "\n";
            }
            p5Before += precisionAt(before, 5);
            p5After += precisionAt(after, 5);
            apBefore += averagePrecision(before, totalRel);
            apAfter += averagePrecision(after, totalRel);
        }

        const double nq = static_cast<double>(queries.size());
        std::vector<double> inPos, inNeg;
        int accPos = 0, accNeg = 0;
        for (const auto& r : recs) {
            (r.positive ? inPos : inNeg).push_back(r.r.numInliers);
            if (r.r.validModel) (r.positive ? accPos : accNeg)++;
        }

        // Threshold tuning: minimum inlier count with the best balanced accuracy.
        int bestT = 0;
        double bestBA = 0;
        for (int t = 4; t <= 100; ++t) {
            double tpr = inPos.empty() ? 0 : std::count_if(inPos.begin(), inPos.end(), [t](double x) { return x >= t; }) / double(inPos.size());
            double tnr = inNeg.empty() ? 0 : std::count_if(inNeg.begin(), inNeg.end(), [t](double x) { return x < t; }) / double(inNeg.size());
            double ba = 0.5 * (tpr + tnr);
            if (ba > bestBA) { bestBA = ba; bestT = t; }
        }

        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::ostringstream os;
        os << std::fixed << std::setprecision(3);
        report("\n=== " + st.name + " ===");
        os.str(""); os << "  Pairs: " << inPos.size() << " same-scene, " << inNeg.size() << " different-scene"; report(os.str());
        os.str(""); os << "  Inliers, same scene:      mean " << std::setprecision(1) << mean(inPos) << "  median " << median(inPos); report(os.str());
        os.str(""); os << "  Inliers, different scene: mean " << mean(inNeg) << "  median " << median(inNeg); report(os.str());
        os.str(""); os << std::setprecision(1) << "  Accepted (>= 8 inliers):  same scene " << 100.0 * accPos / std::max<size_t>(1, inPos.size())
                       << "%,  different scene " << 100.0 * accNeg / std::max<size_t>(1, inNeg.size()) << "%"; report(os.str());
        os.str(""); os << std::setprecision(3) << "  Best inlier threshold: " << bestT << "  (balanced accuracy " << bestBA << ")"; report(os.str());
        os.str(""); os << "  Shortlist precision@5: before " << p5Before / nq << "  after " << p5After / nq; report(os.str());
        os.str(""); os << "  Shortlist mAP:         before " << apBefore / nq << "  after " << apAfter / nq; report(os.str());
        os.str(""); os << std::setprecision(1) << "  Re-ranking time per query (" << shortlist << " candidates): " << msPerQuery / nq
                       << " ms   (total " << secs << " s, incl. SIFT for new images)"; report(os.str());
    }

    std::cout << "\nSaved " << outPrefix << "_pairs.csv and " << outPrefix << "_summary.txt" << std::endl;
    return 0;
}
