// vlad_search.cpp
// Main program: image retrieval with VLAD + geometric re-ranking.
//
// Commands (run from the project folder):
//   extract   --images DIR                     SIFT for every image, cached in --cache
//   vocab     --images DIR --k 64              learn the visual vocabulary (k-means)
//   evaluate  --images DIR --vocab FILE        mAP and precision@5 on Holidays
//   search    --images DIR --vocab FILE --query IMG   top results as an image grid
//
// Common options:
//   --cache DIR          feature cache folder (default: cache)
//   --max-size N         shrink images to at most N px on the longer side (default 1024)
//   --max-features N     keep at most N SIFT keypoints per image (default 2000)
//   --rootsift           use RootSIFT descriptors (use the same flag for vocab and evaluate)
// vocab options:
//   --k N                vocabulary size (default 64)
//   --sample N           descriptors sampled for k-means (default 200000)
//   --train-images DIR   learn the vocabulary on a separate image set (recommended)
//   --out FILE           where to save it (default cache/vocab_k<K>.yml)
// evaluate / search options:
//   --method vlad|bow    representation (default vlad)
//   --power A            power normalization exponent for VLAD (default 0.5; 1 = off)
//   --intra              intra-normalization for VLAD
//   --rerank R           geometric re-ranking of the top R (default 0 = off)
//   --ratio-score       weight the inlier count by the inlier ratio
//   --fundamental       use fundamental matrix instead of homography
//   --ratio X            ratio test for re-ranking (default 0.75)
//   --min-inliers N      inliers needed to accept a candidate (default 8)
//   --csv FILE           (evaluate) per-query results
//   --top N, --out FILE  (search) number of results and output image

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "Codebook.h"
#include "Encoders.h"
#include "FeatureExtractor.h"
#include "GeometricVerifier.h"
#include "HolidaysDataset.h"
#include "Retrieval.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

std::map<std::string, std::string> parseOptions(int argc, char** argv) {
    std::map<std::string, std::string> o;
    for (int i = 2; i < argc; ++i) {
        std::string key = argv[i];
        if (key.rfind("--", 0) != 0) continue;
        key = key.substr(2);
        if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) o[key] = argv[++i];
        else o[key] = "1";
    }
    return o;
}

std::string opt(const std::map<std::string, std::string>& o, const std::string& k, const std::string& def) {
    auto it = o.find(k);
    return it == o.end() ? def : it->second;
}

double msSince(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

struct Context {
    HolidaysDataset data;
    std::string cacheDir;
    bool rootsift = false;
    FeatureExtractor extractor;

    explicit Context(const std::map<std::string, std::string>& o)
        : cacheDir(opt(o, "cache", "cache")),
          rootsift(o.count("rootsift") > 0),
          extractor(std::stoi(opt(o, "max-size", "1024")), std::stoi(opt(o, "max-features", "2000"))) {}

    std::string cacheFile(const HolidaysImage& img, const std::string& sub = "") const {
        return (fs::path(cacheDir) / sub / (std::to_string(img.id) + ".sift")).string();
    }

    // Raw SIFT features (used for geometric verification).
    ImageFeatures features(int i, const HolidaysDataset& d, const std::string& sub = "") const {
        return extractor.getCached(d.images()[i].path, cacheFile(d.images()[i], sub));
    }

    // Descriptors used for encoding (RootSIFT if requested).
    cv::Mat encodingDescriptors(const ImageFeatures& f) const {
        cv::Mat d = f.descriptors.clone();
        if (rootsift) FeatureExtractor::toRootSift(d);
        return d;
    }
};

// ---------------------------------------------------------------- extract
int cmdExtract(const std::map<std::string, std::string>& o) {
    Context ctx(o);
    if (!ctx.data.load(opt(o, "images", ""))) return 1;
    auto t0 = Clock::now();
    long long total = 0;
    for (int i = 0; i < ctx.data.size(); ++i) {
        total += ctx.features(i, ctx.data).keypoints.size();
        if ((i + 1) % 100 == 0 || i + 1 == ctx.data.size())
            std::cout << "  " << (i + 1) << " / " << ctx.data.size() << " images" << std::endl;
    }
    std::cout << "Images: " << ctx.data.size() << "  queries: " << ctx.data.queries().size()
              << "  average keypoints: " << total / std::max(1, ctx.data.size())
              << "  time: " << std::fixed << std::setprecision(1) << msSince(t0) / 1000 << " s" << std::endl;
    return 0;
}

// ---------------------------------------------------------------- vocab
int cmdVocab(const std::map<std::string, std::string>& o) {
    Context ctx(o);
    const int K = std::stoi(opt(o, "k", "64"));
    const int sampleSize = std::stoi(opt(o, "sample", "200000"));
    std::string trainDir = opt(o, "train-images", opt(o, "images", ""));
    std::string sub = o.count("train-images") ? "train" : "";
    HolidaysDataset train;
    if (!train.load(trainDir)) return 1;
    if (!o.count("train-images"))
        std::cout << "Note: learning the vocabulary on the test images (no --train-images given)." << std::endl;

    // Sample descriptors evenly across images.
    const int perImage = std::max(1, sampleSize / train.size());
    std::mt19937 rng(1);
    cv::Mat samples;
    for (int i = 0; i < train.size(); ++i) {
        cv::Mat d = ctx.encodingDescriptors(ctx.features(i, train, sub));
        std::vector<int> rows(d.rows);
        for (int r = 0; r < d.rows; ++r) rows[r] = r;
        std::shuffle(rows.begin(), rows.end(), rng);
        for (int r = 0; r < std::min(perImage, d.rows); ++r) samples.push_back(d.row(rows[r]));
    }
    std::cout << "Training k-means: K = " << K << " on " << samples.rows << " descriptors from "
              << train.size() << " images" << (ctx.rootsift ? " (RootSIFT)" : "") << std::endl;

    auto t0 = Clock::now();
    Codebook cb;
    cb.train(samples, K);
    std::string out = opt(o, "out", (fs::path(ctx.cacheDir) / ("vocab_k" + std::to_string(K) +
                                     (ctx.rootsift ? "_rootsift" : "") + ".yml")).string());
    fs::create_directories(fs::path(out).parent_path());
    cb.save(out);
    std::cout << "Saved " << out << "  (" << std::fixed << std::setprecision(1) << msSince(t0) / 1000 << " s)" << std::endl;
    return 0;
}

// ---------------------------------------------------------------- shared: build the index
struct Built {
    ImageIndex index;
    std::vector<cv::Mat> vectors;  // per dataset image
    double encodeMsPerImage = 0;
    std::string label;
};

bool buildIndex(const std::map<std::string, std::string>& o, Context& ctx, const Codebook& cb, Built& b,
                BowEncoder& bow, VLADEncoder& vlad) {
    const std::string method = opt(o, "method", "vlad");
    const int N = ctx.data.size();
    b.vectors.resize(N);
    auto t0 = Clock::now();
    if (method == "bow") {
        cv::Mat hists;
        for (int i = 0; i < N; ++i) hists.push_back(bow.histogram(ctx.encodingDescriptors(ctx.features(i, ctx.data))));
        bow.fitIdf(hists);
        for (int i = 0; i < N; ++i) b.vectors[i] = bow.weight(hists.row(i));
        b.label = "BoW K=" + std::to_string(cb.size());
    } else {
        for (int i = 0; i < N; ++i) b.vectors[i] = vlad.encode(ctx.encodingDescriptors(ctx.features(i, ctx.data)));
        b.label = "VLAD K=" + std::to_string(cb.size());
    }
    b.encodeMsPerImage = msSince(t0) / N;
    for (int i = 0; i < N; ++i) b.index.add(i, b.vectors[i]);
    if (ctx.rootsift) b.label += " +RootSIFT";
    if (method != "bow") {
        double a = std::stod(opt(o, "power", "0.5"));
        if (a != 1.0) b.label += " +power";
        if (o.count("intra")) b.label += " +intra";
    }
    return true;
}

// Re-ranks the first R results using geometric verification.
// Precondition: Query features have been extracted.
// Postcondition: Returns the reordered candidate list.
std::vector<int> rerankTop(
    Context& ctx,
    const GeometricVerifier& gv,
    const ImageFeatures& qf,
    const std::vector<int>& ranked,
    int R) {

    std::vector<Candidate> cands;

    for (int r = 0; r < R &&
         r < static_cast<int>(ranked.size()); ++r) {

        ImageFeatures cf = ctx.features(ranked[r], ctx.data);

        Candidate c;
        c.imageId = ranked[r];
        c.vladDistance = r;
        c.keypoints = std::move(cf.keypoints);
        c.descriptors = cf.descriptors;

        cands.push_back(std::move(c));
    }

    std::vector<RankedResult> rr =
        gv.rerank(qf.keypoints, qf.descriptors, cands);

    std::vector<int> out;

    for (const auto& x : rr)
        out.push_back(x.imageId);

    for (size_t r = out.size(); r < ranked.size(); ++r)
        out.push_back(ranked[r]);

    return out;
}

GeometricVerifier makeVerifier(const std::map<std::string, std::string>& o) {
    GeometricVerifier::Params p;

    p.ratio = std::stof(opt(o, "ratio", "0.75"));
    p.minInliers = std::stoi(opt(o, "min-inliers", "8"));
    p.useRatioScore = o.count("ratio-score") > 0;

    if (o.count("fundamental") > 0) {
        p.model = GeometricVerifier::Model::Fundamental;
    }

    return GeometricVerifier(p);
}

// ---------------------------------------------------------------- evaluate
int cmdEvaluate(const std::map<std::string, std::string>& o) {
    Context ctx(o);
    if (!ctx.data.load(opt(o, "images", ""))) return 1;
    Codebook cb;
    if (!cb.load(opt(o, "vocab", ""))) { std::cerr << "Could not load vocabulary (--vocab)" << std::endl; return 1; }

    VLADEncoder::Params vp;
    vp.powerAlpha = std::stof(opt(o, "power", "0.5"));
    vp.intraNorm = o.count("intra") > 0;
    VLADEncoder vlad(cb, vp);
    BowEncoder bow(cb);
    Built b;
    buildIndex(o, ctx, cb, b, bow, vlad);

    const int R = std::stoi(opt(o, "rerank", "0"));
    GeometricVerifier gv = makeVerifier(o);
    std::vector<int> queries = ctx.data.queries();

    std::ofstream csv;
    if (o.count("csv")) {
        fs::path p(opt(o, "csv", ""));
        if (p.has_parent_path()) fs::create_directories(p.parent_path());
        csv.open(p);
        csv << "query_id,num_relevant,ap,p5" << (R > 0 ? ",ap_rerank,p5_rerank" : "") << "\n";
    }

    double sumAP = 0, sumP5 = 0, sumAPr = 0, sumP5r = 0, searchMs = 0, rerankMs = 0;
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        int q = queries[qi];
        auto t = Clock::now();
        auto res = b.index.search(b.vectors[q]);
        searchMs += msSince(t);
        std::vector<int> ranked;
        for (const auto& r : res) if (r.first != q) ranked.push_back(r.first);  // drop the query itself
        std::vector<int> rel = ctx.data.relevant(q);
        double ap = Evaluator::averagePrecision(ranked, rel), p5 = Evaluator::precisionAt(ranked, rel, 5);
        sumAP += ap; sumP5 += p5;
        double apr = 0, p5r = 0;
        if (R > 0) {
            auto tr = Clock::now();
            ImageFeatures qf = ctx.features(q, ctx.data);
            std::vector<int> re = rerankTop(ctx, gv, qf, ranked, R);
            rerankMs += msSince(tr);
            apr = Evaluator::averagePrecision(re, rel); p5r = Evaluator::precisionAt(re, rel, 5);
            sumAPr += apr; sumP5r += p5r;
        }
        if (csv.is_open()) {
            csv << ctx.data.images()[q].id << "," << rel.size() << "," << ap << "," << p5;
            if (R > 0) csv << "," << apr << "," << p5r;
            csv << "\n";
        }
        if (R > 0 && ((qi + 1) % 50 == 0)) std::cout << "  re-ranked " << qi + 1 << " / " << queries.size() << " queries" << std::endl;
    }

    const double nq = static_cast<double>(queries.size());
    std::cout << std::fixed << std::setprecision(4)
              << "\n" << b.label << "  (" << ctx.data.size() << " images, " << queries.size() << " queries)\n"
              << "  mAP:            " << sumAP / nq << "\n"
              << "  precision@5:    " << sumP5 / nq << "\n";
    if (R > 0)
        std::cout << "  with geometric re-ranking of top " << R << ":\n"
                  << "  mAP:            " << sumAPr / nq << "\n"
                  << "  precision@5:    " << sumP5r / nq << "\n";
    std::cout << std::setprecision(2)
              << "  vector size:    " << b.vectors[0].cols << " floats (" << b.index.bytesPerImage() / 1024.0 << " KB per image)\n"
              << "  encode time:    " << b.encodeMsPerImage << " ms per image (includes loading cached features)\n"
              << "  search time:    " << searchMs / nq << " ms per query\n";
    if (R > 0) std::cout << "  re-rank time:   " << rerankMs / nq << " ms per query\n";
    return 0;
}

// ---------------------------------------------------------------- search
// Precondition: A valid dataset, vocabulary and query image are provided.
// Postcondition: Ranked search results are displayed and saved.
int cmdSearch(const std::map<std::string, std::string>& o) {
    Context ctx(o);
    if (!ctx.data.load(opt(o, "images", ""))) return 1;

    Codebook cb;
    if (!cb.load(opt(o, "vocab", ""))) {
        std::cerr << "Could not load vocabulary" << std::endl;
        return 1;
    }

    VLADEncoder::Params vp;
    vp.powerAlpha = std::stof(opt(o, "power", "0.5"));
    vp.intraNorm = o.count("intra") > 0;

    VLADEncoder vlad(cb, vp);
    BowEncoder bow(cb);
    Built b;

    // Identify whether the query belongs to the dataset.
    std::string queryPath = opt(o, "query", "");
    std::string qname = fs::path(queryPath).filename().string();

    int q = -1;

    for (int i = 0; i < ctx.data.size(); ++i) {
        std::error_code ec;

        bool sameFile = fs::equivalent(
            queryPath, ctx.data.images()[i].path, ec);

        if (sameFile ||
            (!fs::exists(queryPath) &&
             !fs::path(queryPath).has_parent_path() &&
             ctx.data.images()[i].name == qname)) {
            q = i;
            break;
        }
    }

    ImageFeatures qf;

    if (q >= 0) {
        queryPath = ctx.data.images()[q].path;
        qf = ctx.features(q, ctx.data);
    } else {
        qf = ctx.extractor.extract(queryPath);
    }

    if (qf.descriptors.empty()) {
        std::cerr << "No features found in query image" << std::endl;
        return 1;
    }

    buildIndex(o, ctx, cb, b, bow, vlad);

    // Encode the query using the same vocabulary.
    cv::Mat queryVector;

    if (q >= 0) {
        queryVector = b.vectors[q];
    } else {
        cv::Mat descriptors = ctx.encodingDescriptors(qf);

        if (opt(o, "method", "vlad") == "bow") {
            queryVector = bow.weight(bow.histogram(descriptors));
        } else {
            queryVector = vlad.encode(descriptors);
        }
    }

    // Retrieve and optionally re-rank candidates.
    std::vector<int> ranked;

    for (const auto& r : b.index.search(queryVector)) {
        if (r.first != q) {
            ranked.push_back(r.first);
        }
    }

    const int R = std::stoi(opt(o, "rerank", "0"));

    if (R > 0) {
        ranked = rerankTop(ctx, makeVerifier(o), qf, ranked, R);
    }

    const int top = std::stoi(opt(o, "top", "5"));
    const int H = 240;

    // Prepare images for visualization.
    auto tile = [&](const std::string& path, cv::Scalar border) {
        cv::Mat im = cv::imread(path);

        if (im.empty()) return im;

        double s = static_cast<double>(H) / im.rows;
        cv::resize(im, im, cv::Size(), s, s, cv::INTER_AREA);

        cv::copyMakeBorder(im, im, 6, 6, 6, 6,
                           cv::BORDER_CONSTANT, border);

        return im;
    };

    cv::Mat grid = tile(queryPath, cv::Scalar(0, 165, 255));

    if (grid.empty()) return 1;

    std::cout << "Query: " << qname << std::endl;

    for (int r = 0; r < top &&
         r < static_cast<int>(ranked.size()); ++r) {

        int idx = ranked[r];
        cv::Scalar color(150, 150, 150);
        std::string label = "";

        // Ground truth is available only for dataset queries.
        if (q >= 0) {
            bool ok = ctx.data.sameScene(q, idx);
            color = ok ? cv::Scalar(0, 200, 0)
                       : cv::Scalar(0, 0, 230);

            label = ok ? " correct" : " wrong";
        }

        std::cout << r + 1 << ". "
                  << ctx.data.images()[idx].name
                  << label << std::endl;

        cv::Mat result = tile(ctx.data.images()[idx].path, color);

        if (!result.empty()) {
            cv::hconcat(grid, result, grid);
        }
    }

    std::string out = opt(o, "out",
        "results/search_" + fs::path(qname).stem().string() + ".jpg");

    if (fs::path(out).has_parent_path()) {
        fs::create_directories(fs::path(out).parent_path());
    }

    if (!cv::imwrite(out, grid)) return 1;

    std::cout << "Saved " << out << std::endl;

    return 0;
}

void usage() {
    std::cout << "Usage:\n"
              << "  vlad_search extract  --images DIR\n"
              << "  vlad_search vocab    --images DIR --k 64 [--train-images DIR]\n"
              << "  vlad_search evaluate --images DIR --vocab FILE [--method vlad|bow] [--rerank 20]\n"
              << "  vlad_search search   --images DIR --vocab FILE --query 100000.jpg [--rerank 20]\n"
              << "See the top of apps/vlad_search.cpp for all options.\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 0; }
    std::string cmd = argv[1];
    auto o = parseOptions(argc, argv);
    if (cmd == "extract") return cmdExtract(o);
    if (cmd == "vocab") return cmdVocab(o);
    if (cmd == "evaluate") return cmdEvaluate(o);
    if (cmd == "search") return cmdSearch(o);
    usage();
    return 1;
}
