#pragma once

#include <cstdint>
#include <limits>
#include <vector>

namespace offline_surface {

// Disk records deliberately contain no Eigen members/alignment padding.
// weight is accumulated observation confidence; count remains frame support.
// The view vector is the confidence-weighted mean direction towards the sensor.
struct Point {
    float x{}, y{}, z{};
    float r{}, g{}, b{};
    std::uint64_t count{1};
    float weight{1.0f};
    float vx{}, vy{}, vz{};
    // Stable 1-based RGB index; zero means no single known source image.
    std::uint32_t sourceImage{};
    // NaN is unknown (including VXF1..3); a measured zero is valid.
    float intensity{std::numeric_limits<float>::quiet_NaN()};
};
static_assert(sizeof(Point) == 56, "VXF4 point layout changed");

struct Config {
    // Reconstruct one locally supported sheet across output voxel boundaries.
    // Kept separate from the legacy partial quadratic smoothing for A/B replay.
    bool reconstructSurface{false};
    double reconstructionRadius{0.24};
    double reconstructionMaxDisplacement{0.04};
    double reconstructionStrength{0.90};
    // Experimental: sample the whole physical support radius, rather than
    // allowing a nearest-neighbour cap to shrink it in dense revisits.
    bool reconstructionWideSupport{false};
    // Independent experiment: scale-adaptive support and robust model consensus.
    bool reconstructionMultiscale{false};
    // Prefer a precise fine-scale sheet over a conflicting broad model at a
    // measurement already consistent with fine geometry. Production opts in.
    bool reconstructionFineGuard{false};
    // Experimental two-plane mixture; real-data support not yet validated.
    bool reconstructionCorners{false};
    // Dense 10 mm seeds with 16/24/48 mm supports at the default radius.
    // Independent consensus, bounded normal-only motion; no output refitting.
    bool reconstructionDetails{false};
    // Independently reconstruct two resolved nearby sheets without mixing
    // their observations. Requires bimodality, opposing outward sensor views,
    // parallel normals and consensus. Missing views never justify a split.
    bool reconstructionLayers{false};
    bool cleanup{false};
    double radius{0.12};
    double modelVoxel{0.02};
    double maxDisplacement{0.025};
    // Partial denoising: retain measurement shape instead of projecting
    // every observation almost completely onto an estimated polynomial.
    double strength{0.35};
    // Prefer a plane only when curvature is not supported by the samples.
    // Stronger denoising additionally requires agreement of nearby models.
    bool adaptivePlanar{true};
    bool modelConsensus{true};
    double rejectionDistance{0.045};
    int minNeighbors{16};
    int maxNeighbors{128};
};

struct Stats {
    std::uint64_t models{};
    std::uint64_t corrected{};
    std::uint64_t rejected{};
    std::uint64_t unchanged{};
    std::uint64_t planarModels{};
    std::uint64_t adaptiveCorrected{};
    std::uint64_t consensusCorrected{};
    std::uint64_t reconstructionModels{};
    std::uint64_t reconstructionAmbiguous{};
    std::uint64_t reconstructionNoSupport{};
    std::uint64_t reconstructionNormalConflict{};
    std::uint64_t reconstructionDepthConflict{};
    std::uint64_t reconstructionProtected{};
    std::uint64_t reconstructionLimited{};
    std::uint64_t cornerModels{}, cornerCorrected{};
    std::uint64_t detailModels{}, detailCorrected{};
    std::uint64_t layerModels{}, layerCorrected{}, layerAmbiguous{};
    double displacementSum{};
    double maxDisplacement{};
    void add(const Stats& other);
};

// Fit robust, view-weighted quadratic surfels to a spatially sampled model.
// Only requested core points are emitted; halo points are read-only support.
// Preserve coherent thin/sharp structures; cleanup rejects unsupported bands.
std::vector<Point> fuse(const std::vector<Point>& points,
                        const std::vector<int>& coreIndices,
                        const Config& config, Stats& stats);

}  // namespace offline_surface
