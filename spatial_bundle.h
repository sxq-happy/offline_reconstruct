#pragma once
#include "multi_scan_refinement.h"
namespace offline_bundle {
struct Config {
    double cellSize{.5};
    double maxPlaneSigma{.025};
    double positionPrior{.05}, rotationPrior{.012};
    double relativePositionPrior{.012}, relativeRotationPrior{.003};
    double maxTranslation{.08}, maxRotation{.025};
    int iterations{12};
    std::size_t pointsPerFrame{1800};
    // Slow pose drift must not be fitted independently to each noisy sweep.
    // One shared correction knot per N scans; 10 scans is about one second.
    int correctionStride{10};
};
struct Trial {
    double scale{}, before{}, after{};
    std::vector<int> regressedFrames;
};
struct Report {
    bool accepted{};
    std::size_t planes{}, validationPlanes{}, validationPoints{};
    double before{}, after{}, maxTranslation{}, maxRotation{};
    std::vector<Trial> trials;
    std::string reason{"insufficient_overlap"};
};
// Global spatial associations include revisits far apart in time. Whole
// spatial cells are withheld. Input scan-local returns never change.
Report refine(std::vector<offline_joint::Frame>& frames, const Config& config = {});
}
