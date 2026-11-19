#pragma once
#include <Eigen/Dense>
#include <cstddef>
#include <string>
#include <vector>

namespace offline_joint {
struct Frame {
    int id{};
    Eigen::Matrix4d pose{Eigen::Matrix4d::Identity()};
    std::vector<Eigen::Vector3f> points; // Exact scan-end deskew, before final voxel fusion.
    bool fixed{};
};
struct Config {
    double cell_size{.30};
    double measurement_sigma{.012};
    double position_prior_sigma{.015};
    double rotation_prior_sigma{.0035};
    double relative_position_sigma{.004};
    double relative_rotation_sigma{.001};
    double max_translation{.025};
    double max_rotation{.0087};
    int iterations{5};
    std::size_t max_points_per_frame{3500};
};
struct Report {
    bool accepted{};
    std::size_t planes{};
    std::size_t validation_points{};
    std::size_t validation_planes{};
    double validation_before{};
    double validation_after{};
    double max_translation{};
    double max_rotation{};
    double objective_before{};
    double objective_after{};
    int iterations{};
    std::string reason{"insufficient_support"};
};
// Transactional: frames are modified only when withheld cross-frame residuals
// improve and the complete bounded candidate passes all pose and continuity gates.
Report refine(std::vector<Frame>& frames, const Config& config = {});
}
