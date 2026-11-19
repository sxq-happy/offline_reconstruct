#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace offline_lio {

struct ImuSample {
    std::int64_t stamp_ns{};
    Eigen::Vector3d gyro{Eigen::Vector3d::Zero()};
    Eigen::Vector3d accel{Eigen::Vector3d::Zero()};
};

struct LidarPoint {
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    std::uint32_t offset_ns{};
};

struct MotionKnot {
    std::int64_t stamp_ns{};
    Eigen::Matrix3d world_from_imu_rotation{Eigen::Matrix3d::Identity()};
    Eigen::Vector3d world_from_imu_translation{Eigen::Vector3d::Zero()};
};

struct Config {
    Eigen::Matrix3d lidar_to_imu_rotation{Eigen::Matrix3d::Identity()};
    Eigen::Vector3d lidar_to_imu_translation{Eigen::Vector3d::Zero()};
    Eigen::Vector3d initial_gyro_bias{Eigen::Vector3d::Zero()};
    Eigen::Vector3d initial_accel_mean{0.0, 0.0, 9.80665};
    double accel_scale{1.0};
    double voxel_size{0.5};
    double plane_threshold{0.0025};
    double registration_voxel{0.05};
    double blind{0.8};
    double max_range{60.0};
    // Diagnostic switch until validated against a capture. Range error is
    // projected onto the plane normal; angular error grows with range.
    bool probabilistic_measurements{false};
    // Experimental spatially bounded plane association; enable only after
    // replaying the same raw observations against the legacy association.
    bool bounded_plane_association{false};
    // Isolated replay experiments. The existing launcher leaves both off.
    bool manifold_prior{false};
    bool sample_noise_covariance{false};
    // Diagnostic alternative: fit a plane from nearby actual map returns.
    // Zero preserves the existing adaptive-voxel map.
    int nearest_plane_samples{0};
    // Replay-only fixed-prior outer iterations: recompute intra-scan motion
    // from the corrected end velocity and biases before registering again.
    int redeskew_iterations{0};
    double range_sigma{0.02};
    double angle_sigma_rad{0.0008726646259971648}; // 0.05 degrees
    double gyro_noise{0.3};
    double accel_noise{0.5};
    double gyro_bias_noise{1e-4};
    double accel_bias_noise{1e-4};
    int max_iterations{5};
    double map_half_extent{100.0};
    double map_slide_distance{8.0};
    // An explicitly validated startup interval in the corrected IMU clock.
    // No motion-threshold extrapolation beyond its recorded end is allowed.
    std::int64_t stationary_begin_ns{};
    std::int64_t stationary_end_ns{};
};

struct Result {
    bool usable{};
    bool lidar_corrected{};
    bool stationary_locked{};
    Eigen::Matrix4d world_from_lidar{Eigen::Matrix4d::Identity()};
    std::vector<Eigen::Vector3f> deskewed_points;
    std::vector<MotionKnot> motion;
    double fitness{};
    double rmse{};
    std::size_t effective_points{};
    std::string reason;
};

class FastLioOffline {
public:
    FastLioOffline(std::vector<ImuSample> imu, Config config);
    ~FastLioOffline();
    FastLioOffline(FastLioOffline&&) noexcept;
    FastLioOffline& operator=(FastLioOffline&&) noexcept;
    FastLioOffline(const FastLioOffline&) = delete;
    FastLioOffline& operator=(const FastLioOffline&) = delete;

    Result process(std::int64_t scan_begin_ns, std::int64_t next_scan_begin_ns,
                   const std::vector<LidarPoint>& points);

    static Eigen::Vector3f deskewPoint(const LidarPoint& point,
                                       const std::vector<MotionKnot>& motion,
                                       const Config& config);
    const Config& config() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace offline_lio
