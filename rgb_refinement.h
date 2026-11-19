#pragma once

#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

// Fixed-geometry, multi-view direct photometric adjustment. This does not
// change LiDAR XYZ, intrinsics, extrinsics, or timestamps. It is not 3DGS.
namespace offline_rgb {
struct CameraModel {
    int width{}, height{};
    double fx{}, fy{}, cx{}, cy{};
    std::array<double,5> distortion{}; // k1,k2,p1,p2,k3
};
struct Frame {
    std::uint32_t id{};
    Eigen::Matrix4d worldToCamera{Eigen::Matrix4d::Identity()};
    std::vector<float> gray; // full resolution, 0..255
    std::vector<float> depth; // camera Z, including non-RGB LiDAR geometry
    // Same affine transfer is applied to all RGB channels, avoiding an
    // unconstrained white-balance change. Not radiometric calibration.
    double gain{1.0}, bias{};
};
struct Config {
    int maxPairGap{3};
    int samplesPerPair{500};
    int minTraining{120};
    int minValidation{50};
    double maxTranslation{0.025};
    double maxRotationDeg{0.75};
    bool exposure{true};
    bool adjustPose{true};
    // Optional original poses: geometry must also respect the cumulative
    // trust region after a previous photometric correction.
    std::vector<Eigen::Matrix4d> referenceWorldToCamera;
};
// Frozen held-out correspondences, exported for comparison with alternative
// camera poses. They are never used to fit or tune the accepted correction.
struct GeometryAuditObservation {
    std::uint32_t imageA{},imageB{};
    Eigen::Vector2d pixelA,pixelB;
    Eigen::Vector3d normal;
    double distance{};
    bool affected{};
};
struct GeometryReport {
    bool accepted{};
    std::string reason{"not_run"};
    int attempted{}, matches{}, training{}, tuning{}, validation{}, changedFrames{};
    int patchRejected{}, ambiguous{}, curvatureRejected{}, cycleRejected{};
    double beforeMean{}, afterMean{}, beforeP90{}, afterP90{}, acceptedScale{};
    double maxTranslation{}, maxRotationDeg{};
    int eligibleFrames{}, optimizedMatches{};
    double tuningBefore{}, tuningAfter{}, trainingBefore{}, trainingAfter{};
    std::vector<int> frameTraining,frameTuning,frameAudit;
    std::vector<double> frameTuningBefore,frameTuningAfter;
    std::vector<GeometryAuditObservation> auditObservations;
};
// Image correspondences constrained by local LiDAR planes. Symmetric pixel
// transfer, rather than brightness difference, measures geometric alignment.
// XYZ, calibration and timing remain fixed. Rejected calls are transactional.
GeometryReport refineGeometry(std::vector<Frame>& frames,
                              const std::vector<Eigen::Vector3f>& world,
                              const CameraModel& model,const Config& config = {});
struct Report {
    bool accepted{};
    std::string reason{"not_run"};
    int pairs{}, training{}, tuning{}, validation{}, changedFrames{};
    double beforeMean{}, afterMean{}, beforeP90{}, afterP90{};
    double tuningBefore{}, tuningAfter{}, acceptedScale{};
    double maxTranslation{}, maxRotationDeg{};
};
// Bounded caller-owned window. Input frames change only after all validation
// gates pass. Training, step tuning and final audit use separate spatial
// cells. This validation is not an independent geometric survey.
Report refine(std::vector<Frame>& frames, const std::vector<Eigen::Vector3f>& world,
              const CameraModel& model, const Config& config = {});
// Shared projection used by optimizer and tests; retains all five distortion
// terms and rejects the non-monotonic radial branch.
bool project(const Eigen::Vector3d& cameraPoint, const CameraModel& model,
             double& u, double& v);
// Symmetric exposure-normalized error. A common reduction of both gains
// cannot improve the objective by simply darkening every photograph.
double photometricDifference(double correctedA, double correctedB,
                             double logGainA, double logGainB);
} // namespace offline_rgb
