// Long-format offline LiDAR/RGB reconstruction.
//
// This is the C++ replacement for offline_reconstruct.py.  It intentionally
// has no ROS2 dependency: rosbag2's SQLite/ROS-CDR data is read directly,
// while PCL performs the desktop ICP/filtering work and Qt decodes JPEGs.
// The input format is windows_lio_raw_v3 only:
//   raw_lidar_imu_rosbag2/*.db3 + images/*.jpg + rgb_frames.csv
//
// The implementation replays scans in bounded passes (registration, optional
// refinement, then fusion), so a long capture never keeps all raw points in RAM.

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#if defined(OFFLINE_HAVE_CERES)
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#endif
#include <QCoreApplication>
#include <QImageReader>
#include <QImage>
#include <QString>

#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/radius_outlier_removal.h>
#include <pcl/features/normal_3d.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/registration/gicp.h>
#include <pcl/common/transforms.h>

#include <sqlite3.h>

// Optional BTC place-recognition backend.  The CMake target compiles the
// upstream implementation with local no-ROS shims. BTC is the default for
// repeated industrial geometry; --no-btc-loop selects Scan Context directly.
#include "include/btc.h"
#include "fast_lio_offline.h"
#include "multi_scan_refinement.h"
#include "rgb_refinement.h"
#include "surface_fusion.h"
#include "segment_color.h"
#include "intensity_color.h"
#include "spatial_bundle.h"
#include "preview_cloud.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <queue>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using Vec3d = Eigen::Vector3d;
using Vec3f = Eigen::Vector3f;
using Mat4d = Eigen::Matrix4d;
using Mat4f = Eigen::Matrix4f;
using Cloud = pcl::PointCloud<pcl::PointXYZ>;
using CloudPtr = Cloud::Ptr;

namespace {

constexpr std::array<double, 3> kDefaultGyroBias{0.0003, -0.0094, -0.0011};
constexpr float kPi = 3.14159265358979323846f;

struct Options {
    fs::path root;
    fs::path output;
    // Camera-only override: raw IMU/LiDAR calibration and timing remain tied
    // to the capture. Historical sensor snapshots are never rewritten.
    fs::path cameraExtrinsics;
    bool captureCameraExtrinsics = false;
    bool currentCameraExtrinsics = false;
    fs::path externalImuTrajectory;
    // Optional accepted pre-surface VXF4 records for reproducible geometry
    // comparisons, including actual sensor views and observation confidence.
    fs::path surfaceAuditDir;
    float icpVoxel = 0.05f;
    float mapVoxel = 0.010f;
    // Output sampling does not change sensor accuracy or registration.
    // Keep a practical 10 mm map; explicit voxel options retain fine-detail
    // 5 mm exports without collecting the same raw data again.
    float lidarMapVoxel = 0.010f;
    // Registration map resolution is independent of the exported map voxel.
    double lioVoxelOverride = 0.0;
    double lioPlaneThresholdOverride = 0.0;
    double minIcpFitness = 0.70;
    double maxIcpRmse = 0.18;
    double maxTranslationSpeed = 2.5;
    double maxRotationSpeedDeg = 120.0;
    double registrationTranslationMargin = 0.10;
    double registrationRotationMarginDeg = 4.0;
    // GICP may report an excellent score after sliding onto a repeated plane.
    // Its attitude correction must remain close to the independently measured
    // gyro increment, otherwise a high fitness value is not pose evidence.
    double maxImuRotationCorrectionDeg = 8.0;
    bool startupStaticLock = true;
    // Larger bounded batches reduce VXF file count and multi-pass merge I/O.
    // The batch is still bounded, so capture duration does not affect peak
    // memory linearly.
    std::size_t fusionCachePoints = 750000;
    std::size_t fusionMergeFanIn = 8;
    double denoiseStd = 1.8;
    double lidarDenoiseStd = 2.2;
    bool multiViewSupportFilter = true;
    std::uint64_t lidarMinFrameSupport = 2;
    int supportMinNeighbors = 2;
    double supportRadius = 0.04;
    // Legacy CLI compatibility: final filtering is now always spatially
    // streamed, regardless of total map size.
    std::size_t maxDenoisePoints = 3000000;
    // Final products are spatially partitioned on disk.  Four-metre tiles
    // keep peak memory independent of total map size while still giving SOR
    // enough local surface statistics for pipe racks and outdoor structures.
    double denoiseTileSize = 4.0;
    double denoiseHalo = 0.20;
    int denoiseMeanK = 20;
    int lidarDenoiseMeanK = 16;
    double isolationRadius = 0.08;
    int isolationMinNeighbors = 2;
    // Sparse narrow structures need a wider neighbourhood than isolated
    // returns; the planar residual gate below removes edge fuzz separately.
    double lidarIsolationRadius = 0.12;
    int lidarIsolationMinNeighbors = 2;
    std::size_t maxIsolationPoints = 3000000;  // Legacy CLI compatibility.
    // Edge-aware LiDAR cleanup: remove points that are far from a locally
    // planar neighbourhood, while preserving non-planar pipes and thin
    // structures. This is intentionally disabled for the RGB product.
    bool edgePlaneDenoise = true;
    int edgePlaneK = 20;
    double edgePlaneResidual = 0.018;
    double edgePlanarityRatio = 0.08;
    bool surfaceFusion = true;
    offline_surface::Config surface = [] {
        offline_surface::Config config;
        config.reconstructSurface = true;
        config.reconstructionWideSupport = true;
        config.reconstructionMultiscale = true;
        config.reconstructionFineGuard = true;
        config.reconstructionDetails = true;
        return config;
    }();
    bool denseRgb = true;
    // Optional normal export for surface reconstruction tools.
    bool exportNormals = false;
    float normalRadius = 0.08f;
    // Keep a recent verified submap for the front end.  Twelve frames is the
    // empirically stable default for the MID360 capture: it covers about
    // 1.2 s at 10 Hz without mixing too many repeated wall/pipe surfaces into
    // one GICP target.  A narrow-map retry is also used when a user selects a
    // larger window for difficult outdoor motion.
    std::size_t localMapFrames = 12;
    double blind = 0.8;
    double maxRange = 60.0;
    // Default scalar reflectivity display. Legacy geometric regions remain
    // an explicit option; camera RGB is a separate output product.
    std::string lidarColorMode{"reflectivity"};
    bool intensityGray{false};
    double intensityLow{0.0}, intensityHigh{255.0};
    bool intensityAuto{true};
    mutable bool previewIntensityLocked{false};
    mutable double previewIntensityLow{0.},previewIntensityHigh{255.};
    double lidarColorNear = 0.0;
    double lidarColorFar = 12.0;
    double lidarColorGamma = 1.0;
    int lidarColorBands = 256;
    // RGB is kept only for images with enough local edge energy.  Geometry is
    // always retained and receives LiDAR depth colour when an image is
    // rejected, so a blurred exposure cannot damage the map.
    double minImageSharpness = 12.0;
    std::size_t imageCacheSize = 128;
    bool rgbKeyframes = false;
    bool rgbBestColor = true;
    bool rgbSurfaceFusion = true;
    bool rgbMapReprojection = true;
    bool rgbFromLidarGeometry = true;
    bool rgbCoverageSelection = true;
    // Ranked multi-view projection with occlusion checking, exposure/pose
    // refinement, and local patch camera consistency is the default export
    // path. Direct per-scan pairing remains available via --rgb-direct-color.
    bool rgbDirectColor = false;
    bool rgbOcclusionCheck = true;
    bool rgbPhotometricRefinement = true;
    bool rgbGeometricRefinement = true;
    bool rgbExposureCorrection = true;
    bool rgbColorHarmonization = true;
    bool rgbMultiViewBlend = false;
    bool rgbPatchConsistency = true;
    bool rgbSeamLeveling = true;
    double rgbPatchSize = 0.15;
    fs::path recolorFrom;
    bool exportRgbKeyframes = false;
    double rgbKeyframeTranslation = 0.03;
    double rgbKeyframeRotationDeg = 1.5;
    double rgbKeyframeSeconds = 2.0;
    std::string rgbClock{"header"};
    double maxRgbPairingSec = 0.075;
    double imageTimeOffsetOverride = std::numeric_limits<double>::quiet_NaN();
    int maxScans = 0;
    Vec3d gyroBias = Vec3d(kDefaultGyroBias[0], kDefaultGyroBias[1], kDefaultGyroBias[2]);
    bool gyroBiasOverride = false;
    // Keep the conservative front end as the default.  The IMU-assisted
    // point-to-plane path is useful for clean, well-calibrated captures, but
    // an incorrect IMU/extrinsic calibration can pull every scan into a false
    // local minimum and create the striped/duplicated map seen in the field.
    bool useEskfPrediction = false;
    // Match the real-time mapper's geometric front end by default: a
    // persistent adaptive voxel-plane map with an IMU-seeded iterated
    // point-to-plane update.  --gicp remains available for A/B diagnostics.
    bool usePointToPlane = true;
    // The production path is the tightly coupled LiDAR-inertial front end.
    // The previous registration pipeline remains available only for A/B
    // diagnosis with --frontend legacy.
    std::string frontend{"fast-lio"};
    bool poseGraph = true;
    bool finalPoseRefinement = true;
    bool localMultiScan = false; // Experimental: no demonstrated real-capture gain yet.
    bool spatialBundle = false; // Independent global spatial BA candidate, validated before commit.
    bool lidarOnly = false;
    int jointWindowScans = 15; // Explicit bounded trial; no default behavior change.
    double refinementMaxTranslation = 0.10;
    double refinementMaxRotationDeg = 2.5;
    int keyframeStride = 5;
    // Bound pose-graph memory for long captures.  The final map is rebuilt
    // from the raw bag, so reducing loop-closure keyframes does not reduce
    // final point density.
    std::size_t maxPoseGraphKeyframes = 1800;
    int loopMinSeparation = 20;
    // A position-only gate fails as soon as odometry drift moves a revisit
    // more than a few metres away.  Geometry signatures below provide a
    // rotation-tolerant fallback; this radius remains a cheap first filter.
    double loopSearchRadius = 12.0;
    int maxLoopCandidates = 4;
    double loopMinFitness = 0.60;
    double loopMaxRmse = 0.08;
    // Optional upstream BTC (Binary Triangle Combined) place-recognition
    // backend.  It is deliberately opt-in while it is being validated against
    // the established Scan Context retrieval path.
    // Pipe racks and repeated industrial structures are poorly represented by
    // a height-only Scan Context descriptor.  Use upstream BTC by default and
    // retain Scan Context as an automatic fallback when BTC validates no edge.
    bool btcLoop = true;
    int btcMaxCandidates = 5;
    int btcMinSeparation = 20;
    double btcSimilarityThreshold = 0.70;
    double btcIcpThreshold = 0.50;
    double btcVoxelSize = 1.0;
    // The preview is an intentionally decoupled, low-rate artifact.  It is
    // never used as a registration input and can be disabled for batch runs.
    bool preview = true;
    // Resume only the disk-backed fusion/finalization stage from an existing
    // .offline_fusion_cpp directory.  This is deliberately opt-in so a new
    // reconstruction cannot accidentally mix stale chunks from an older run.
    bool resumeFusion = false;
    // Publish about twice per second for a 10 Hz MID360 stream.  The viewer
    // itself renders at ~30 FPS between these snapshots.
    int previewInterval = 5;
    float previewVoxel = 0.03f;
    // Preview only; final PLY exports remain full resolution.  50k keeps
    // snapshot writes light enough for smooth interaction on ordinary PCs.
    std::size_t previewMaxPoints = 50000;
    fs::path previewDir;
};

struct LidarPoint {
    float x{};
    float y{};
    float z{};
    std::uint8_t reflectivity{};
    std::uint8_t tag{};
    std::uint8_t line{};
    std::uint32_t offsetNs{};
};

struct ImuSample {
    std::int64_t stamp{};
    Vec3d gyro{Vec3d::Zero()};
    Vec3d accel{Vec3d::Zero()};
    Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
};

struct RgbMeta {
    std::int64_t receiveNs{};
    std::int64_t alignedReceiveNs{};
    std::int64_t imageStampNs{};
    fs::path image;
};

struct ScanMeta {
    int index{};
    // Source location in the rosbag split.  The index pass may globally sort
    // scans by the sensor clock, so replay must use these stable identifiers
    // instead of assuming that split-file order is chronological.
    int dbFileIndex{-1};
    std::int64_t messageId{};
    std::int64_t stamp{};
    std::uint64_t timebase{};
    std::uint32_t pointCount{};
    std::int64_t imageStamp{};
    std::int64_t imageReceive{};
    std::int64_t imageDelta{};
    fs::path image;
};

struct AcceptedScan {
    int scanIndex{};
    Mat4f initialPose{Mat4f::Identity()};
    Mat4f optimizedPose{Mat4f::Identity()};
    double fitness{};
    double rmse{};
    int projected{};
    int validPoints{};
    // Registration may fall back to the lossless raw sweep when gyro deskew
    // is inconsistent with the map.  Final fusion must reproduce that same
    // point convention instead of silently deskewing it again.
    bool usedRawFallback{};
    // Exact scan-local translation correction used by processedPoints()
    // during front-end registration. Final refinement and fusion must reuse
    // this value; deriving another correction from pose-graph poses changes
    // the shape of the scan after it has already been registered.
    Vec3f translationDeskewLocal{Vec3f::Zero()};
    // Compact continuous-time IMU trajectory used by the FAST-LIO front end.
    // Final fusion reuses these exact knots so it cannot silently apply a
    // different deskew model from the one used for registration.
    std::vector<offline_lio::MotionKnot> lioMotion;
    bool stationaryLocked{};
};

struct TrajectoryRow {
    int index{};
    std::int64_t stamp{};
    Vec3f position{Vec3f::Zero()};
    double fitness{};
    double rmse{};
    int projected{};
    int validPoints{};
    bool accepted{};
    std::string reason;
};

struct Calibration {
    int imageWidth{640};
    int imageHeight{480};
    double fx{};
    double fy{};
    double cx{};
    double cy{};
    std::array<double, 5> distortion{};
    Eigen::Matrix3d lidarToCameraR{Eigen::Matrix3d::Identity()};
    Vec3d lidarToCameraT{Vec3d::Zero()};
    Eigen::Matrix3d lidarToImuR{Eigen::Matrix3d::Identity()};
    Vec3d lidarToImuT{Vec3d::Zero()};
    // Sensor header time plus the explicitly calibrated image offset.
    double imageTimeOffsetSec{};
    // Match FAST-LIVO2's IMU callback: corrected IMU time is the raw header
    // time minus time_offset.imu_time_offset.
    double imuTimeOffsetSec{};
    double lioVoxelSize{0.5};
    double lioPlaneThreshold{0.0025};
    // A capture-side static initialization snapshot.  This is deliberately
    // kept separate from the raw IMU stream: the same raw samples can be
    // reprocessed with a different bias if a later calibration is available.
    struct ImuInitialization {
        bool valid{};
        std::int64_t startStampNs{};
        std::int64_t endStampNs{};
        double durationSec{};
        std::size_t sampleCount{};
        Vec3d gyroBias{Vec3d::Zero()};
        Vec3d accelMean{Vec3d::Zero()};
        Vec3d gravityBody{Vec3d::Zero()};
        double accelScale{1.0};
        double gyroStdNorm{};
        double accelNormStd{};
    } imuInitialization;
};

using WeightedPoint = offline_surface::Point;

struct VoxelKey {
    std::int64_t x{};
    std::int64_t y{};
    std::int64_t z{};
    bool operator==(const VoxelKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct VoxelHash {
    std::size_t operator()(const VoxelKey& key) const noexcept {
        std::uint64_t h = static_cast<std::uint64_t>(key.x) * 0x9e3779b185ebca87ULL;
        h ^= static_cast<std::uint64_t>(key.y) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<std::uint64_t>(key.z) + 0xc2b2ae3d27d4eb4fULL + (h << 6) + (h >> 2);
        return static_cast<std::size_t>(h);
    }
};

struct VoxelAccumulator {
    double sx{};
    double sy{};
    double sz{};
    double sr{};
    double sg{};
    double sb{};
    double weight{}, svx{}, svy{}, svz{};
    double intensitySum{}, intensityWeight{};
    std::uint64_t count{};
    float bestScore{-1.0f};
    std::array<float, 3> bestColor{};
    std::uint32_t bestSourceImage{};
};

std::string readText(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

std::string lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

std::vector<std::string> splitCsv(const std::string& line) {
    std::vector<std::string> parts;
    std::string current;
    bool quoted = false;
    for (char c : line) {
        if (c == '"') {
            quoted = !quoted;
        } else if (c == ',' && !quoted) {
            parts.push_back(current);
            current.clear();
        } else {
            current.push_back(c);
        }
    }
    parts.push_back(current);
    return parts;
}

std::vector<double> yamlArray(const std::string& text, const std::string& key) {
    const std::size_t keyPos = text.find(key);
    if (keyPos == std::string::npos) return {};
    const std::size_t open = text.find('[', keyPos);
    const std::size_t close = text.find(']', open == std::string::npos ? keyPos : open);
    if (open == std::string::npos || close == std::string::npos) return {};
    std::string body = text.substr(open + 1, close - open - 1);
    for (char& c : body) {
        if (c == ',' || c == '\n' || c == '\r') c = ' ';
    }
    std::istringstream in(body);
    std::vector<double> values;
    double value{};
    while (in >> value) values.push_back(value);
    return values;
}

double yamlScalar(const std::string& text, const std::string& key, double fallback,
                  bool required = false) {
    const std::regex expression("(?:^|\\n)\\s*" + key + "\\s*:\\s*([-+0-9.eE]+)");
    std::smatch match;
    if (std::regex_search(text, match, expression)) return std::stod(match[1].str());
    if (required) throw std::runtime_error("missing YAML key " + key);
    return fallback;
}

bool yamlBool(const std::string& text, const std::string& key, bool fallback) {
    const std::regex expression("(?:^|\\n)\\s*" + key + "\\s*:\\s*(true|false|1|0)",
                                std::regex_constants::icase);
    std::smatch match;
    if (!std::regex_search(text, match, expression)) return fallback;
    const std::string value = lower(match[1].str());
    return value == "true" || value == "1";
}

std::int64_t yamlTimestamp(const std::string& text, const std::string& key) {
    // Epoch nanoseconds must not pass through double (which loses low bits).
    const std::regex expression("(?:^|\\n)\\s*" + key + "\\s*:\\s*([0-9]+)(?:[ \\t]*)(?:\\r?\\n|$)");
    std::smatch match;
    return std::regex_search(text, match, expression) ? std::stoll(match[1].str()) : 0;
}

bool finiteVec3(const Vec3d& value) {
    return value.allFinite();
}

fs::path captureConfigPath(const fs::path& root, const fs::path& fallback, const char* filename,
                           bool preferFallback = false) {
    const fs::path captured = root / filename;
    if (preferFallback && !fallback.empty()) {
        const fs::path local = fallback / filename;
        if (fs::is_regular_file(local)) return local;
    }
    if (fs::is_regular_file(captured) || fallback.empty()) return captured;
    return fallback / filename;
}

Calibration loadCalibration(const fs::path& root, const fs::path& cameraExtrinsics = {},
                            const fs::path& fallback = {}, bool preferFallback = false) {
    const fs::path cameraPath = captureConfigPath(root, fallback, "camera_pinhole.yaml", preferFallback);
    const fs::path midPath = captureConfigPath(root, fallback, "mid360.yaml", preferFallback);
    if (!fs::is_regular_file(midPath)) {
        throw std::runtime_error("mid360.yaml is missing; use run_cpp.bat with the workstation calibration for raw captures");
    }
    const bool hasCameraCalibration = fs::is_regular_file(cameraPath);
    const std::string camera = hasCameraCalibration ? readText(cameraPath) : std::string{};
    const std::string mid = readText(midPath);
    Calibration c;
    if (hasCameraCalibration) {
        c.imageWidth = static_cast<int>(yamlScalar(camera, "width", 640));
        c.imageHeight = static_cast<int>(yamlScalar(camera, "height", 480));
        c.fx = yamlScalar(camera, "fx", 0.0, true);
        c.fy = yamlScalar(camera, "fy", 0.0, true);
        c.cx = yamlScalar(camera, "cx", 0.0, true);
        c.cy = yamlScalar(camera, "cy", 0.0, true);
        c.distortion = {yamlScalar(camera, "d0", 0.0, true), yamlScalar(camera, "d1", 0.0, true),
                        yamlScalar(camera, "d2", 0.0, true), yamlScalar(camera, "d3", 0.0, true),
                        yamlScalar(camera, "k3", yamlScalar(camera, "d4", 0.0))};
    } else {
        std::cout << "camera_pinhole.yaml not present; RGB projection disabled\n";
    }
    const std::string cameraTransform = cameraExtrinsics.empty() ? mid : readText(cameraExtrinsics);
    const auto rcl = yamlArray(cameraTransform, "Rcl");
    const auto pcl = yamlArray(cameraTransform, "Pcl");
    const auto er = yamlArray(mid, "extrinsic_R");
    const auto et = yamlArray(mid, "extrinsic_T");
    if (er.size() != 9 || et.size() != 3) {
        throw std::runtime_error("mid360.yaml is missing extrinsic_R/extrinsic_T");
    }
    if ((rcl.size() != 9 || pcl.size() != 3) && hasCameraCalibration) {
        throw std::runtime_error("mid360.yaml is missing Rcl/Pcl");
    }
    for (int i = 0; i < 9; ++i) {
        if (rcl.size() == 9) c.lidarToCameraR(i / 3, i % 3) = rcl[static_cast<std::size_t>(i)];
        c.lidarToImuR(i / 3, i % 3) = er[static_cast<std::size_t>(i)];
    }
    for (int i = 0; i < 3; ++i) {
        if (pcl.size() == 3) c.lidarToCameraT[i] = pcl[static_cast<std::size_t>(i)];
        c.lidarToImuT[i] = et[static_cast<std::size_t>(i)];
    }
    if (!c.lidarToCameraR.allFinite() || !c.lidarToCameraT.allFinite() ||
        (c.lidarToCameraR.transpose() * c.lidarToCameraR - Eigen::Matrix3d::Identity()).norm() > 1e-3 ||
        std::abs(c.lidarToCameraR.determinant() - 1.0) > 1e-3) {
        throw std::runtime_error("invalid camera extrinsics (expected p_camera = Rcl * p_lidar + Pcl)");
    }
    c.imageTimeOffsetSec = yamlScalar(mid, "img_time_offset", 0.0);
    c.imuTimeOffsetSec = yamlScalar(mid, "imu_time_offset", 0.0);
    c.lioVoxelSize = yamlScalar(mid, "voxel_size", 0.5);
    c.lioPlaneThreshold = yamlScalar(mid, "min_eigen_value", 0.0025);
    if (!std::isfinite(c.lioVoxelSize) || c.lioVoxelSize <= 0.05 || c.lioVoxelSize > 5.0) {
        c.lioVoxelSize = 0.5;
    }
    if (!std::isfinite(c.lioPlaneThreshold) || c.lioPlaneThreshold <= 0.0) {
        c.lioPlaneThreshold = 0.0025;
    }

    // The capture process writes this optional sidecar after a validated
    // stationary startup window.  Keep loading permissive so older captures
    // remain usable; the caller will run the same estimator from the first
    // ten seconds of raw IMU when this file is absent.
    const fs::path imuInitPath = root / "imu_initialization.yaml";
    if (fs::is_regular_file(imuInitPath)) {
        try {
            const std::string init = readText(imuInitPath);
            const auto gyro = yamlArray(init, "gyro_bias_rad_s");
            const auto accel = yamlArray(init, "accel_mean_m_s2");
            const auto gravity = yamlArray(init, "gravity_body_m_s2");
            if (yamlBool(init, "valid", false) && gyro.size() == 3 && accel.size() == 3) {
                c.imuInitialization.valid = true;
                c.imuInitialization.startStampNs = yamlTimestamp(init, "start_stamp_ns");
                c.imuInitialization.endStampNs = yamlTimestamp(init, "end_stamp_ns");
                c.imuInitialization.durationSec = yamlScalar(init, "duration_s", 0.0);
                c.imuInitialization.sampleCount = static_cast<std::size_t>(std::max(
                    0.0, yamlScalar(init, "sample_count", 0.0)));
                c.imuInitialization.gyroBias = Vec3d(gyro[0], gyro[1], gyro[2]);
                c.imuInitialization.accelMean = Vec3d(accel[0], accel[1], accel[2]);
                if (gravity.size() == 3) {
                    c.imuInitialization.gravityBody = Vec3d(gravity[0], gravity[1], gravity[2]);
                } else {
                    c.imuInitialization.gravityBody = -c.imuInitialization.accelMean;
                }
                c.imuInitialization.accelScale = yamlScalar(init, "accel_scale_to_m_s2", 1.0);
                c.imuInitialization.gyroStdNorm = yamlScalar(init, "gyro_std_norm_rad_s", 0.0);
                c.imuInitialization.accelNormStd = yamlScalar(init, "accel_norm_std_m_s2", 0.0);
                if (!finiteVec3(c.imuInitialization.gyroBias) ||
                    !finiteVec3(c.imuInitialization.accelMean) ||
                    !finiteVec3(c.imuInitialization.gravityBody) ||
                    !std::isfinite(c.imuInitialization.accelScale) ||
                    c.imuInitialization.accelScale <= 0.0) {
                    c.imuInitialization = {};
                }
            }
        } catch (const std::exception& error) {
            std::cout << "warning: ignoring invalid " << imuInitPath
                      << ": " << error.what() << '\\n';
        }
    }
    return c;
}

std::size_t align4(std::size_t value) { return (value + 3U) & ~std::size_t(3U); }

template <typename T>
bool readLe(const unsigned char* data, std::size_t size, std::size_t offset, T& value) {
    if (offset + sizeof(T) > size) return false;
    std::memcpy(&value, data + offset, sizeof(T));
    return true;
}

bool skipRosHeader(const unsigned char* data, std::size_t size, std::size_t& offset) {
    if (size < 12) return false;
    offset = 4; // CDR encapsulation
    offset += 8; // builtin_interfaces/Time
    std::uint32_t frameLength{};
    if (!readLe(data, size, offset, frameLength)) return false;
    offset += 4;
    if (offset + frameLength > size) return false;
    offset = align4(offset + frameLength);
    return offset <= size;
}

bool decodeCustomHeader(const unsigned char* data, std::size_t size,
                        std::uint64_t& timebase, std::uint32_t& count) {
    std::size_t offset{};
    if (!skipRosHeader(data, size, offset)) return false;
    std::uint32_t pointNum{};
    std::uint8_t lidarId{};
    std::uint8_t reserved[3]{};
    if (!readLe(data, size, align4(offset), timebase)) return false;
    offset = align4(offset) + 8;
    if (!readLe(data, size, align4(offset), pointNum)) return false;
    offset = align4(offset) + 4;
    if (!readLe(data, size, offset, lidarId)) return false;
    offset += 1;
    for (auto& byte : reserved) {
        if (!readLe(data, size, offset, byte)) return false;
        offset += 1;
    }
    std::uint32_t sequenceLength{};
    if (!readLe(data, size, align4(offset), sequenceLength)) return false;
    if (sequenceLength != pointNum || sequenceLength > 200000U) return false;
    count = pointNum;
    return align4(offset) + 4 + static_cast<std::size_t>(count) * 20U <= size + 1U;
}

bool decodeCustom(const unsigned char* data, std::size_t size,
                  std::uint64_t& timebase, std::vector<LidarPoint>& points) {
    std::size_t offset{};
    if (!skipRosHeader(data, size, offset)) return false;
    std::uint32_t pointNum{};
    std::uint8_t lidarId{};
    std::uint8_t reserved[3]{};
    offset = align4(offset);
    if (!readLe(data, size, offset, timebase)) return false;
    offset += 8;
    if (!readLe(data, size, offset, pointNum)) return false;
    offset += 4;
    if (!readLe(data, size, offset, lidarId)) return false;
    offset += 1;
    for (auto& byte : reserved) {
        if (!readLe(data, size, offset, byte)) return false;
        offset += 1;
    }
    offset = align4(offset);
    std::uint32_t sequenceLength{};
    if (!readLe(data, size, offset, sequenceLength) || sequenceLength != pointNum ||
        sequenceLength > 200000U) return false;
    offset += 4;
    if (sequenceLength > 0 && offset + static_cast<std::size_t>(sequenceLength - 1) * 20U + 19U > size) {
        return false;
    }
    points.resize(sequenceLength);
    for (std::uint32_t i = 0; i < sequenceLength; ++i) {
        const std::size_t p = offset + static_cast<std::size_t>(i) * 20U;
        LidarPoint point;
        if (!readLe(data, size, p, point.offsetNs) || !readLe(data, size, p + 4, point.x) ||
            !readLe(data, size, p + 8, point.y) || !readLe(data, size, p + 12, point.z) ||
            !readLe(data, size, p + 16, point.reflectivity) || !readLe(data, size, p + 17, point.tag) ||
            !readLe(data, size, p + 18, point.line)) {
            return false;
        }
        points[static_cast<std::size_t>(i)] = point;
    }
    return true;
}

bool decodeImu(const unsigned char* data, std::size_t size, ImuSample& sample) {
    std::size_t offset{};
    if (!skipRosHeader(data, size, offset)) return false;
    // The rosbag write timestamp is the receive time and can be several
    // hundred microseconds away from the sensor/header clock.  LiDAR
    // offset_time is expressed in the header/timebase clock, so use the IMU
    // header stamp whenever it is present.  Falling back to the bag timestamp
    // is handled by loadImu() for old or malformed messages.
    std::int32_t headerSec{};
    std::uint32_t headerNanosec{};
    if (readLe(data, size, 4, headerSec) &&
        readLe(data, size, 8, headerNanosec) && headerSec > 0) {
        sample.stamp = static_cast<std::int64_t>(headerSec) * 1000000000LL +
                       static_cast<std::int64_t>(headerNanosec);
    }
    // sensor_msgs/Imu CDR: Quaternion (4 doubles), orientation covariance
    // (9 doubles), angular velocity (3 doubles), angular covariance (9),
    // linear acceleration (3 doubles), acceleration covariance (9).
    // The former reader skipped only the quaternion and therefore integrated
    // three orientation-covariance zeros as angular velocity.
    const std::size_t base = align4(offset);
    double qx{}, qy{}, qz{}, qw{}, gx{}, gy{}, gz{}, ax{}, ay{}, az{};
    constexpr std::size_t kOrientationBytes = 4 * sizeof(double);
    constexpr std::size_t kCovarianceBytes = 9 * sizeof(double);
    const std::size_t gyroOffset = base + kOrientationBytes + kCovarianceBytes;
    const std::size_t accelOffset = gyroOffset + 3 * sizeof(double) + kCovarianceBytes;
    if (!readLe(data, size, base, qx) || !readLe(data, size, base + 8, qy) ||
        !readLe(data, size, base + 16, qz) || !readLe(data, size, base + 24, qw) ||
        !readLe(data, size, gyroOffset, gx) || !readLe(data, size, gyroOffset + 8, gy) ||
        !readLe(data, size, gyroOffset + 16, gz) || !readLe(data, size, accelOffset, ax) ||
        !readLe(data, size, accelOffset + 8, ay) || !readLe(data, size, accelOffset + 16, az)) return false;
    sample.gyro = Vec3d(gx, gy, gz);
    sample.accel = Vec3d(ax, ay, az);
    sample.orientation = Eigen::Quaterniond(qw, qx, qy, qz);
    return sample.gyro.allFinite() && sample.accel.allFinite() &&
           sample.orientation.coeffs().allFinite();
}

class SqliteDb {
public:
    explicit SqliteDb(const fs::path& path) {
        if (sqlite3_open_v2(path.string().c_str(), &db_, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK) {
            const std::string message = db_ ? sqlite3_errmsg(db_) : "unknown SQLite error";
            if (db_) sqlite3_close(db_);
            db_ = nullptr;
            throw std::runtime_error("cannot open " + path.string() + ": " + message);
        }
    }
    ~SqliteDb() { if (db_) sqlite3_close(db_); }
    SqliteDb(const SqliteDb&) = delete;
    SqliteDb& operator=(const SqliteDb&) = delete;
    sqlite3* get() const { return db_; }
private:
    sqlite3* db_{};
};

void checkSqlite(int result, sqlite3* db, const std::string& context) {
    if (result != SQLITE_OK && result != SQLITE_ROW && result != SQLITE_DONE) {
        throw std::runtime_error(context + ": " + sqlite3_errmsg(db));
    }
}

std::vector<fs::path> bagFiles(const fs::path& root) {
    const fs::path bag = root / "raw_lidar_imu_rosbag2";
    if (!fs::is_directory(bag)) throw std::runtime_error("missing " + bag.string());
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(bag)) {
        if (entry.is_regular_file() && lower(entry.path().extension().string()) == ".db3") files.push_back(entry.path());
    }
    // rosbag2 split names are commonly data_0.db3, data_1.db3, ... . A plain
    // lexical sort places data_10.db3 before data_2.db3 and creates a false
    // backwards time jump at every decimal boundary.
    const auto splitNumber = [](const fs::path& path) {
        const std::string stem = path.stem().string();
        std::size_t begin = stem.size();
        while (begin > 0 && std::isdigit(static_cast<unsigned char>(stem[begin - 1]))) --begin;
        if (begin == stem.size()) return std::pair<bool, std::uint64_t>{false, 0};
        try {
            return std::pair<bool, std::uint64_t>{true,
                static_cast<std::uint64_t>(std::stoull(stem.substr(begin)))};
        } catch (...) {
            return std::pair<bool, std::uint64_t>{false, 0};
        }
    };
    std::sort(files.begin(), files.end(), [&](const fs::path& a, const fs::path& b) {
        const auto na = splitNumber(a);
        const auto nb = splitNumber(b);
        if (na.first && nb.first && na.second != nb.second) return na.second < nb.second;
        if (na.first != nb.first) return na.first;
        return a.filename().string() < b.filename().string();
    });
    if (files.empty()) throw std::runtime_error("no .db3 file in " + bag.string());
    return files;
}

double median(std::vector<double> values);

class LongDataset {
public:
    explicit LongDataset(fs::path root, double imageTimeOffsetSec, double imuTimeOffsetSec,
                         std::string rgbClock = "header")
        : root_(std::move(root)), dbFiles_(bagFiles(root_)),
          imageTimeOffsetNs_(static_cast<std::int64_t>(std::llround(imageTimeOffsetSec * 1e9))),
          configuredImuOffsetNs_(static_cast<std::int64_t>(std::llround(-imuTimeOffsetSec * 1e9))),
          rgbClock_(std::move(rgbClock)) {
        const fs::path completionMarker = root_ / "LONG_CAPTURE_COMPLETE.json";
        if (!fs::is_regular_file(completionMarker)) {
            throw std::runtime_error("incomplete windows_lio_raw_v3 capture: LONG_CAPTURE_COMPLETE.json is missing");
        }
        const std::string completion = readText(completionMarker);
        const std::regex expectedFormat("\\\"format\\\"\\s*:\\s*\\\"windows_lio_raw_v3\\\"");
        if (!std::regex_search(completion, expectedFormat)) {
            throw std::runtime_error("unsupported capture format; expected windows_lio_raw_v3");
        }
        loadRgb();
        findTopics(dbFiles_.front());
        loadScanIndex();
        loadImu();
        alignImuToLidarClock();
    }

    const fs::path& root() const { return root_; }
    const std::vector<ImuSample>& imu() const { return imu_; }
    const std::vector<ScanMeta>& scans() const { return scans_; }
    const std::vector<RgbMeta>& rgb() const { return rgb_; }
    std::int64_t imuClockOffsetNs() const { return imuClockOffsetNs_; }

    void streamScans(const std::function<void(const ScanMeta&, const std::vector<LidarPoint>&)>& callback,
                     std::size_t limit = 0) const {
        const std::size_t expected = limit == 0 ? scans_.size() : std::min(limit, scans_.size());
        // Do not replay by split-file order.  A rosbag2 recorder may rotate a
        // database while a message is in flight, and the split boundaries are
        // not a contract that they are globally chronological.  Each indexed
        // scan carries its source (file,id), so the replay order is exactly the
        // globally sorted sensor-clock order used by registration.
        std::vector<std::unique_ptr<SqliteDb>> databases;
        std::vector<sqlite3_stmt*> statements;
        databases.reserve(dbFiles_.size());
        statements.resize(dbFiles_.size(), nullptr);
        try {
            for (const auto& path : dbFiles_) databases.push_back(std::make_unique<SqliteDb>(path));
            const char* sql = "SELECT timestamp,data FROM messages WHERE topic_id=? AND id=?";
            for (std::size_t i = 0; i < databases.size(); ++i) {
                checkSqlite(sqlite3_prepare_v2(databases[i]->get(), sql, -1, &statements[i], nullptr),
                            databases[i]->get(), "prepare lidar replay");
            }
            for (std::size_t scanIndex = 0; scanIndex < expected; ++scanIndex) {
                const auto& meta = scans_[scanIndex];
                if (meta.dbFileIndex < 0 || meta.dbFileIndex >= static_cast<int>(statements.size()) ||
                    meta.messageId <= 0) {
                    throw std::runtime_error("indexed LiDAR message has no stable source location at index " +
                                             std::to_string(scanIndex));
                }
                sqlite3_stmt* statement = statements[static_cast<std::size_t>(meta.dbFileIndex)];
                sqlite3_reset(statement);
                sqlite3_clear_bindings(statement);
                sqlite3_bind_int(statement, 1, lidarTopicId_);
                sqlite3_bind_int64(statement, 2, meta.messageId);
                if (sqlite3_step(statement) != SQLITE_ROW) {
                    throw std::runtime_error("indexed LiDAR message disappeared at index " +
                                             std::to_string(scanIndex));
                }
                const auto* blob = static_cast<const unsigned char*>(sqlite3_column_blob(statement, 1));
                const int bytes = sqlite3_column_bytes(statement, 1);
                std::uint64_t timebase{};
                std::vector<LidarPoint> points;
                if (!blob || bytes <= 0 || !decodeCustom(blob, static_cast<std::size_t>(bytes), timebase, points)) {
                    throw std::runtime_error("indexed LiDAR message failed to decode at index " +
                                             std::to_string(scanIndex));
                }
                const auto stamp = static_cast<std::int64_t>(sqlite3_column_int64(statement, 0));
                if (meta.stamp != stamp || meta.timebase != timebase) {
                    throw std::runtime_error("rosbag LiDAR replay timestamp mismatch at index " +
                                             std::to_string(scanIndex));
                }
                callback(meta, points);
            }
            for (auto* statement : statements) if (statement) sqlite3_finalize(statement);
        } catch (...) {
            for (auto* statement : statements) if (statement) sqlite3_finalize(statement);
            throw;
        }
    }

private:
    void loadRgb() {
        const fs::path path = root_ / "rgb_frames.csv";
        std::ifstream in(path);
        // RGB is optional for a pure-LiDAR reconstruction.  Keep the same
        // capture directory usable for both products; scans without an image
        // are exported with depth pseudo-colour.
        if (!in) {
            std::cout << "RGB index not present; running LiDAR-only reconstruction\n";
            return;
        }
        std::string line;
        if (!std::getline(in, line)) {
            std::cout << "RGB index is empty; running LiDAR-only reconstruction\n";
            return;
        }
        const auto header = splitCsv(line);
        std::map<std::string, std::size_t> columns;
        for (std::size_t i = 0; i < header.size(); ++i) columns[header[i]] = i;
        for (const char* required : {"receive_stamp_ns", "image_stamp_ns", "image_file"}) {
            if (!columns.count(required)) {
                std::cout << "RGB index misses " << required
                          << "; running LiDAR-only reconstruction\n";
                rgb_.clear();
                return;
            }
        }
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            const auto row = splitCsv(line);
            if (row.size() <= std::max({columns["receive_stamp_ns"], columns["image_stamp_ns"], columns["image_file"]})) continue;
            try {
                RgbMeta image;
                image.receiveNs = std::stoll(row[columns["receive_stamp_ns"]]);
                image.imageStampNs = std::stoll(row[columns["image_stamp_ns"]]);
                const auto stamp = rgbClock_ == "receive" ? image.receiveNs : image.imageStampNs;
                if (stamp <= 0) continue;
                image.alignedReceiveNs = stamp + imageTimeOffsetNs_;
                image.image = root_ / row[columns["image_file"]];
                if (fs::is_regular_file(image.image) && fs::file_size(image.image) > 16) rgb_.push_back(std::move(image));
            } catch (const std::exception&) {
                // Ignore one malformed RGB row; valid LiDAR geometry remains usable.
            }
        }
        std::sort(rgb_.begin(), rgb_.end(), [](const RgbMeta& a, const RgbMeta& b) {
            return a.alignedReceiveNs < b.alignedReceiveNs;
        });
        if (rgb_.empty()) {
            std::cout << "RGB index has no usable images; running LiDAR-only reconstruction\n";
        }
    }

    void findTopics(const fs::path& path) {
        SqliteDb db(path);
        sqlite3_stmt* statement{};
        checkSqlite(sqlite3_prepare_v2(db.get(), "SELECT id,name,type FROM topics", -1, &statement, nullptr), db.get(), "prepare topics");
        int fallbackImu = -1;
        int fallbackLidar = -1;
        while (sqlite3_step(statement) == SQLITE_ROW) {
            const int id = sqlite3_column_int(statement, 0);
            const auto* rawName = reinterpret_cast<const char*>(sqlite3_column_text(statement, 1));
            const auto* rawType = reinterpret_cast<const char*>(sqlite3_column_text(statement, 2));
            const std::string name = rawName ? rawName : "";
            const std::string type = rawType ? rawType : "";
            if (type.find("/Imu") != std::string::npos) {
                fallbackImu = id;
                if (name == "/livox/imu") imuTopicId_ = id;
            }
            if (type.find("/CustomMsg") != std::string::npos) {
                fallbackLidar = id;
                if (name == "/livox/lidar") lidarTopicId_ = id;
            }
        }
        sqlite3_finalize(statement);
        if (imuTopicId_ < 0) imuTopicId_ = fallbackImu;
        if (lidarTopicId_ < 0) lidarTopicId_ = fallbackLidar;
        if (imuTopicId_ < 0 || lidarTopicId_ < 0) throw std::runtime_error("bag has no CustomMsg LiDAR and sensor_msgs/Imu topics");
    }

    void loadImu() {
        if (loadImuSidecar()) return;
        for (const auto& path : dbFiles_) {
            SqliteDb db(path);
            sqlite3_stmt* statement{};
            const char* sql = "SELECT timestamp,data FROM messages WHERE topic_id=? ORDER BY timestamp,id";
            checkSqlite(sqlite3_prepare_v2(db.get(), sql, -1, &statement, nullptr), db.get(), "prepare imu");
            sqlite3_bind_int(statement, 1, imuTopicId_);
            while (sqlite3_step(statement) == SQLITE_ROW) {
                const auto* blob = static_cast<const unsigned char*>(sqlite3_column_blob(statement, 1));
                const int bytes = sqlite3_column_bytes(statement, 1);
                ImuSample sample;
                if (!blob || bytes <= 0 || !decodeImu(blob, static_cast<std::size_t>(bytes), sample)) continue;
                if (sample.stamp <= 0) {
                    sample.stamp = static_cast<std::int64_t>(sqlite3_column_int64(statement, 0));
                }
                imu_.push_back(std::move(sample));
            }
            sqlite3_finalize(statement);
        }
        std::sort(imu_.begin(), imu_.end(), [](const ImuSample& a, const ImuSample& b) { return a.stamp < b.stamp; });
        if (imu_.size() < 10) throw std::runtime_error("bag has too few valid IMU messages");
    }

    bool loadImuSidecar() {
        const fs::path manifest = root_ / "windows_lio_manifest.json";
        const fs::path path = root_ / "imu.bin";
        if (!fs::is_regular_file(manifest) || !fs::is_regular_file(path)) return false;
        std::ifstream input(path, std::ios::binary);
        if (!input) return false;
        // windows_lio_sidecar_v1 record: receive_ns, header_ns, raw_ns,
        // orientation xyzw, angular velocity xyz, linear acceleration xyz.
        constexpr std::size_t kRecordBytes = 3 * sizeof(std::int64_t) + 10 * sizeof(double);
        std::array<unsigned char, kRecordBytes> bytes{};
        while (input.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
            std::size_t offset = 0;
            std::int64_t receive{}, header{}, raw{};
            double qx{}, qy{}, qz{}, qw{}, gx{}, gy{}, gz{}, ax{}, ay{}, az{};
            // readLe does not advance the cursor.  The old expression used
            // `offset += 8` after readLe had already advanced it, skipping
            // every other field and making every valid sidecar look corrupt.
            const auto readNext = [&](auto& value) {
                const bool ok = readLe(bytes.data(), bytes.size(), offset, value);
                offset += sizeof(value);
                return ok;
            };
            const bool valid = readNext(receive) && readNext(header) && readNext(raw) &&
                readNext(qx) && readNext(qy) && readNext(qz) && readNext(qw) &&
                readNext(gx) && readNext(gy) && readNext(gz) &&
                readNext(ax) && readNext(ay) && readNext(az);
            if (!valid) break;
            ImuSample sample;
            // Header time is from the IMU message and shares the ROS sensor
            // clock recorded alongside each LiDAR hardware timebase.
            sample.stamp = header;
            sample.gyro = Vec3d(gx, gy, gz);
            sample.accel = Vec3d(ax, ay, az);
            sample.orientation = Eigen::Quaterniond(qw, qx, qy, qz);
            if (sample.gyro.allFinite() && sample.accel.allFinite() && sample.orientation.coeffs().allFinite()) {
                imu_.push_back(std::move(sample));
            }
        }
        std::sort(imu_.begin(), imu_.end(), [](const ImuSample& a, const ImuSample& b) { return a.stamp < b.stamp; });
        const std::size_t lidarRows = scans_.size();
        // An IMU sidecar that has fewer than five samples per LiDAR scan is
        // not full-rate data. Do not let an overloaded Python recorder
        // silently replace the complete C++ rosbag IMU stream.
        if (imu_.size() < 10 || (lidarRows > 0 && imu_.size() < lidarRows * 5)) {
            std::cout << "ignore sparse IMU sidecar (" << imu_.size() << " samples for "
                      << lidarRows << " LiDAR scans); use full rosbag IMU\n";
            imu_.clear();
            return false;
        }
        std::cout << "IMU source: windows_lio_sidecar_v1 (" << imu_.size() << " samples)\n";
        return true;
    }

    std::pair<std::size_t, std::int64_t> nearestRgb(std::int64_t stamp) const {
        auto it = std::lower_bound(rgb_.begin(), rgb_.end(), stamp,
                                   [](const RgbMeta& item, std::int64_t value) { return item.alignedReceiveNs < value; });
        if (it == rgb_.begin()) return {0, rgb_.front().alignedReceiveNs - stamp};
        if (it == rgb_.end()) return {rgb_.size() - 1, rgb_.back().alignedReceiveNs - stamp};
        const std::size_t right = static_cast<std::size_t>(it - rgb_.begin());
        const std::size_t left = right - 1;
        if (std::llabs(rgb_[right].alignedReceiveNs - stamp) < std::llabs(rgb_[left].alignedReceiveNs - stamp)) {
            return {right, rgb_[right].alignedReceiveNs - stamp};
        }
        return {left, rgb_[left].alignedReceiveNs - stamp};
    }

    void loadScanIndex() {
        std::size_t index = 0;
        for (std::size_t dbFileIndex = 0; dbFileIndex < dbFiles_.size(); ++dbFileIndex) {
            const auto& path = dbFiles_[dbFileIndex];
            SqliteDb db(path);
            sqlite3_stmt* statement{};
            const char* sql = "SELECT id,timestamp,data FROM messages WHERE topic_id=? ORDER BY timestamp,id";
            checkSqlite(sqlite3_prepare_v2(db.get(), sql, -1, &statement, nullptr), db.get(), "prepare lidar index");
            sqlite3_bind_int(statement, 1, lidarTopicId_);
            while (sqlite3_step(statement) == SQLITE_ROW) {
                const auto* blob = static_cast<const unsigned char*>(sqlite3_column_blob(statement, 2));
                const int bytes = sqlite3_column_bytes(statement, 2);
                std::uint64_t timebase{};
                std::uint32_t count{};
                if (!blob || bytes <= 0 || !decodeCustomHeader(blob, static_cast<std::size_t>(bytes), timebase, count)) continue;
                const auto messageId = static_cast<std::int64_t>(sqlite3_column_int64(statement, 0));
                const auto stamp = static_cast<std::int64_t>(sqlite3_column_int64(statement, 1));
                std::int64_t imageStamp = 0;
                std::int64_t imageReceive = 0;
                std::int64_t imageDelta = 0;
                fs::path imagePath;
                if (!rgb_.empty()) {
                    // FAST-LIO deskews to the END of the sweep. Use the same
                    // sensor clock and reference instant for RGB association.
                    std::vector<LidarPoint> raw;
                    std::uint32_t maxOffset = 0;
                    std::uint64_t decodedTimebase = 0;
                    if (!decodeCustom(blob, static_cast<std::size_t>(bytes), decodedTimebase, raw)) continue;
                    for (const auto& point : raw) maxOffset = std::max(maxOffset, point.offsetNs);
                    if (maxOffset < 1000000U || maxOffset > 250000000U) maxOffset = 100000000U;
                    const auto reference = static_cast<std::int64_t>(timebase) + maxOffset;
                    const auto [rgbIndex, delta] = nearestRgb(reference);
                    const auto& image = rgb_[rgbIndex];
                    imageStamp = image.imageStampNs;
                    imageReceive = image.receiveNs;
                    imageDelta = delta;
                    imagePath = image.image;
                }
                scans_.push_back({static_cast<int>(index++), static_cast<int>(dbFileIndex), messageId,
                                  stamp, timebase, count,
                                  imageStamp, imageReceive, imageDelta, imagePath});
            }
            sqlite3_finalize(statement);
        }
        // Registration, IMU interpolation and offset_time deskew all use the
        // LiDAR hardware clock.  Sort by that clock, retaining receive time as
        // a deterministic tie-breaker for malformed/duplicate hardware stamps.
        std::sort(scans_.begin(), scans_.end(), [](const ScanMeta& a, const ScanMeta& b) {
            if (a.timebase != b.timebase) return a.timebase < b.timebase;
            if (a.stamp != b.stamp) return a.stamp < b.stamp;
            if (a.dbFileIndex != b.dbFileIndex) return a.dbFileIndex < b.dbFileIndex;
            return a.messageId < b.messageId;
        });
        for (std::size_t i = 0; i < scans_.size(); ++i) scans_[i].index = static_cast<int>(i);
        if (scans_.size() < 3) throw std::runtime_error("bag has too few valid LiDAR messages");
    }

    // Apply only the explicit FAST-LIVO2 calibration. A nearest-neighbour
    // comparison between continuous 10 Hz LiDAR and 200 Hz IMU streams cannot
    // identify a fixed sensor offset: it will simply select another IMU sample
    // at nearly the same numeric timestamp. Nearest timestamps are therefore
    // used below only to verify a common epoch and adequate temporal coverage.
    void alignImuToLidarClock() {
        if (imu_.size() < 10 || scans_.size() < 3) {
            throw std::runtime_error("insufficient IMU/LiDAR timestamps for clock validation");
        }
        imuClockOffsetNs_ = configuredImuOffsetNs_;
        if (imuClockOffsetNs_ != 0) {
            for (auto& sample : imu_) {
                if ((imuClockOffsetNs_ > 0 && sample.stamp >
                     std::numeric_limits<std::int64_t>::max() - imuClockOffsetNs_) ||
                    (imuClockOffsetNs_ < 0 && sample.stamp <
                     std::numeric_limits<std::int64_t>::min() - imuClockOffsetNs_)) {
                    throw std::runtime_error("configured IMU time correction overflows timestamp range");
                }
                sample.stamp += imuClockOffsetNs_;
            }
            std::sort(imu_.begin(), imu_.end(),
                      [](const ImuSample& a, const ImuSample& b) { return a.stamp < b.stamp; });
        }

        std::vector<double> residuals;
        residuals.reserve(scans_.size());
        for (const auto& scan : scans_) {
            if (scan.timebase == 0 || scan.timebase >
                static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                continue;
            }
            const std::int64_t lidarStamp = static_cast<std::int64_t>(scan.timebase);

            auto it = std::lower_bound(
                imu_.begin(), imu_.end(), lidarStamp,
                [](const ImuSample& sample, std::int64_t value) { return sample.stamp < value; });
            const ImuSample* nearest = nullptr;
            if (it != imu_.end()) nearest = &*it;
            if (it != imu_.begin()) {
                const ImuSample* previous = &*(it - 1);
                if (!nearest || std::llabs(previous->stamp - lidarStamp) <
                                   std::llabs(nearest->stamp - lidarStamp)) {
                    nearest = previous;
                }
            }
            if (nearest && std::llabs(nearest->stamp - lidarStamp) <= 250000000LL) {
                residuals.push_back(static_cast<double>(std::llabs(nearest->stamp - lidarStamp)));
            }
        }
        const std::size_t required = std::max<std::size_t>(10, scans_.size() * 9 / 10);
        if (residuals.size() < required) {
            throw std::runtime_error("IMU and CustomMsg.timebase do not share adequate temporal coverage (" +
                                     std::to_string(residuals.size()) + "/" +
                                     std::to_string(scans_.size()) + " LiDAR frames covered)");
        }
        const double medianResidual = median(residuals);
        const auto coutFlags = std::cout.flags();
        const auto coutPrecision = std::cout.precision();
        std::cout << "IMU configured time correction: " << std::fixed << std::setprecision(3)
                  << static_cast<double>(imuClockOffsetNs_) * 1e-6
                  << " ms; median LiDAR-to-nearest-IMU timestamp residual: "
                  << medianResidual * 1e-6 << " ms (validation only)\n";
        std::cout.flags(coutFlags);
        std::cout.precision(coutPrecision);
    }

    fs::path root_;
    std::int64_t imageTimeOffsetNs_{};
    std::int64_t configuredImuOffsetNs_{};
    std::vector<fs::path> dbFiles_;
    std::vector<RgbMeta> rgb_;
    std::vector<ImuSample> imu_;
    std::vector<ScanMeta> scans_;
    int imuTopicId_{-1};
    int lidarTopicId_{-1};
    std::int64_t imuClockOffsetNs_{};
    std::string rgbClock_;
};

std::int64_t lidarClockStamp(const ScanMeta& scan) {
    if (scan.timebase == 0 || scan.timebase >
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::runtime_error("LiDAR scan has an invalid CustomMsg timebase");
    }
    return static_cast<std::int64_t>(scan.timebase);
}

class GyroIntegrator {
public:
    GyroIntegrator(const std::vector<ImuSample>& samples, const Vec3d& bias) : bias_(bias) {
        stamps_.reserve(samples.size());
        orientations_.resize(samples.size(), Eigen::Quaterniond::Identity());
        for (const auto& sample : samples) stamps_.push_back(sample.stamp);
        for (std::size_t i = 1; i < samples.size(); ++i) {
            const double dt = std::clamp((samples[i].stamp - samples[i - 1].stamp) * 1e-9, 0.0, 0.05);
            const Vec3d omega = 0.5 * (samples[i].gyro + samples[i - 1].gyro) - bias_;
            const double angle = omega.norm() * dt;
            Eigen::Quaterniond delta = Eigen::Quaterniond::Identity();
            if (angle > 1e-12) {
                delta = Eigen::Quaterniond(Eigen::AngleAxisd(angle, omega.normalized()));
            }
            orientations_[i] = (orientations_[i - 1] * delta).normalized();
        }
    }

    Eigen::Quaterniond orientationAt(std::int64_t stamp) const {
        if (stamps_.empty()) return Eigen::Quaterniond::Identity();
        if (stamp <= stamps_.front()) return orientations_.front();
        if (stamp >= stamps_.back()) return orientations_.back();
        const auto it = std::lower_bound(stamps_.begin(), stamps_.end(), stamp);
        const std::size_t right = static_cast<std::size_t>(it - stamps_.begin());
        const std::size_t left = right - 1;
        const double alpha = (stamp - stamps_[left]) / static_cast<double>(stamps_[right] - stamps_[left]);
        return orientations_[left].slerp(alpha, orientations_[right]).normalized();
    }

    Eigen::Matrix3d rotationBetween(std::int64_t begin, std::int64_t end) const {
        return (orientationAt(begin).conjugate() * orientationAt(end)).toRotationMatrix();
    }

private:
    Vec3d bias_;
    std::vector<std::int64_t> stamps_;
    std::vector<Eigen::Quaterniond> orientations_;
};

struct ImuPoseSample {
    std::int64_t stamp{};
    Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
};

class ImuPreintegrator {
public:
    ImuPreintegrator(const std::vector<ImuSample>& samples, const Vec3d& gyroBias) {
        if (samples.empty()) return;
        states_.reserve(samples.size());
        states_.push_back({samples.front().stamp, Eigen::Quaterniond::Identity()});
        for (std::size_t i = 1; i < samples.size(); ++i) {
            const auto& previousImu = samples[i - 1];
            const auto& currentImu = samples[i];
            const double dt = std::clamp((currentImu.stamp - previousImu.stamp) * 1e-9, 0.0, 0.05);
            ImuPoseSample state = states_.back();
            state.stamp = currentImu.stamp;
            const Vec3d omega = 0.5 * (previousImu.gyro + currentImu.gyro) - gyroBias;
            const double angle = omega.norm() * dt;
            Eigen::Quaterniond delta = Eigen::Quaterniond::Identity();
            if (angle > 1e-12) delta = Eigen::Quaterniond(Eigen::AngleAxisd(angle, omega.normalized()));
            const Eigen::Quaterniond nextOrientation = (state.orientation * delta).normalized();
            state.orientation = nextOrientation;
            states_.push_back(state);
        }
    }

    Mat4d relativePose(std::int64_t begin, std::int64_t end) const {
        const ImuPoseSample a = stateAt(begin);
        const ImuPoseSample b = stateAt(end);
        Mat4d result = Mat4d::Identity();
        const Eigen::Matrix3d rotationA = a.orientation.toRotationMatrix();
        result.block<3, 3>(0, 0) = rotationA.transpose() * b.orientation.toRotationMatrix();
        // Do not use free-running accelerometer integration for scan deskew.
        // Without an ESKF feedback update from LiDAR, its velocity/position
        // error grows over the entire recording and corrupts every late scan.
        // Translation is compensated later from adjacent LiDAR poses.
        return result;
    }

private:
    ImuPoseSample stateAt(std::int64_t stamp) const {
        if (states_.empty()) return {};
        if (stamp <= states_.front().stamp) return states_.front();
        if (stamp >= states_.back().stamp) return states_.back();
        const auto it = std::lower_bound(states_.begin(), states_.end(), stamp,
                                         [](const ImuPoseSample& item, std::int64_t value) { return item.stamp < value; });
        const auto& right = *it;
        const auto& left = *(it - 1);
        const double alpha = (stamp - left.stamp) / static_cast<double>(right.stamp - left.stamp);
        ImuPoseSample result;
        result.stamp = stamp;
        result.orientation = left.orientation.slerp(alpha, right.orientation).normalized();
        return result;
    }

    std::vector<ImuPoseSample> states_;
};

// Estimate the only IMU quantities that are observable from one stationary
// pose: gyro bias and the direction/magnitude of gravity.  Accelerometer bias
// is intentionally not guessed independently here because a single pose
// cannot distinguish it from gravity; a six-face calibration or later ESKF
// update is required for that.
Calibration::ImuInitialization estimateStaticInitialization(
    const std::vector<ImuSample>& samples, double requestedDurationSec = 10.0) {
    Calibration::ImuInitialization result;
    if (samples.size() < 200 || !samples.front().stamp) return result;
    const std::int64_t begin = samples.front().stamp;
    const std::int64_t end = begin + static_cast<std::int64_t>(requestedDurationSec * 1e9);
    std::vector<Vec3d> gyros;
    std::vector<Vec3d> accels;
    std::vector<std::int64_t> stamps;
    for (const auto& sample : samples) {
        if (sample.stamp < begin) continue;
        if (sample.stamp > end) break;
        if (!sample.gyro.allFinite() || !sample.accel.allFinite()) continue;
        gyros.push_back(sample.gyro);
        accels.push_back(sample.accel);
        stamps.push_back(sample.stamp);
    }
    if (gyros.size() < 200 || accels.size() != gyros.size()) return result;
    const double duration = static_cast<double>(stamps.back() - stamps.front()) * 1e-9;
    result.durationSec = std::clamp(duration, 0.0, requestedDurationSec);
    result.sampleCount = gyros.size();
    result.startStampNs = stamps.front();
    result.endStampNs = stamps.back();

    const auto trimmedMean = [](const std::vector<double>& input) {
        if (input.empty()) return 0.0;
        std::vector<double> values = input;
        std::sort(values.begin(), values.end());
        const std::size_t trim = values.size() >= 20 ? values.size() / 10 : 0;
        const std::size_t first = trim;
        const std::size_t last = values.size() - trim;
        double sum = 0.0;
        for (std::size_t i = first; i < last; ++i) sum += values[i];
        return sum / static_cast<double>(std::max<std::size_t>(1, last - first));
    };
    auto robustVectorMean = [&](const std::vector<Vec3d>& values) {
        Vec3d mean = Vec3d::Zero();
        for (int axis = 0; axis < 3; ++axis) {
            std::vector<double> component;
            component.reserve(values.size());
            for (const auto& value : values) component.push_back(value[axis]);
            mean[axis] = trimmedMean(component);
        }
        return mean;
    };
    result.gyroBias = robustVectorMean(gyros);
    const Vec3d accelMeanRaw = robustVectorMean(accels);
    const double rawAccelNorm = accelMeanRaw.norm();
    result.accelScale = rawAccelNorm < 3.0
                            ? 9.80665 / std::max(rawAccelNorm, 1e-6)
                            : 1.0;
    result.accelMean = result.accelScale * accelMeanRaw;
    result.gravityBody = -result.accelMean;

    Vec3d gyroVariance = Vec3d::Zero();
    std::vector<double> accelNorms;
    accelNorms.reserve(accels.size());
    for (std::size_t i = 0; i < gyros.size(); ++i) {
        const Vec3d gyroDelta = gyros[i] - result.gyroBias;
        gyroVariance += gyroDelta.cwiseProduct(gyroDelta);
        accelNorms.push_back((result.accelScale * accels[i]).norm());
    }
    gyroVariance /= static_cast<double>(gyros.size());
    result.gyroStdNorm = std::sqrt(std::max(0.0, gyroVariance.sum()));
    const double accelNormMean = [&]() {
        double sum = 0.0;
        for (const double value : accelNorms) sum += value;
        return sum / static_cast<double>(accelNorms.size());
    }();
    double accelVariance = 0.0;
    for (const double value : accelNorms) {
        const double delta = value - accelNormMean;
        accelVariance += delta * delta;
    }
    result.accelNormStd = std::sqrt(accelVariance / static_cast<double>(accelNorms.size()));

    // These gates are deliberately conservative enough for the MID360 while
    // rejecting a window in which the operator has already started walking.
    result.valid = result.durationSec >= 8.0 && result.sampleCount >= 1000 &&
                   result.gyroBias.norm() < 0.25 && result.gyroStdNorm < 0.08 &&
                   accelNormMean > 8.0 && accelNormMean < 11.5 &&
                   result.accelNormStd < 0.50;
    return result;
}

struct StartupStaticWindow {
    std::int64_t begin{};
    std::int64_t end{};
    bool enabled() const { return begin > 0 && end > begin; }
};

// Validate the recorded interval against the actual corrected IMU stream.
// Never extend it using a motion threshold: slow motion must remain free.
StartupStaticWindow validatedStartupWindow(const std::vector<ImuSample>& samples,
                                           const Calibration::ImuInitialization& init) {
    if (!init.valid || init.startStampNs <= 0 || init.endStampNs <= init.startStampNs ||
        init.endStampNs - init.startStampNs < 8000000000LL ||
        samples.empty() || !init.gyroBias.allFinite() || !init.accelMean.allFinite() ||
        !std::isfinite(init.accelScale) || init.accelScale <= 0 ||
        init.gyroBias.norm() > .1 || init.accelMean.norm() < 8.0 || init.accelMean.norm() > 11.5)
        return {};
    auto first = std::lower_bound(samples.begin(), samples.end(), init.startStampNs,
        [](const ImuSample& a, std::int64_t t) { return a.stamp < t; });
    // The recorder can start a few milliseconds after initialization starts.
    // Validate only their intersection; an absent bag prefix/suffix is not
    // an internal IMU gap. Never extend the independently recorded interval.
    if (first == samples.end()) return {};
    const auto coveredBegin = std::max(init.startStampNs, samples.front().stamp);
    const auto coveredEnd = std::min(init.endStampNs, samples.back().stamp);
    if (coveredEnd - coveredBegin < 8000000000LL ||
        first->stamp - coveredBegin > 20000000LL) return {};
    std::size_t count = 0;
    std::int64_t previous = first->stamp;
    double gyroSquared = 0, accelSquared = 0;
    for (auto it = first; it != samples.end() && it->stamp <= init.endStampNs; ++it) {
        if (!it->gyro.allFinite() || !it->accel.allFinite() ||
            it->stamp - previous > 20000000LL) return {};
        const double gyro = (it->gyro - init.gyroBias).norm();
        const double accel = (init.accelScale * it->accel - init.accelMean).norm();
        if (gyro > .03 || accel > .35) return {};
        gyroSquared += gyro * gyro;
        accelSquared += accel * accel;
        previous = it->stamp;
        ++count;
    }
    if (count < 1000 || previous - first->stamp < 8000000000LL ||
        coveredEnd - previous > 20000000LL ||
        std::sqrt(gyroSquared / count) > .01 || std::sqrt(accelSquared / count) > .12) return {};
    return {first->stamp, previous};
}

Eigen::Matrix3d skew3(const Vec3d& v) {
    Eigen::Matrix3d result;
    result << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
    return result;
}

Eigen::Matrix3d expSo3(const Vec3d& v) {
    const double angle = v.norm();
    if (angle < 1e-12) return Eigen::Matrix3d::Identity() + skew3(v);
    return Eigen::AngleAxisd(angle, v / angle).toRotationMatrix();
}

Vec3d logSo3(const Eigen::Matrix3d& rotation) {
    const double cosine = std::clamp((rotation.trace() - 1.0) * 0.5, -1.0, 1.0);
    const double angle = std::acos(cosine);
    if (angle < 1e-9) {
        return Vec3d(0.5 * (rotation(2, 1) - rotation(1, 2)),
                     0.5 * (rotation(0, 2) - rotation(2, 0)),
                     0.5 * (rotation(1, 0) - rotation(0, 1)));
    }
    const Vec3d axis(rotation(2, 1) - rotation(1, 2), rotation(0, 2) - rotation(2, 0),
                     rotation(1, 0) - rotation(0, 1));
    return angle * axis.normalized();
}

// Lightweight 18-state error-state Kalman filter.  It intentionally uses
// Eigen only, so the offline solver remains deployable with the existing
// PCL/Eigen bundle. State: [dtheta, dp, dv, dbg, dba, dg].
class LioEskf {
public:
    LioEskf(const std::vector<ImuSample>& samples, const Vec3d& initialGyroBias,
            const Calibration& calibration)
        : samples_(samples), calibration_(calibration), gyroBias_(initialGyroBias) {
        covariance_.setIdentity();
        covariance_ *= 1e-3;
        covariance_.block<3, 3>(0, 0) *= 10.0;
        covariance_.block<3, 3>(3, 3) *= 100.0;
        covariance_.block<3, 3>(6, 6) *= 100.0;
        covariance_.block<3, 3>(9, 9) *= 0.01;
        covariance_.block<3, 3>(12, 12) *= 0.01;
        covariance_.block<3, 3>(15, 15) *= 10.0;
    }

    void initialize(const Mat4f& lidarPose, std::int64_t stamp) {
        const Mat4d lidar = lidarPose.cast<double>();
        Mat4d lidarFromImu = Mat4d::Identity();
        lidarFromImu.block<3, 3>(0, 0) = calibration_.lidarToImuR.transpose();
        lidarFromImu.block<3, 1>(0, 3) = -calibration_.lidarToImuR.transpose() * calibration_.lidarToImuT;
        const Mat4d imuPose = lidar * lidarFromImu;
        qWorldFromImu_ = Eigen::Quaterniond(imuPose.block<3, 3>(0, 0)).normalized();
        position_ = imuPose.block<3, 1>(0, 3);
        velocity_.setZero();
        lastStamp_ = stamp;
        const auto window = stationaryMean(stamp);
        if (calibration_.imuInitialization.valid) {
            // A capture-side ten-second initialization is more reliable than
            // re-estimating a short window after the first LiDAR callback.
            gyroBias_ = calibration_.imuInitialization.gyroBias;
            const Vec3d stationaryAccel = calibration_.imuInitialization.accelMean;
            gravity_ = -qWorldFromImu_.toRotationMatrix() * stationaryAccel;
            const double norm = gravity_.norm();
            if (norm > 8.0 && norm < 11.5) gravity_ *= 9.80665 / norm;
            accelBias_ = stationaryAccel + qWorldFromImu_.toRotationMatrix().transpose() * gravity_;
            accelScale_ = calibration_.imuInitialization.accelScale;
        } else if (window.valid) {
            gyroBias_ = 0.7 * gyroBias_ + 0.3 * window.gyro;
            // Livox MID360 publishes linear_acceleration in g on this
            // driver, while some rosbag sources use m/s^2. Detect and
            // normalize once from the stationary window, matching the
            // upstream FAST-LIVO2 propagation convention.
            const double rawNorm = window.accel.norm();
            accelScale_ = rawNorm < 3.0 ? 9.80665 / std::max(rawNorm, 1e-6) : 1.0;
            const Vec3d stationaryAccel = accelScale_ * window.accel;
            // Accelerometer reports specific force. At rest f ~= -R^T g.
            gravity_ = -qWorldFromImu_.toRotationMatrix() * stationaryAccel;
            const double norm = gravity_.norm();
            if (norm > 8.0 && norm < 11.5) gravity_ *= 9.80665 / norm;
            accelBias_ = stationaryAccel + qWorldFromImu_.toRotationMatrix().transpose() * gravity_;
        }
        initialized_ = true;
    }

    bool initialized() const { return initialized_; }
    const Vec3d& gyroBias() const { return gyroBias_; }
    const Vec3d& accelBias() const { return accelBias_; }
    const Vec3d& gravity() const { return gravity_; }
    double accelScale() const { return accelScale_; }

    Mat4f lidarPose() const {
        Mat4d imuPose = Mat4d::Identity();
        imuPose.block<3, 3>(0, 0) = qWorldFromImu_.toRotationMatrix();
        imuPose.block<3, 1>(0, 3) = position_;
        Mat4d lidarFromImu = Mat4d::Identity();
        lidarFromImu.block<3, 3>(0, 0) = calibration_.lidarToImuR.transpose();
        lidarFromImu.block<3, 1>(0, 3) = -calibration_.lidarToImuR.transpose() * calibration_.lidarToImuT;
        return (imuPose * lidarFromImu).cast<float>();
    }

    void predictTo(std::int64_t stamp) {
        if (!initialized_ || stamp <= lastStamp_) return;
        auto it = std::upper_bound(samples_.begin(), samples_.end(), lastStamp_,
                                   [](std::int64_t value, const ImuSample& item) { return value < item.stamp; });
        ImuSample previous = sampleAt(lastStamp_);
        for (; it != samples_.end() && it->stamp < stamp; ++it) {
            propagate(previous, *it);
            previous = *it;
        }
        const ImuSample finalSample = sampleAt(stamp);
        if (finalSample.stamp > previous.stamp) propagate(previous, finalSample);
        lastStamp_ = stamp;
    }

    void updateLidar(const Mat4f& lidarMeasurement, double fitness, double rmse) {
        if (!initialized_) return;
        const Mat4d measured = lidarMeasurement.cast<double>();
        Mat4d lidarFromImu = Mat4d::Identity();
        lidarFromImu.block<3, 3>(0, 0) = calibration_.lidarToImuR.transpose();
        lidarFromImu.block<3, 1>(0, 3) = -calibration_.lidarToImuR.transpose() * calibration_.lidarToImuT;
        const Mat4d measuredImu = measured * lidarFromImu;
        const Vec3d rotationResidual = logSo3(measuredImu.block<3, 3>(0, 0) *
                                               qWorldFromImu_.toRotationMatrix().transpose());
        Eigen::Matrix<double, 6, 1> residual;
        residual << rotationResidual, measuredImu.block<3, 1>(0, 3) - position_;
        Eigen::Matrix<double, 6, 18> H = Eigen::Matrix<double, 6, 18>::Zero();
        H.block<3, 3>(0, 0).setIdentity();
        H.block<3, 3>(3, 3).setIdentity();
        Eigen::Matrix<double, 6, 6> R = Eigen::Matrix<double, 6, 6>::Zero();
        const double quality = std::clamp((1.0 - fitness) * 0.20 + std::max(0.0, rmse), 0.005, 0.30);
        R.block<3, 3>(0, 0).diagonal().setConstant(std::max(0.002, quality * 0.5));
        R.block<3, 3>(3, 3).diagonal().setConstant(std::max(0.005, quality));
        const Eigen::Matrix<double, 6, 6> innovation = H * covariance_ * H.transpose() + R;
        const Eigen::Matrix<double, 18, 6> gain = covariance_ * H.transpose() * innovation.ldlt().solve(
            Eigen::Matrix<double, 6, 6>::Identity());
        const Eigen::Matrix<double, 18, 1> correction = gain * residual;
        applyError(correction);
        const Eigen::Matrix<double, 18, 18> identity = Eigen::Matrix<double, 18, 18>::Identity();
        const Eigen::Matrix<double, 18, 18> ikh = identity - gain * H;
        covariance_ = ikh * covariance_ * ikh.transpose() + gain * R * gain.transpose();
        covariance_ = 0.5 * (covariance_ + covariance_.transpose());
    }

    // The LiDAR registration is the geometrically verified measurement.  The
    // filter correction is useful for future prediction, but its posterior
    // pose must not replace that measurement in the map.  Synchronize the
    // nominal state exactly after the update so the next prediction starts at
    // the same SE(3) pose that was accepted by ICP.
    void synchronizeLidarPose(const Mat4f& lidarPose, std::int64_t stamp) {
        const Mat4d measured = lidarPose.cast<double>();
        Mat4d lidarFromImu = Mat4d::Identity();
        lidarFromImu.block<3, 3>(0, 0) = calibration_.lidarToImuR.transpose();
        lidarFromImu.block<3, 1>(0, 3) = -calibration_.lidarToImuR.transpose() * calibration_.lidarToImuT;
        const Mat4d imuPose = measured * lidarFromImu;
        qWorldFromImu_ = Eigen::Quaterniond(imuPose.block<3, 3>(0, 0)).normalized();
        position_ = imuPose.block<3, 1>(0, 3);
        lastStamp_ = std::max(lastStamp_, stamp);
    }

private:
    struct WindowMean { Vec3d gyro{Vec3d::Zero()}; Vec3d accel{Vec3d::Zero()}; bool valid{}; };

    WindowMean stationaryMean(std::int64_t stamp) const {
        WindowMean result;
        if (samples_.empty()) return result;
        const std::int64_t begin = stamp;
        const std::int64_t end = stamp + 2000000000LL;
        std::size_t count = 0;
        for (const auto& sample : samples_) {
            if (sample.stamp < begin) continue;
            if (sample.stamp > end) break;
            result.gyro += sample.gyro;
            result.accel += sample.accel;
            ++count;
        }
        if (count < 10) return result;
        result.gyro /= static_cast<double>(count);
        result.accel /= static_cast<double>(count);
        const double accelerationNorm = result.accel.norm();
        result.valid = result.gyro.norm() < 0.25 &&
                       ((accelerationNorm > 0.5 && accelerationNorm < 1.5) ||
                        (accelerationNorm > 8.0 && accelerationNorm < 12.0));
        return result;
    }

    ImuSample sampleAt(std::int64_t stamp) const {
        if (samples_.empty()) return {};
        if (stamp <= samples_.front().stamp) return samples_.front();
        if (stamp >= samples_.back().stamp) return samples_.back();
        const auto it = std::lower_bound(samples_.begin(), samples_.end(), stamp,
                                         [](const ImuSample& item, std::int64_t value) { return item.stamp < value; });
        const auto& right = *it;
        const auto& left = *(it - 1);
        const double alpha = (stamp - left.stamp) / static_cast<double>(right.stamp - left.stamp);
        ImuSample result;
        result.stamp = stamp;
        result.gyro = (1.0 - alpha) * left.gyro + alpha * right.gyro;
        result.accel = (1.0 - alpha) * left.accel + alpha * right.accel;
        result.orientation = left.orientation.slerp(alpha, right.orientation).normalized();
        return result;
    }

    void propagate(const ImuSample& previous, const ImuSample& current) {
        const double dt = std::clamp((current.stamp - previous.stamp) * 1e-9, 0.0, 0.05);
        if (dt <= 0.0) return;
        const Vec3d omega = 0.5 * (previous.gyro + current.gyro) - gyroBias_;
        const Vec3d specificForce = accelScale_ * 0.5 * (previous.accel + current.accel) - accelBias_;
        const Eigen::Matrix3d rotation = qWorldFromImu_.toRotationMatrix();
        const Vec3d acceleration = rotation * specificForce + gravity_;
        position_ += velocity_ * dt + 0.5 * acceleration * dt * dt;
        velocity_ += acceleration * dt;
        // omega is measured in the IMU body frame; advance a world-from-body
        // rotation on the right. Left multiplication treats body rates as
        // world-frame rates and quickly creates a false attitude/translation.
        qWorldFromImu_ = Eigen::Quaterniond(rotation * expSo3(omega * dt)).normalized();
        Eigen::Matrix<double, 18, 18> F = Eigen::Matrix<double, 18, 18>::Identity();
        F.block<3, 3>(0, 0) -= skew3(omega) * dt;
        F.block<3, 3>(0, 9) = -Eigen::Matrix3d::Identity() * dt;
        F.block<3, 3>(3, 6) = Eigen::Matrix3d::Identity() * dt;
        F.block<3, 3>(6, 0) = -rotation * skew3(specificForce) * dt;
        F.block<3, 3>(6, 12) = -rotation * dt;
        F.block<3, 3>(6, 15) = Eigen::Matrix3d::Identity() * dt;
        const double gyroNoise = 0.01, accelNoise = 0.10, biasNoise = 0.0005;
        Eigen::Matrix<double, 18, 18> Q = Eigen::Matrix<double, 18, 18>::Zero();
        Q.block<3, 3>(0, 0).diagonal().setConstant(gyroNoise * gyroNoise * dt);
        Q.block<3, 3>(6, 6).diagonal().setConstant(accelNoise * accelNoise * dt);
        Q.block<3, 3>(9, 9).diagonal().setConstant(biasNoise * biasNoise * dt);
        Q.block<3, 3>(12, 12).diagonal().setConstant(biasNoise * biasNoise * dt);
        covariance_ = F * covariance_ * F.transpose() + Q;
        covariance_ = 0.5 * (covariance_ + covariance_.transpose());
    }

    void applyError(const Eigen::Matrix<double, 18, 1>& correction) {
        qWorldFromImu_ = Eigen::Quaterniond(expSo3(correction.head<3>()) *
                                             qWorldFromImu_.toRotationMatrix()).normalized();
        position_ += correction.segment<3>(3);
        velocity_ += correction.segment<3>(6);
        gyroBias_ += correction.segment<3>(9);
        accelBias_ += correction.segment<3>(12);
        gravity_ += correction.segment<3>(15);
    }

    const std::vector<ImuSample>& samples_;
    const Calibration& calibration_;
    Eigen::Quaterniond qWorldFromImu_{Eigen::Quaterniond::Identity()};
    Vec3d position_{Vec3d::Zero()}, velocity_{Vec3d::Zero()}, gyroBias_{Vec3d::Zero()},
          accelBias_{Vec3d::Zero()}, gravity_{0.0, 0.0, -9.80665};
    double accelScale_{1.0};
    Eigen::Matrix<double, 18, 18> covariance_{Eigen::Matrix<double, 18, 18>::Identity()};
    std::int64_t lastStamp_{};
    bool initialized_{};
};

Vec3f deskewPoint(const LidarPoint& point, std::uint64_t timebase,
                  const ImuPreintegrator& preintegrator, const Calibration& calibration) {
    const auto pointStamp = static_cast<std::int64_t>(timebase + point.offsetNs);
    const Vec3d p(static_cast<double>(point.x), static_cast<double>(point.y), static_cast<double>(point.z));
    const Vec3d inImu = calibration.lidarToImuR * p + calibration.lidarToImuT;
    // T_start_point expresses the point-time IMU frame in scan-start IMU
    // coordinates. It corrects both rolling rotation and short-span motion.
    const Mat4d startFromPoint = preintegrator.relativePose(static_cast<std::int64_t>(timebase), pointStamp);
    const Vec3d correctedImu = startFromPoint.block<3, 3>(0, 0) * inImu + startFromPoint.block<3, 1>(0, 3);
    const Vec3d corrected = calibration.lidarToImuR.transpose() * (correctedImu - calibration.lidarToImuT);
    return corrected.cast<float>();
}

// Convert a point captured at offset_time into the scan-start LiDAR frame and
// then into the world frame.  The old fusion pass used the raw point together
// with a linearly interpolated pose, while the registration pass used
// deskewPoint().  That made the saved map differ from the map used for ICP and
// was a direct source of motion ghosts.  We keep the measured translation
// interpolation, but use IMU deskew for the rotation so both passes use the
// same point convention.
bool deskewedWorldPoint(const LidarPoint& point, std::uint64_t timebase,
                        const ImuPreintegrator& preintegrator, const Calibration& calibration,
                        const Mat4f& startPose, const Mat4f& endPose,
                        double alpha, Vec3f& local, Vec3f& world) {
    local = deskewPoint(point, timebase, preintegrator, calibration);
    if (!local.allFinite()) return false;
    const Vec3f startWorld =
        (startPose * Eigen::Vector4f(local.x(), local.y(), local.z(), 1.0f)).head<3>();
    const Vec3f startTranslation = startPose.block<3, 1>(0, 3);
    const Vec3f endTranslation = endPose.block<3, 1>(0, 3);
    const float blend = static_cast<float>(std::clamp(alpha, 0.0, 1.0));
    // Translation is the part that cannot be recovered by the current
    // gyro-only preintegrator.  Interpolating only this component avoids
    // applying the scan-to-scan rotation a second time after deskewing.
    world = startWorld + blend * (endTranslation - startTranslation);
    return world.allFinite();
}

std::vector<Vec3f> processedPoints(const ScanMeta& scan, const std::vector<LidarPoint>& raw,
                                   const ImuPreintegrator& preintegrator, const Calibration& calibration,
                                   const Options& options,
                                   const Vec3f& scanTranslationLocal = Vec3f::Zero()) {
    std::vector<Vec3f> points;
    points.reserve(raw.size());
    std::uint32_t maximumOffset = 0;
    for (const auto& point : raw) maximumOffset = std::max(maximumOffset, point.offsetNs);
    for (const auto& point : raw) {
        Vec3f corrected = deskewPoint(point, scan.timebase, preintegrator, calibration);
        // deskewPoint() removes rolling rotation using every IMU sample.  The
        // translation over one 10 Hz sweep is observable much more reliably
        // from consecutive LiDAR poses than from double-integrating a noisy
        // accelerometer.  A constant-velocity interpolation matches the final
        // fusion convention and prevents moving scans becoming thick/doubled
        // surfaces before they ever reach the map optimizer.
        if (maximumOffset > 0 && scanTranslationLocal.allFinite()) {
            const float alpha = static_cast<float>(point.offsetNs) /
                                static_cast<float>(maximumOffset);
            corrected += std::clamp(alpha, 0.0f, 1.0f) * scanTranslationLocal;
        }
        if (!corrected.allFinite()) continue;
        const double range = corrected.norm();
        if (range < options.blind || range > options.maxRange) continue;
        points.push_back(corrected);
    }
    if (points.size() < 100) throw std::runtime_error("too few valid LiDAR points");
    return points;
}

// A gyro-only deskew is beneficial when its clock, axis convention and bias
// are all correct.  It is not safe to force it through a capture whose IMU
// calibration is stale: one wrong sweep rotation can make the next GICP
// basin disappear even though the raw MID360 scan still overlaps the map.
// Keep a lossless raw-frame fallback for that case.  The fallback is invoked
// only when the deskewed registration fails the normal strict quality gate;
// it is never accepted merely because it is less strict.
std::vector<Vec3f> rawPoints(const std::vector<LidarPoint>& raw, const Options& options) {
    std::vector<Vec3f> points;
    points.reserve(raw.size());
    for (const auto& point : raw) {
        const Vec3f value(point.x, point.y, point.z);
        if (!value.allFinite()) continue;
        const double range = value.norm();
        if (range < options.blind || range > options.maxRange) continue;
        points.push_back(value);
    }
    if (points.size() < 100) throw std::runtime_error("too few valid raw LiDAR points");
    return points;
}

CloudPtr cloudFromPoints(const std::vector<Vec3f>& points) {
    auto cloud = std::make_shared<Cloud>();
    cloud->reserve(points.size());
    for (const auto& point : points) cloud->push_back({point.x(), point.y(), point.z()});
    return cloud;
}

CloudPtr voxelCloud(const CloudPtr& input, float voxel) {
    if (!input) throw std::runtime_error("null voxel cloud");
    if (!std::isfinite(voxel) || voxel <= 0.0f) {
        throw std::runtime_error("voxel size must be finite and positive");
    }

    // PCL's VoxelGrid stores the per-axis division counts in signed 32-bit
    // integers.  A long outdoor trajectory (or one bad pose) can exceed that
    // limit even when the requested voxel is perfectly reasonable, producing
    // "Leaf size is too small ... Integer indices would overflow" and an
    // incomplete map.  Keep the same centroid downsampling semantics, but use
    // the existing 64-bit voxel key used by the disk fusion path.
    std::unordered_map<VoxelKey, VoxelAccumulator, VoxelHash> buckets;
    buckets.reserve(input->size());
    std::size_t rejected = 0;
    constexpr double kMaxCoordinate = 1.0e7;
    for (const auto& point : *input) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
            !std::isfinite(point.z) || std::abs(static_cast<double>(point.x)) > kMaxCoordinate ||
            std::abs(static_cast<double>(point.y)) > kMaxCoordinate ||
            std::abs(static_cast<double>(point.z)) > kMaxCoordinate) {
            ++rejected;
            continue;
        }
        const VoxelKey key{
            static_cast<std::int64_t>(std::floor(static_cast<double>(point.x) / voxel)),
            static_cast<std::int64_t>(std::floor(static_cast<double>(point.y) / voxel)),
            static_cast<std::int64_t>(std::floor(static_cast<double>(point.z) / voxel))};
        auto& value = buckets[key];
        value.sx += point.x;
        value.sy += point.y;
        value.sz += point.z;
        ++value.count;
    }

    auto result = std::make_shared<Cloud>();
    result->reserve(buckets.size());
    for (const auto& [key, value] : buckets) {
        if (value.count == 0) continue;
        const double inverse = 1.0 / static_cast<double>(value.count);
        result->push_back({static_cast<float>(value.sx * inverse),
                           static_cast<float>(value.sy * inverse),
                           static_cast<float>(value.sz * inverse)});
    }
    if (rejected > 0) {
        static bool warned = false;
        if (!warned) {
            std::cerr << "warning: ignored " << rejected
                      << " non-finite/out-of-range points during voxelization\n";
            warned = true;
        }
    }
    return result;
}

// A compact ROS-free counterpart of FAST-LIVO2's adaptive voxel-plane map.
// It deliberately stores sufficient statistics instead of every map point,
// which makes memory scale with occupied 0.5 m cells rather than raw point
// count and avoids rebuilding normals from a short GICP target every scan.
class AdaptiveVoxelPlaneMap {
public:
    struct Plane {
        Vec3d center{Vec3d::Zero()};
        Vec3d normal{Vec3d::Zero()};
        double radius{};
        double variance{};
    };

    AdaptiveVoxelPlaneMap(double voxelSize, double planeThreshold)
        : voxelSize_(voxelSize), planeThreshold_(planeThreshold) {}

    void update(const CloudPtr& worldCloud) {
        if (!worldCloud) return;
        for (const auto& point : *worldCloud) {
            const Vec3d p(point.x, point.y, point.z);
            if (!p.allFinite()) continue;
            auto& cell = cells_[key(p)];
            ++cell.count;
            cell.sum += p;
            cell.xx += p.x() * p.x(); cell.xy += p.x() * p.y(); cell.xz += p.x() * p.z();
            cell.yy += p.y() * p.y(); cell.yz += p.y() * p.z(); cell.zz += p.z() * p.z();
            cell.dirty = true;
        }
    }

    std::size_t size() const { return cells_.size(); }

    void clear() {
        cells_.clear();
        cells_.rehash(0);
    }

    bool nearestPlane(const Vec3d& point, Plane& result, double& signedDistance) {
        const VoxelKey base = key(point);
        bool found = false;
        double best = std::numeric_limits<double>::infinity();
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    const VoxelKey candidate{base.x + dx, base.y + dy, base.z + dz};
                    auto it = cells_.find(candidate);
                    if (it == cells_.end()) continue;
                    Plane plane;
                    if (!makePlane(it->second, plane)) continue;
                    const Vec3d delta = point - plane.center;
                    const double distance = plane.normal.dot(delta);
                    const double tangentialSquared = std::max(0.0, delta.squaredNorm() - distance * distance);
                    const double supportRadius = std::max(voxelSize_ * 0.70, plane.radius * 3.0);
                    if (tangentialSquared > supportRadius * supportRadius) continue;
                    const double absolute = std::abs(distance);
                    const double gate = std::max(0.10, voxelSize_ * 0.30);
                    if (absolute > gate || absolute >= best) continue;
                    best = absolute;
                    signedDistance = distance;
                    result = plane;
                    found = true;
                }
            }
        }
        return found;
    }

private:
    struct Cell {
        std::uint64_t count{};
        Vec3d sum{Vec3d::Zero()};
        double xx{}, xy{}, xz{}, yy{}, yz{}, zz{};
        bool dirty{true};
        bool valid{};
        Plane plane;
    };

    VoxelKey key(const Vec3d& point) const {
        return {static_cast<std::int64_t>(std::floor(point.x() / voxelSize_)),
                static_cast<std::int64_t>(std::floor(point.y() / voxelSize_)),
                static_cast<std::int64_t>(std::floor(point.z() / voxelSize_))};
    }

    bool makePlane(Cell& cell, Plane& output) {
        if (!cell.dirty) {
            if (cell.valid) output = cell.plane;
            return cell.valid;
        }
        cell.dirty = false;
        cell.valid = false;
        if (cell.count < 8) return false;
        const double inverse = 1.0 / static_cast<double>(cell.count);
        const Vec3d center = cell.sum * inverse;
        Eigen::Matrix3d second;
        second << cell.xx, cell.xy, cell.xz,
                  cell.xy, cell.yy, cell.yz,
                  cell.xz, cell.yz, cell.zz;
        Eigen::Matrix3d covariance = second * inverse - center * center.transpose();
        covariance = 0.5 * (covariance + covariance.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
        if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite()) return false;
        const auto values = solver.eigenvalues();
        const double largest = std::max(values[2], 1e-9);
        if (values[0] > planeThreshold_ || values[0] / largest > 0.08) return false;
        cell.plane.center = center;
        cell.plane.normal = solver.eigenvectors().col(0).normalized();
        cell.plane.radius = std::sqrt(largest);
        cell.plane.variance = std::max(1e-6, values[0]);
        cell.valid = cell.plane.normal.allFinite();
        if (cell.valid) output = cell.plane;
        return cell.valid;
    }

    double voxelSize_;
    double planeThreshold_;
    std::unordered_map<VoxelKey, Cell, VoxelHash> cells_;
};

Mat4f interpolatePose(const Mat4f& a, const Mat4f& b, double alpha) {
    const Eigen::Quaterniond qa(a.block<3, 3>(0, 0).cast<double>());
    const Eigen::Quaterniond qb(b.block<3, 3>(0, 0).cast<double>());
    const Eigen::Quaterniond q = qa.slerp(std::clamp(alpha, 0.0, 1.0), qb);
    Mat4f result = Mat4f::Identity();
    result.block<3, 3>(0, 0) = q.toRotationMatrix().cast<float>();
    result.block<3, 1>(0, 3) = ((1.0 - alpha) * a.block<3, 1>(0, 3).cast<double>() +
                                alpha * b.block<3, 1>(0, 3).cast<double>()).cast<float>();
    return result;
}

// A rejected scan must not leave the next ICP initial guess frozen at the
// last accepted pose.  When ESKF prediction is disabled we still have a safe
// geometric prediction available from the last two accepted poses.  This is
// deliberately conservative (linear position extrapolation and constant
// angular velocity) and is only used as an ICP initial value; the normal
// fitness/RMSE and motion gates remain authoritative.
Mat4f constantVelocityPrediction(const Mat4f& previousPose, const Mat4f& currentPose,
                                 double futureOverPreviousInterval) {
    const double alpha = std::clamp(futureOverPreviousInterval, 0.0, 3.0);
    Mat4f result = currentPose;
    const Vec3d previousPosition = previousPose.block<3, 1>(0, 3).cast<double>();
    const Vec3d currentPosition = currentPose.block<3, 1>(0, 3).cast<double>();
    result.block<3, 1>(0, 3) = (currentPosition + alpha * (currentPosition - previousPosition)).cast<float>();

    const Eigen::Quaterniond previousRotation(previousPose.block<3, 3>(0, 0).cast<double>());
    const Eigen::Quaterniond currentRotation(currentPose.block<3, 3>(0, 0).cast<double>());
    Eigen::Quaterniond relative = currentRotation * previousRotation.conjugate();
    relative.normalize();
    const double angle = Eigen::AngleAxisd(relative).angle();
    Eigen::Quaterniond extrapolated = Eigen::Quaterniond::Identity();
    if (angle > 1e-10) {
        const Eigen::Vector3d axis = Eigen::AngleAxisd(relative).axis();
        extrapolated = Eigen::Quaterniond(Eigen::AngleAxisd(angle * alpha, axis));
    }
    result.block<3, 3>(0, 0) = (extrapolated * currentRotation).toRotationMatrix().cast<float>();
    return result;
}

Mat4f applyGyroRotationPrediction(const Mat4f& translationSeed,
                                  const Mat4f& lastLidarPose,
                                  std::int64_t lastStamp, std::int64_t currentStamp,
                                  const ImuPreintegrator& preintegrator,
                                  const Calibration& calibration) {
    Mat4f result = translationSeed;
    if (lastStamp <= 0 || currentStamp <= lastStamp) {
        result.block<3, 3>(0, 0) = lastLidarPose.block<3, 3>(0, 0);
        return result;
    }
    const Eigen::Matrix3d relativeImu =
        preintegrator.relativePose(lastStamp, currentStamp).block<3, 3>(0, 0);
    const Eigen::Matrix3d relativeLidar = calibration.lidarToImuR.transpose() *
                                          relativeImu * calibration.lidarToImuR;
    result.block<3, 3>(0, 0) =
        (lastLidarPose.block<3, 3>(0, 0).cast<double>() * relativeLidar).cast<float>();
    return result;
}

double rotationAngleDeg(const Mat4f& a, const Mat4f& b) {
    const Eigen::Matrix3d relative = a.block<3, 3>(0, 0).cast<double>() * b.block<3, 3>(0, 0).cast<double>().transpose();
    const double cosine = std::clamp((relative.trace() - 1.0) * 0.5, -1.0, 1.0);
    return std::acos(cosine) * 180.0 / static_cast<double>(kPi);
}

struct RegistrationResult {
    Mat4f transform{Mat4f::Identity()};
    double fitness{};
    double rmse{};
    // Point-to-plane residuals can look excellent in a corridor while
    // translation along the corridor is unobservable. Keep that geometric
    // information separate from fitness/RMSE so the caller can switch to a
    // distribution-aware fallback instead of accepting a sliding solution.
    bool degenerate{};
    double translationEigenRatio{1.0};
};

RegistrationResult registerAdaptiveVoxelPlanes(const CloudPtr& source,
                                                AdaptiveVoxelPlaneMap& map,
                                                const Mat4f& prediction) {
    RegistrationResult result;
    result.transform = prediction;
    result.rmse = std::numeric_limits<double>::infinity();
    if (!source || source->empty() || map.size() < 20) return result;

    Mat4d transform = prediction.cast<double>();
    const Mat4d prior = transform;
    Eigen::Matrix3d finalTranslationInformation = Eigen::Matrix3d::Zero();
    constexpr int kIterations = 8;
    for (int iteration = 0; iteration < kIterations; ++iteration) {
        Eigen::Matrix<double, 6, 6> hessian = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 1> gradient = Eigen::Matrix<double, 6, 1>::Zero();
        Eigen::Matrix3d translationInformation = Eigen::Matrix3d::Zero();
        std::size_t inliers = 0;
        for (const auto& item : *source) {
            const Vec3d body(item.x, item.y, item.z);
            const Vec3d world = transform.block<3, 3>(0, 0) * body +
                                transform.block<3, 1>(0, 3);
            AdaptiveVoxelPlaneMap::Plane plane;
            double residual = 0.0;
            if (!map.nearestPlane(world, plane, residual)) continue;
            Eigen::Matrix<double, 1, 6> jacobian;
            jacobian.head<3>() = world.cross(plane.normal).transpose();
            jacobian.tail<3>() = plane.normal.transpose();
            const double huberScale = 0.05;
            const double absolute = std::abs(residual);
            const double robust = absolute <= huberScale
                                      ? 1.0
                                      : huberScale / std::max(absolute, 1e-9);
            const double information = robust / (0.001 + plane.variance);
            hessian.noalias() += information * jacobian.transpose() * jacobian;
            gradient.noalias() += information * jacobian.transpose() * residual;
            translationInformation.noalias() +=
                information * plane.normal * plane.normal.transpose();
            ++inliers;
        }
        if (inliers < std::max<std::size_t>(60, source->size() / 12)) break;
        finalTranslationInformation = translationInformation;

        // FAST-LIVO2 obtains this regularisation from the propagated state
        // covariance.  The offline baseline currently has a validated gyro
        // prediction but no trustworthy free-running accelerometer position,
        // so use an explicit anisotropic prior: attitude is strong, position
        // is weak.  It removes the unobservable slide along repeated planes
        // without preventing LiDAR from correcting translation.
        const Vec3d rotationPrior = logSo3(
            transform.block<3, 3>(0, 0) * prior.block<3, 3>(0, 0).transpose());
        const Vec3d translationPrior = transform.block<3, 1>(0, 3) -
                                       prior.block<3, 1>(0, 3);
        constexpr double kRotationPrior = 350.0;
        constexpr double kTranslationPrior = 4.0;
        hessian.block<3, 3>(0, 0).diagonal().array() += kRotationPrior;
        hessian.block<3, 3>(3, 3).diagonal().array() += kTranslationPrior;
        gradient.head<3>() += kRotationPrior * rotationPrior;
        gradient.tail<3>() += kTranslationPrior * translationPrior;
        hessian.diagonal().array() += 1e-6;
        Eigen::Matrix<double, 6, 1> step = -hessian.ldlt().solve(gradient);
        if (!step.allFinite()) break;
        const double rotationNorm = step.head<3>().norm();
        const double translationNorm = step.tail<3>().norm();
        if (rotationNorm > 0.10) step.head<3>() *= 0.10 / rotationNorm;
        if (translationNorm > 0.30) step.tail<3>() *= 0.30 / translationNorm;
        Mat4d update = Mat4d::Identity();
        update.block<3, 3>(0, 0) = expSo3(step.head<3>());
        update.block<3, 1>(0, 3) = step.tail<3>();
        transform = update * transform;
        if (step.head<3>().norm() < 2e-5 && step.tail<3>().norm() < 5e-5) break;
    }

    std::size_t inliers = 0;
    double squaredError = 0.0;
    for (const auto& item : *source) {
        const Vec3d body(item.x, item.y, item.z);
        const Vec3d world = transform.block<3, 3>(0, 0) * body +
                            transform.block<3, 1>(0, 3);
        AdaptiveVoxelPlaneMap::Plane plane;
        double residual = 0.0;
        if (!map.nearestPlane(world, plane, residual)) continue;
        ++inliers;
        squaredError += residual * residual;
    }
    result.transform = transform.cast<float>();
    result.fitness = static_cast<double>(inliers) /
                     static_cast<double>(std::max<std::size_t>(1, source->size()));
    result.rmse = inliers ? std::sqrt(squaredError / static_cast<double>(inliers))
                          : std::numeric_limits<double>::infinity();
    if (finalTranslationInformation.allFinite() &&
        finalTranslationInformation.trace() > 1e-9) {
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(
            finalTranslationInformation, Eigen::EigenvaluesOnly);
        if (solver.info() == Eigen::Success) {
            const auto eigenvalues = solver.eigenvalues();
            const double largest = std::max(eigenvalues.z(), 1e-12);
            result.translationEigenRatio = std::max(0.0, eigenvalues.x()) / largest;
            // Long parallel walls constrain cross-corridor motion but provide
            // almost no evidence along the corridor. Do not mistake their
            // many low-residual points for a fully observable 3-D pose.
            result.degenerate = result.translationEigenRatio < 1e-3;
        }
    }
    return result;
}

RegistrationResult registerScan(const CloudPtr& source, const CloudPtr& target,
                                float voxel, const Mat4f& initial) {
    if (!source || !target || source->empty() || target->empty()) throw std::runtime_error("empty ICP cloud");
    Mat4f transform = initial;
    const std::array<std::pair<double, int>, 3> levels{{
        {std::max(0.8, static_cast<double>(voxel) * 7.0), 60},
        {std::max(0.25, static_cast<double>(voxel) * 4.0), 50},
        {std::max(0.08, static_cast<double>(voxel) * 2.0), 40}}};
    for (const auto& [distance, iterations] : levels) {
        // Use genuinely coarse clouds at the coarse levels. Passing the
        // full-resolution cloud to every GICP level makes correspondence
        // search overly local and can lose lock after a turn or packet gap.
        // The final score below is still measured on the caller's full cloud.
        const float levelVoxel = std::max(voxel, static_cast<float>(distance * 0.5));
        const auto levelSource = voxelCloud(source, levelVoxel);
        const auto levelTarget = voxelCloud(target, levelVoxel);
        if (!levelSource || !levelTarget || levelSource->size() < 40 || levelTarget->size() < 40) continue;
        pcl::GeneralizedIterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> gicp;
        gicp.setInputSource(levelSource);
        gicp.setInputTarget(levelTarget);
        gicp.setMaxCorrespondenceDistance(distance);
        gicp.setMaximumIterations(iterations);
        gicp.setTransformationEpsilon(1e-6);
        gicp.setEuclideanFitnessEpsilon(1e-6);
        Cloud aligned;
        gicp.align(aligned, transform);
        if (gicp.hasConverged()) transform = gicp.getFinalTransformation();
    }
    pcl::KdTreeFLANN<pcl::PointXYZ> tree;
    tree.setInputCloud(target);
    const double gate = std::max(static_cast<double>(voxel) * 2.0, 0.08);
    const double gate2 = gate * gate;
    std::vector<int> indices(1);
    std::vector<float> distances(1);
    std::size_t inliers = 0;
    double sum = 0.0;
    for (const auto& point : *source) {
        pcl::PointXYZ transformed;
        transformed.getVector4fMap() = transform * point.getVector4fMap();
        if (tree.nearestKSearch(transformed, 1, indices, distances) > 0 && distances[0] <= gate2) {
            ++inliers;
            sum += distances[0];
        }
    }
    RegistrationResult result;
    result.transform = transform;
    result.fitness = source->empty() ? 0.0 : static_cast<double>(inliers) / source->size();
    result.rmse = inliers ? std::sqrt(sum / static_cast<double>(inliers)) : std::numeric_limits<double>::infinity();
    return result;
}

// A one-way nearest-neighbour score is not sufficient for a loop closure in a
// repetitive pipe/wall scene: a wrong branch can still put most source points
// close to some target surface.  Validate the candidate in both directions and
// require the two transforms to be inverses.  This rejects the common false
// loop that otherwise pulls a whole revisit onto a parallel/rotated surface and
// creates the severe ghosting seen in long captures.
bool validateSymmetricLoop(const CloudPtr& source, const CloudPtr& target,
                           float voxel, const Mat4f& initial,
                           const Options& options, RegistrationResult& forward,
                           std::string& reason) {
    forward = registerScan(source, target, voxel, initial);
    const auto quality = [&](const RegistrationResult& value) {
        return value.transform.allFinite() && std::isfinite(value.fitness) &&
               std::isfinite(value.rmse) && value.fitness >= options.loopMinFitness &&
               value.rmse <= options.loopMaxRmse;
    };
    if (!quality(forward)) {
        reason = "forward ICP quality";
        return false;
    }
    const Mat4f correction = forward.transform * initial.inverse();
    const double correctionTranslation = correction.block<3, 1>(0, 3).norm();
    const double correctionRotation = rotationAngleDeg(correction, Mat4f::Identity());
    // Partial overlap is normal when revisiting a pipe rack from the opposite
    // direction, so fitness alone cannot be kept near one.  Bound the change
    // from the odometry/BTC hypothesis instead: a candidate that needs a huge
    // jump is a similar-looking structure, not a defensible loop closure.
    if (!std::isfinite(correctionTranslation) || !std::isfinite(correctionRotation) ||
        correctionTranslation > 2.5 || correctionRotation > 35.0) {
        std::ostringstream out;
        out << "loop correction too large (" << correctionTranslation << " m, "
            << correctionRotation << " deg)";
        reason = out.str();
        return false;
    }
    const RegistrationResult reverse = registerScan(
        target, source, voxel, forward.transform.inverse());
    if (!quality(reverse)) {
        reason = "reverse ICP quality";
        return false;
    }
    const Mat4f cycle = reverse.transform * forward.transform;
    const double cycleTranslation = cycle.block<3, 1>(0, 3).norm();
    const double cycleRotation = rotationAngleDeg(cycle, Mat4f::Identity());
    // The clouds are already in the (possibly drifting) world frame, so a
    // genuine loop correction must be invertible to well below the map voxel.
    // Keep the bound permissive enough for sparse outdoor scans but strict
    // enough to reject a second geometrically plausible branch.
    const double maxCycleTranslation = std::max(0.20, options.loopMaxRmse * 2.5);
    const double maxCycleRotation = 8.0;
    if (!std::isfinite(cycleTranslation) || !std::isfinite(cycleRotation) ||
        cycleTranslation > maxCycleTranslation || cycleRotation > maxCycleRotation) {
        std::ostringstream out;
        out << "non-inverse loop transform (cycle " << cycleTranslation << " m, "
            << cycleRotation << " deg)";
        reason = out.str();
        return false;
    }
    return true;
}

RegistrationResult registerPointToPlaneScanToMap(const CloudPtr& source, const CloudPtr& target,
                                                 float voxel, const Mat4f& initial) {
    if (!source || !target || source->empty() || target->size() < 50) {
        throw std::runtime_error("empty point-to-plane map");
    }
    auto normals = std::make_shared<pcl::PointCloud<pcl::Normal>>();
    pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> normalEstimation;
    normalEstimation.setInputCloud(target);
    normalEstimation.setSearchMethod(std::make_shared<pcl::search::KdTree<pcl::PointXYZ>>());
    normalEstimation.setRadiusSearch(std::max(0.12, static_cast<double>(voxel) * 4.0));
    normalEstimation.compute(*normals);
    if (normals->size() != target->size()) throw std::runtime_error("normal estimation failed");

    pcl::KdTreeFLANN<pcl::PointXYZ> tree;
    tree.setInputCloud(target);
    Mat4f transform = initial;
    constexpr int kIterations = 12;
    std::size_t finalInliers = 0;
    double finalSquaredError = std::numeric_limits<double>::infinity();
    std::vector<int> indices(1);
    std::vector<float> distances(1);
    for (int iteration = 0; iteration < kIterations; ++iteration) {
        // Start with a wider basin for the IMU prediction, then tighten the
        // correspondence gate as the scan settles.  A fixed 18 cm gate lets
        // unrelated outdoor surfaces become correspondences and can pull the
        // trajectory into a false local minimum.
        const double progress = static_cast<double>(iteration) /
                                static_cast<double>(std::max(1, kIterations - 1));
        const double gate = std::max(static_cast<double>(voxel) * 2.0,
                                     0.30 - progress * 0.22);
        const double gate2 = gate * gate;
        Eigen::Matrix<double, 6, 6> hessian = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 1> gradient = Eigen::Matrix<double, 6, 1>::Zero();
        std::size_t inliers = 0;
        double squaredError = 0.0;
        for (const auto& sourcePoint : *source) {
            const Eigen::Vector3d p = (transform * sourcePoint.getVector4fMap()).head<3>().cast<double>();
            pcl::PointXYZ query;
            query.x = static_cast<float>(p.x()); query.y = static_cast<float>(p.y()); query.z = static_cast<float>(p.z());
            if (tree.nearestKSearch(query, 1, indices, distances) == 0 || distances[0] > gate2) continue;
            const auto& normalPoint = (*normals)[static_cast<std::size_t>(indices[0])];
            const Eigen::Vector3d n(normalPoint.normal_x, normalPoint.normal_y, normalPoint.normal_z);
            if (!n.allFinite() || n.squaredNorm() < 0.5) continue;
            const auto& targetPoint = (*target)[static_cast<std::size_t>(indices[0])];
            const Eigen::Vector3d q(targetPoint.x, targetPoint.y, targetPoint.z);
            const double residual = n.dot(p - q);
            // Left-multiplicative SE(3) update: dp = w x p + v.
            Eigen::Matrix<double, 1, 6> jacobian;
            jacobian.head<3>() = p.cross(n).transpose();
            jacobian.tail<3>() = n.transpose();
            const double robustScale = 0.05;
            const double absoluteResidual = std::abs(residual);
            const double robustWeight = absoluteResidual <= robustScale
                                            ? 1.0
                                            : robustScale / std::max(absoluteResidual, 1e-9);
            hessian.noalias() += robustWeight * jacobian.transpose() * jacobian;
            gradient.noalias() += robustWeight * jacobian.transpose() * residual;
            squaredError += robustWeight * residual * residual;
            ++inliers;
        }
        if (inliers < 40) break;
        hessian.diagonal().array() += 1e-5;
        const Eigen::Matrix<double, 6, 1> step = -hessian.ldlt().solve(gradient);
        if (!step.allFinite()) break;
        const double angle = step.head<3>().norm();
        Eigen::Matrix3d updateRotation = Eigen::Matrix3d::Identity();
        if (angle > 1e-12) updateRotation = Eigen::AngleAxisd(angle, step.head<3>() / angle).toRotationMatrix();
        Mat4f update = Mat4f::Identity();
        update.block<3, 3>(0, 0) = updateRotation.cast<float>();
        update.block<3, 1>(0, 3) = step.tail<3>().cast<float>();
        transform = update * transform;
        finalInliers = inliers;
        finalSquaredError = squaredError;
        if (step.norm() < 1e-5) break;
    }
    RegistrationResult result;
    result.transform = transform;
    result.fitness = static_cast<double>(finalInliers) / std::max<std::size_t>(1, source->size());
    result.rmse = finalInliers ? std::sqrt(finalSquaredError / static_cast<double>(finalInliers)) : std::numeric_limits<double>::infinity();
    return result;
}

bool validRegistration(const RegistrationResult& result, const Mat4f& previous,
                       double elapsed, const Options& options, std::string& reason,
                       const Mat4f* imuPrediction = nullptr) {
    if (!result.transform.allFinite() || !std::isfinite(result.fitness) || !std::isfinite(result.rmse)) {
        reason = "non-finite ICP result";
        return false;
    }
    if (result.fitness < options.minIcpFitness) {
        std::ostringstream out; out << "fitness " << std::fixed << std::setprecision(3)
                                    << result.fitness << " below " << options.minIcpFitness;
        reason = out.str(); return false;
    }
    if (result.rmse > options.maxIcpRmse) {
        std::ostringstream out; out << "rmse " << std::fixed << std::setprecision(3)
                                    << result.rmse << " m above " << options.maxIcpRmse << " m";
        reason = out.str(); return false;
    }
    const double translation = (result.transform.block<3, 1>(0, 3) - previous.block<3, 1>(0, 3)).norm();
    // Low-overlap registrations are intrinsically ambiguous. Tighten the
    // motion gate for those frames instead of accepting a large jump merely
    // because it is below the global maximum speed. High-confidence scans
    // retain the configured motion envelope.
    const bool uncertain = result.fitness < options.minIcpFitness + 0.10 ||
                           result.rmse > options.maxIcpRmse * 0.45;
    const double translationMargin = uncertain
                                         ? std::min(options.registrationTranslationMargin, 0.15)
                                         : options.registrationTranslationMargin;
    const double translationSpeed = uncertain
                                        ? std::min(options.maxTranslationSpeed, 2.5)
                                        : options.maxTranslationSpeed;
    const double maxTranslation = translationMargin + translationSpeed * elapsed;
    if (translation > maxTranslation) {
        std::ostringstream out; out << "translation " << translation << " m above " << maxTranslation << " m";
        reason = out.str(); return false;
    }
    const double angle = rotationAngleDeg(result.transform, previous);
    double maxAngle = 0.0;
    if (imuPrediction && imuPrediction->allFinite()) {
        // Fast turns are legitimate. Bound the solution around the measured
        // gyro increment instead of a fixed 120 deg/s assumption. The
        // independent rotationConsistentWithImu() gate below also verifies
        // the full SO(3) direction, not only the scalar angle.
        const double imuAngle = rotationAngleDeg(*imuPrediction, previous);
        maxAngle = imuAngle + options.maxImuRotationCorrectionDeg;
    } else {
        const double rotationMargin = uncertain
                                          ? std::min(options.registrationRotationMarginDeg, 7.0)
                                          : options.registrationRotationMarginDeg;
        const double rotationSpeed = uncertain
                                         ? std::min(options.maxRotationSpeedDeg, 75.0)
                                         : options.maxRotationSpeedDeg;
        maxAngle = rotationMargin + rotationSpeed * elapsed;
    }
    if (angle > maxAngle) {
        std::ostringstream out; out << "rotation " << angle << " deg above " << maxAngle << " deg";
        reason = out.str(); return false;
    }
    reason = "accepted";
    return true;
}

bool rotationConsistentWithImu(const RegistrationResult& result, const Mat4f& predicted,
                               const Options& options, std::string& reason) {
    const double correction = rotationAngleDeg(result.transform, predicted);
    if (!std::isfinite(correction) || correction > options.maxImuRotationCorrectionDeg) {
        std::ostringstream out;
        out << "rotation correction " << std::fixed << std::setprecision(3)
            << correction << " deg above IMU gate "
            << options.maxImuRotationCorrectionDeg << " deg";
        reason = out.str();
        return false;
    }
    return true;
}

std::vector<WeightedPoint> reduceVoxels(const std::vector<WeightedPoint>& input, float voxel,
                                       bool bestColor = false) {
    std::unordered_map<VoxelKey, VoxelAccumulator, VoxelHash> map;
    map.reserve(input.size());
    for (const auto& point : input) {
        const VoxelKey key{static_cast<std::int64_t>(std::floor(point.x / voxel)),
                           static_cast<std::int64_t>(std::floor(point.y / voxel)),
                           static_cast<std::int64_t>(std::floor(point.z / voxel))};
        auto& value = map[key];
        // Geometry remains an observation mean. RGB confidence is a maximum,
        // not an accumulated vote: a long blurry revisit must never overrule
        // a clear view merely because it contains more frames.
        const double weight = bestColor ? static_cast<double>(point.count) :
            std::max(0.000001, static_cast<double>(point.weight));
        value.sx += point.x * weight; value.sy += point.y * weight; value.sz += point.z * weight;
        value.sr += point.r * weight; value.sg += point.g * weight; value.sb += point.b * weight;
        value.svx += point.vx * weight; value.svy += point.vy * weight; value.svz += point.vz * weight;
        value.weight += weight;
        value.count += point.count;
        // A geometry voxel remembers its first time-paired colour observation.
        // min(nonzero id) is associative across disk chunks and revisits;
        // geometric confidence/counts must not change the selected photograph.
        if (point.sourceImage && (!value.bestSourceImage || point.sourceImage < value.bestSourceImage) && !bestColor)
            value.bestSourceImage = point.sourceImage;
        if (std::isfinite(point.intensity)) {
            value.intensitySum += point.intensity * weight;
            value.intensityWeight += weight;
        }
        const std::array<float, 3> color{point.r, point.g, point.b};
        if (bestColor && (point.weight > value.bestScore ||
            (point.weight == value.bestScore && (color < value.bestColor ||
             (color == value.bestColor && point.sourceImage < value.bestSourceImage))))) {
            value.bestScore = point.weight;
            value.bestColor = color;
            value.bestSourceImage = point.sourceImage;
        }
    }
    std::vector<WeightedPoint> output;
    output.reserve(map.size());
    for (const auto& [key, value] : map) {
        if (!value.count) continue;
        const double inverse = 1.0 / value.weight;
        output.push_back({static_cast<float>(value.sx * inverse), static_cast<float>(value.sy * inverse),
                          static_cast<float>(value.sz * inverse), static_cast<float>(value.sr * inverse),
                          static_cast<float>(value.sg * inverse), static_cast<float>(value.sb * inverse), value.count,
                          static_cast<float>(value.weight), static_cast<float>(value.svx * inverse),
                          static_cast<float>(value.svy * inverse), static_cast<float>(value.svz * inverse)});
        if (value.intensityWeight > 0)
            output.back().intensity = static_cast<float>(value.intensitySum / value.intensityWeight);
        if (!bestColor) output.back().sourceImage = value.bestSourceImage;
        if (bestColor) {
            auto& point = output.back();
            point.r = value.bestColor[0]; point.g = value.bestColor[1]; point.b = value.bestColor[2];
            point.weight = value.bestScore;
            point.sourceImage = value.bestSourceImage;
        }
    }
    return output;
}

class DiskVoxelFusion {
public:
    struct SpatialChunk {
        VoxelKey key;
        fs::path path;
        std::uint64_t count{};
    };

    DiskVoxelFusion(fs::path scratch, std::string name, float voxel,
                    std::size_t cachePoints, std::size_t fanIn, bool bestColor = false)
        : scratch_(std::move(scratch)), name_(std::move(name)), voxel_(voxel),
          cachePoints_(cachePoints), fanIn_(std::max<std::size_t>(2, fanIn)), bestColor_(bestColor) {
        fs::create_directories(scratch_);
    }

    void add(const std::vector<WeightedPoint>& points) {
        pending_.insert(pending_.end(), points.begin(), points.end());
        if (pending_.size() >= cachePoints_) flush();
    }

    // Reduce one scan before it enters the cross-frame accumulator. A scan
    // can contain many samples in one output voxel, but it contributes only
    // one unit of support to that voxel.
    void addFrame(const std::vector<WeightedPoint>& points) {
        if (points.empty()) return;
        auto frame = reduceVoxels(points, voxel_, bestColor_);
        for (auto& point : frame) {
            if (!bestColor_) point.weight /= static_cast<float>(std::max<std::uint64_t>(1, point.count));
            point.count = 1;
        }
        add(frame);
    }

    // Recover source chunks left by an interrupted fusion or finalization.
    // Only committed VXF files are accepted; .tmp files are ignored.  The
    // caller can then run the normal spatial partition/filter/output path.
    std::size_t restoreExisting() {
        files_.clear();
        std::vector<fs::path> recovered;
        std::size_t nextSequence = 0;
        if (!fs::is_directory(scratch_)) return 0;
        const std::string prefix = name_ + "_";
        for (const auto& entry : fs::directory_iterator(scratch_)) {
            if (!entry.is_regular_file()) continue;
            const auto filename = entry.path().filename().string();
            if (entry.path().extension() != ".vxf" ||
                filename.rfind(prefix, 0) != 0) continue;
            // A filtered product is not an input chunk for this fusion.  It
            // may be left by a crash during the denoise/write phase; the
            // source tile chunks are authoritative and will be regenerated.
            if (filename.rfind(name_ + "_filtered_", 0) == 0 ||
                filename.rfind(name_ + "_denoised_", 0) == 0) continue;
            try {
                (void)chunkPointCount(entry.path());
                recovered.push_back(entry.path());
                const auto stem = entry.path().stem().string();
                const auto separator = stem.find_last_of('_');
                if (separator != std::string::npos && separator + 1 < stem.size()) {
                    try {
                        nextSequence = std::max(nextSequence,
                            static_cast<std::size_t>(std::stoull(stem.substr(separator + 1)) + 1ULL));
                    } catch (const std::exception&) {
                        // A valid VXF with a non-numeric legacy suffix is still
                        // recoverable; writeChunk will use the next known free
                        // numeric sequence below.
                    }
                }
            } catch (const std::exception& error) {
                throw std::runtime_error("invalid recovery chunk " +
                                         entry.path().string() + ": " + error.what());
            }
        }
        std::sort(recovered.begin(), recovered.end());
        files_ = std::move(recovered);
        sequence_ = nextSequence;
        return files_.size();
    }

    std::vector<SpatialChunk> finalizeSpatial(double tileSize) {
        flush();
        if (files_.empty()) return {};
        if (!std::isfinite(tileSize) || tileSize <= 0.0) {
            throw std::runtime_error("invalid fusion spatial tile size");
        }

        // First repartition every bounded fusion cache chunk by world-space
        // tile.  All samples belonging to one output voxel then reside in the
        // same tile, so later reduction never needs the whole map in memory.
        std::unordered_map<VoxelKey, std::vector<fs::path>, VoxelHash> tileFiles;
        int partitionPass = 1;
        const auto sourceFiles = files_;
        files_.clear();
        for (const auto& source : sourceFiles) {
            const auto chunk = readChunk(source);
            std::unordered_map<VoxelKey, std::vector<WeightedPoint>, VoxelHash> buckets;
            for (const auto& point : chunk) {
                const VoxelKey key{
                    static_cast<std::int64_t>(std::floor(static_cast<double>(point.x) / tileSize)),
                    static_cast<std::int64_t>(std::floor(static_cast<double>(point.y) / tileSize)),
                    static_cast<std::int64_t>(std::floor(static_cast<double>(point.z) / tileSize))};
                buckets[key].push_back(point);
            }
            for (auto& [key, points] : buckets) {
                tileFiles[key].push_back(writeChunk(points, partitionPass));
            }
            ++partitionPass;
            fs::remove(source);
        }

        std::vector<SpatialChunk> result;
        result.reserve(tileFiles.size());
        int mergePass = partitionPass + 1;
        for (auto& [key, paths] : tileFiles) {
            while (paths.size() > 1) {
                std::vector<fs::path> merged;
                merged.reserve((paths.size() + fanIn_ - 1) / fanIn_);
                for (std::size_t start = 0; start < paths.size(); start += fanIn_) {
                    std::vector<WeightedPoint> all;
                    const std::size_t end = std::min(paths.size(), start + fanIn_);
                    for (std::size_t i = start; i < end; ++i) {
                        auto part = readChunk(paths[i]);
                        all.insert(all.end(), part.begin(), part.end());
                    }
                    const fs::path output = writeChunk(reduceVoxels(all, voxel_, bestColor_), mergePass++);
                    merged.push_back(output);
                    for (std::size_t i = start; i < end; ++i) fs::remove(paths[i]);
                }
                paths = std::move(merged);
            }
            if (paths.empty()) continue;
            const std::uint64_t count = chunkPointCount(paths.front());
            result.push_back({key, paths.front(), count});
            files_.push_back(paths.front());
        }
        std::sort(result.begin(), result.end(), [](const SpatialChunk& left, const SpatialChunk& right) {
            if (left.key.x != right.key.x) return left.key.x < right.key.x;
            if (left.key.y != right.key.y) return left.key.y < right.key.y;
            return left.key.z < right.key.z;
        });
        return result;
    }

    void cleanup() {
        for (const auto& path : files_) fs::remove(path);
        if (fs::is_directory(scratch_)) {
            for (const auto& entry : fs::directory_iterator(scratch_)) {
                if (entry.path().filename().string().find(name_ + "_") == 0) fs::remove(entry.path());
            }
        }
    }

    static std::vector<WeightedPoint> readChunk(const fs::path& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot read fusion chunk " + path.string());
        char magic[4]{}; in.read(magic, 4);
        std::uint32_t version{}; std::uint64_t count{};
        in.read(reinterpret_cast<char*>(&version), sizeof(version));
        in.read(reinterpret_cast<char*>(&count), sizeof(count));
        const bool legacy = std::memcmp(magic, "VXF1", 4) == 0 && version == 1;
        const bool v2 = std::memcmp(magic, "VXF2", 4) == 0 && version == 2;
        const bool v3 = std::memcmp(magic, "VXF3", 4) == 0 && version == 3;
        const bool current = std::memcmp(magic, "VXF4", 4) == 0 && version == 4;
        if ((!legacy && !v2 && !v3 && !current) || count > 100000000ULL) {
            throw std::runtime_error("invalid fusion chunk " + path.string());
        }
        std::vector<WeightedPoint> points(static_cast<std::size_t>(count));
        if (legacy) {
            struct LegacyPoint { float x, y, z, r, g, b; std::uint64_t count; };
            static_assert(sizeof(LegacyPoint) == 32, "legacy VXF layout changed");
            for (auto& point : points) {
                LegacyPoint old{};
                in.read(reinterpret_cast<char*>(&old), sizeof(old));
                point = {old.x, old.y, old.z, old.r, old.g, old.b, old.count,
                         static_cast<float>(old.count), 0, 0, 0};
            }
        } else if (v2) {
            struct V2Point { float x,y,z,r,g,b; std::uint64_t count; float weight,vx,vy,vz; };
            static_assert(sizeof(V2Point) == 48, "VXF2 disk layout changed");
            for (auto& point : points) {
                V2Point old{};
                in.read(reinterpret_cast<char*>(&old), sizeof(old));
                point = {old.x,old.y,old.z,old.r,old.g,old.b,old.count,old.weight,old.vx,old.vy,old.vz};
            }
        } else {
            in.read(reinterpret_cast<char*>(points.data()), static_cast<std::streamsize>(points.size() * sizeof(WeightedPoint)));
            // VXF3's final four bytes were padding, never an intensity value.
            if (v3) for (auto& p : points) p.intensity = std::numeric_limits<float>::quiet_NaN();
        }
        if (!in) throw std::runtime_error("truncated fusion chunk " + path.string());
        return points;
    }

    static std::uint64_t chunkPointCount(const fs::path& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot read fusion chunk " + path.string());
        char magic[4]{}; in.read(magic, 4);
        std::uint32_t version{}; std::uint64_t count{};
        in.read(reinterpret_cast<char*>(&version), sizeof(version));
        in.read(reinterpret_cast<char*>(&count), sizeof(count));
        const bool legacy = std::memcmp(magic, "VXF1", 4) == 0 && version == 1;
        const bool v2 = std::memcmp(magic, "VXF2", 4) == 0 && version == 2;
        const bool v3 = std::memcmp(magic, "VXF3", 4) == 0 && version == 3;
        const bool current = std::memcmp(magic, "VXF4", 4) == 0 && version == 4;
        if (!in || (!legacy && !v2 && !v3 && !current) || count > 100000000ULL ||
            fs::file_size(path) != 16ULL + count * (legacy ? 32ULL : (v2 ? 48ULL : sizeof(WeightedPoint)))) {
            throw std::runtime_error("invalid fusion chunk " + path.string());
        }
        return count;
    }

    static void writeStandaloneChunk(const fs::path& path,
                                     const std::vector<WeightedPoint>& points) {
        const fs::path temporary = path.string() + ".tmp";
        std::ofstream out(temporary, std::ios::binary);
        if (!out) throw std::runtime_error("cannot write filtered chunk " + temporary.string());
        out.write("VXF4", 4);
        const std::uint32_t version = 4;
        const std::uint64_t count = points.size();
        out.write(reinterpret_cast<const char*>(&version), sizeof(version));
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        if (!points.empty()) {
            out.write(reinterpret_cast<const char*>(points.data()),
                      static_cast<std::streamsize>(points.size() * sizeof(WeightedPoint)));
        }
        out.close();
        if (!out) throw std::runtime_error("cannot finalize filtered chunk " + temporary.string());
        std::error_code ec;
        fs::rename(temporary, path, ec);
        if (ec) {
            fs::remove(temporary);
            throw std::runtime_error("cannot publish filtered chunk " + path.string() + ": " + ec.message());
        }
    }

private:
    fs::path writeChunk(const std::vector<WeightedPoint>& points, int pass) {
        const fs::path path = scratch_ / (name_ + "_" + std::to_string(pass) + "_" + std::to_string(sequence_++) + ".vxf");
        const fs::path temporary = path.string() + ".tmp";
        std::ofstream out(temporary, std::ios::binary);
        if (!out) throw std::runtime_error("cannot write fusion chunk " + temporary.string());
        out.write("VXF4", 4);
        const std::uint32_t version = 4;
        const std::uint64_t count = points.size();
        out.write(reinterpret_cast<const char*>(&version), sizeof(version));
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        for (const auto& point : points) out.write(reinterpret_cast<const char*>(&point), sizeof(point));
        out.close();
        if (!out) throw std::runtime_error("cannot finalize fusion chunk " + temporary.string());
        std::error_code ec;
        fs::rename(temporary, path, ec);
        if (ec) {
            fs::remove(temporary);
            throw std::runtime_error("cannot publish fusion chunk " + path.string() + ": " + ec.message());
        }
        return path;
    }

    fs::path scratch_;
    std::string name_;
    float voxel_;
    std::size_t cachePoints_;
    std::size_t fanIn_;
    std::size_t sequence_{};
    bool bestColor_{};
    std::vector<WeightedPoint> pending_;
    std::vector<fs::path> files_;

    void flush() {
        if (pending_.empty()) return;
        const auto reduced = reduceVoxels(pending_, voxel_, bestColor_);
        files_.push_back(writeChunk(reduced, 0));
        pending_.clear();
        pending_.shrink_to_fit();
    }
};

QImage loadImage(const fs::path& path) {
#ifdef _WIN32
    QImage image(QString::fromWCharArray(path.wstring().c_str()));
#else
    QImage image(QString::fromUtf8(path.string().c_str()));
#endif
    return image.convertToFormat(QImage::Format_RGB888);
}

struct ImageQuality {
    static constexpr int columns = 8, rows = 6;
    std::array<double, columns * rows> sharpness{}, clipped{};
    double clippedFraction{};
    std::size_t cell(double u, double v, int width, int height) const {
        const int x = std::clamp(static_cast<int>(u * columns / std::max(1, width)), 0, columns - 1);
        const int y = std::clamp(static_cast<int>(v * rows / std::max(1, height)), 0, rows - 1);
        return static_cast<std::size_t>(y * columns + x);
    }
    double weight(double u, double v, int width, int height, double globalSharpness) const {
        const auto i = cell(u, v, width, height);
        // Low texture alone is not evidence of blur. Keep a non-zero floor,
        // but prefer detailed, well exposed patches when views overlap.
        const double detail = std::clamp(std::log1p(sharpness[i]) /
            std::max(1.0, std::log1p(globalSharpness)), 0.0, 1.5);
        return (.4 + .6 * detail) * std::clamp(1.0 - .75 * clipped[i], .25, 1.0);
    }
};

class ImageCache {
public:
    explicit ImageCache(std::size_t capacity) : capacity_(std::max<std::size_t>(1, capacity)) {}

    bool get(const fs::path& path, QImage& image, double& sharpness, ImageQuality* quality = nullptr) {
        const std::string key = path.lexically_normal().string();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->key != key) continue;
            image = it->image;
            sharpness = it->sharpness;
            if (quality) *quality = it->quality;
            Entry entry = std::move(*it);
            entries_.erase(it);
            entries_.push_front(std::move(entry));
            return !image.isNull();
        }
        Entry entry;
        entry.key = key;
        entry.image = loadImage(path);
        entry.sharpness = entry.image.isNull() ? 0.0 : computeSharpness(entry.image, entry.quality);
        image = entry.image;
        sharpness = entry.sharpness;
        if (quality) *quality = entry.quality;
        entries_.push_front(std::move(entry));
        while (entries_.size() > capacity_) entries_.pop_back();
        return !image.isNull();
    }

private:
    struct Entry {
        std::string key;
        QImage image;
        double sharpness{};
        ImageQuality quality;
    };

    static double computeSharpness(const QImage& source, ImageQuality& quality) {
        // Work on a bounded grayscale image. The variance of a 4-neighbour
        // Laplacian is cheap to compute. It is a quality heuristic, so low
        // texture, exposure and sensor noise can also affect this score.
        const QImage gray = source.scaled(320, 240, Qt::KeepAspectRatio,
                                          Qt::FastTransformation)
                                  .convertToFormat(QImage::Format_Grayscale8);
        if (gray.width() < 5 || gray.height() < 5) return 0.0;
        long double sum = 0.0;
        long double sumSq = 0.0;
        std::size_t count = 0;
        std::array<long double, ImageQuality::columns * ImageQuality::rows> localSum{}, localSq{};
        std::array<std::size_t, ImageQuality::columns * ImageQuality::rows> localCount{}, clippedCount{};
        for (int y = 1; y + 1 < gray.height(); ++y) {
            const auto* above = gray.constScanLine(y - 1);
            const auto* row = gray.constScanLine(y);
            const auto* below = gray.constScanLine(y + 1);
            for (int x = 1; x + 1 < gray.width(); ++x) {
                const int lap = 4 * static_cast<int>(row[x]) -
                                static_cast<int>(row[x - 1]) -
                                static_cast<int>(row[x + 1]) -
                                static_cast<int>(above[x]) -
                                static_cast<int>(below[x]);
                sum += lap;
                sumSq += static_cast<long double>(lap) * lap;
                ++count;
                const auto cell = quality.cell(x, y, gray.width(), gray.height());
                localSum[cell] += lap;
                localSq[cell] += static_cast<long double>(lap) * lap;
                ++localCount[cell];
                if (row[x] <= 5 || row[x] >= 250) ++clippedCount[cell];
            }
        }
        if (count < 2) return 0.0;
        const long double mean = sum / static_cast<long double>(count);
        std::size_t allClipped = 0;
        for (std::size_t i = 0; i < localCount.size(); ++i) {
            if (!localCount[i]) continue;
            const auto n = static_cast<long double>(localCount[i]);
            const auto m = localSum[i] / n;
            quality.sharpness[i] = std::max(0.0, static_cast<double>(localSq[i] / n - m * m));
            quality.clipped[i] = static_cast<double>(clippedCount[i]) / localCount[i];
            allClipped += clippedCount[i];
        }
        quality.clippedFraction = static_cast<double>(allClipped) / count;
        return static_cast<double>(sumSq / static_cast<long double>(count) - mean * mean);
    }

    std::size_t capacity_;
    std::deque<Entry> entries_;
};

struct ImageProjection {
    double u{};
    double v{};
    double depth{};
};

// The deskewed scan and its saved XYZ stay at the scan-end LIO pose.
// Only the colour lookup is moved to the actual image acquisition time.
class RgbPoseTimeline {
public:
    RgbPoseTimeline(const std::vector<AcceptedScan>& accepted,
                    const Calibration& calibration) {
        Mat4d imuFromLidar = Mat4d::Identity();
        imuFromLidar.block<3, 3>(0, 0) = calibration.lidarToImuR;
        imuFromLidar.block<3, 1>(0, 3) = calibration.lidarToImuT;
        for (const auto& scan : accepted) {
            if (scan.lioMotion.empty()) continue;
            const auto& end = scan.lioMotion.back();
            Mat4d predictedEnd = Mat4d::Identity();
            predictedEnd.block<3, 3>(0, 0) = end.world_from_imu_rotation;
            predictedEnd.block<3, 1>(0, 3) = end.world_from_imu_translation;
            predictedEnd *= imuFromLidar;
            const Mat4d correction = scan.optimizedPose.cast<double>() * predictedEnd.inverse();
            for (const auto& knot : scan.lioMotion) {
                Mat4d pose = Mat4d::Identity();
                pose.block<3, 3>(0, 0) = knot.world_from_imu_rotation;
                pose.block<3, 1>(0, 3) = knot.world_from_imu_translation;
                pose = correction * pose * imuFromLidar;
                knots_.push_back({knot.stamp_ns, pose});
            }
        }
        std::stable_sort(knots_.begin(), knots_.end(), [](const Knot& a, const Knot& b) {
            return a.stamp < b.stamp;
        });
        knots_.erase(std::unique(knots_.begin(), knots_.end(), [](const Knot& a, const Knot& b) {
            return a.stamp == b.stamp;
        }), knots_.end());
    }

    bool poseAt(std::int64_t stamp, Mat4d& pose) const {
        if (knots_.empty() || stamp < knots_.front().stamp || stamp > knots_.back().stamp) return false;
        const auto right = std::lower_bound(knots_.begin(), knots_.end(), stamp,
            [](const Knot& item, std::int64_t t) { return item.stamp < t; });
        if (right == knots_.end()) return false;
        if (right == knots_.begin() || right->stamp == stamp) { pose = right->pose; return true; }
        const auto& left = *(right - 1);
        if (right->stamp - left.stamp > 250000000LL) return false;
        const double alpha = static_cast<double>(stamp - left.stamp) /
                             static_cast<double>(right->stamp - left.stamp);
        pose.setIdentity();
        pose.block<3, 3>(0, 0) = Eigen::Quaterniond(left.pose.block<3, 3>(0, 0))
            .slerp(alpha, Eigen::Quaterniond(right->pose.block<3, 3>(0, 0))).normalized().toRotationMatrix();
        pose.block<3, 1>(0, 3) = (1.0 - alpha) * left.pose.block<3, 1>(0, 3) +
                                alpha * right->pose.block<3, 1>(0, 3);
        return pose.allFinite();
    }
private:
    // MSVC stable_sort's temporary buffer rejects extended-aligned records.
    struct Knot { std::int64_t stamp; Eigen::Matrix<double, 4, 4, Eigen::DontAlign> pose; };
    std::vector<Knot> knots_;
};

// Assign one clear image to each small pose/time neighbourhood. All LiDAR
// scans still contribute geometry, and are transformed to that image's pose.
std::vector<ScanMeta> selectRgbKeyframes(const std::vector<AcceptedScan>& accepted,
                                        const std::vector<ScanMeta>& scans,
                                        const std::vector<RgbMeta>& images,
                                        const RgbPoseTimeline& timeline,
                                        const Options& options, ImageCache& cache) {
    auto result = scans;
    if (!options.rgbKeyframes || accepted.empty() || images.empty()) return result;
    const auto stampOf = [&](const AcceptedScan& scan) {
        return scan.lioMotion.empty() ? lidarClockStamp(scans[static_cast<std::size_t>(scan.scanIndex)]) + 100000000LL
                                     : scan.lioMotion.back().stamp_ns;
    };
    for (std::size_t begin = 0; begin < accepted.size();) {
        std::size_t end = begin + 1;
        const auto firstStamp = stampOf(accepted[begin]);
        const auto& firstPose = accepted[begin].optimizedPose;
        for (; end < accepted.size(); ++end) {
            const auto& pose = accepted[end].optimizedPose;
            if ((pose.block<3, 1>(0, 3) - firstPose.block<3, 1>(0, 3)).norm() >= options.rgbKeyframeTranslation ||
                rotationAngleDeg(pose, firstPose) >= options.rgbKeyframeRotationDeg ||
                (stampOf(accepted[end]) - firstStamp) * 1e-9 >= options.rgbKeyframeSeconds) break;
        }
        const auto lastStamp = stampOf(accepted[end - 1]);
        const auto margin = static_cast<std::int64_t>(options.maxRgbPairingSec * 1e9);
        auto it = std::lower_bound(images.begin(), images.end(), firstStamp - margin,
            [](const RgbMeta& frame, std::int64_t stamp) { return frame.alignedReceiveNs < stamp; });
        const RgbMeta* best = nullptr;
        double bestScore = -1.0;
        for (; it != images.end() && it->alignedReceiveNs <= lastStamp + margin; ++it) {
            Mat4d pose, before, after;
            if (!timeline.poseAt(it->alignedReceiveNs, pose)) continue;
            QImage image; double sharpness = 0; ImageQuality quality;
            if (!cache.get(it->image, image, sharpness, &quality) || sharpness < options.minImageSharpness) continue;
            double angularSpeed = 0;
            if (timeline.poseAt(it->alignedReceiveNs - 10000000LL, before) &&
                timeline.poseAt(it->alignedReceiveNs + 10000000LL, after)) {
                angularSpeed = Eigen::AngleAxisd(before.block<3, 3>(0, 0).transpose() *
                                                 after.block<3, 3>(0, 0)).angle() / 0.02;
            }
            const double score = std::log1p(sharpness) * (1.0 - .75 * quality.clippedFraction) /
                                 (1.0 + 4.0 * angularSpeed * angularSpeed);
            if (score > bestScore) { bestScore = score; best = &*it; }
        }
        for (std::size_t i = begin; i < end; ++i) {
            auto& scan = result[static_cast<std::size_t>(accepted[i].scanIndex)];
            if (!best) { scan.image.clear(); continue; }
            scan.image = best->image; scan.imageStamp = best->imageStampNs;
            scan.imageReceive = best->receiveNs;
            scan.imageDelta = best->alignedReceiveNs - stampOf(accepted[i]);
        }
        begin = end;
    }
    return result;
}

bool projectToImage(const QImage& image, const Vec3f& point, const Calibration& calibration,
                    ImageProjection& projection) {
    const Vec3d lidarPoint = point.cast<double>();
    const Vec3d camera = calibration.lidarToCameraR * lidarPoint + calibration.lidarToCameraT;
    if (!camera.allFinite() || camera.z() <= 0.15 || image.width() != calibration.imageWidth ||
        image.height() != calibration.imageHeight) return false;
    const double x = camera.x() / camera.z();
    const double y = camera.y() / camera.z();
    const double k1 = calibration.distortion[0], k2 = calibration.distortion[1];
    const double p1 = calibration.distortion[2], p2 = calibration.distortion[3], k3 = calibration.distortion[4];
    const double radius2 = x * x + y * y;
    const double radius4 = radius2 * radius2;
    const double radial = 1.0 + k1 * radius2 + k2 * radius4 + k3 * radius4 * radius2;
    // A high-order radial model can fold distant off-screen rays back into
    // the image. Reject its non-monotonic branch before pixel sampling.
    if (radial <= 0.0 || 1.0 + 3.0 * k1 * radius2 + 5.0 * k2 * radius4 +
                           7.0 * k3 * radius4 * radius2 <= 0.0) return false;
    const double xd = x * radial + 2.0 * p1 * x * y + p2 * (radius2 + 2.0 * x * x);
    const double yd = y * radial + p1 * (radius2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    const double u = calibration.fx * xd + calibration.cx;
    const double v = calibration.fy * yd + calibration.cy;
    if (!std::isfinite(u) || !std::isfinite(v) ||
        u < 1.0 || u >= image.width() - 2.0 || v < 1.0 || v >= image.height() - 2.0) return false;
    projection = {u, v, camera.z()};
    return true;
}

bool sampleRgbAt(const QImage& image, const ImageProjection& projection,
                 std::array<std::uint8_t, 3>& color) {
    const double u = projection.u;
    const double v = projection.v;
    const int x0 = static_cast<int>(std::floor(u));
    const int y0 = static_cast<int>(std::floor(v));
    const double dx = u - x0, dy = v - y0;
    auto pixel = [&image](int px, int py) {
        const auto* row = image.constScanLine(py);
        const auto* p = row + px * 3;
        return Eigen::Vector3d(p[0], p[1], p[2]);
    };
    const Eigen::Vector3d c00 = pixel(x0, y0), c10 = pixel(x0 + 1, y0);
    const Eigen::Vector3d c01 = pixel(x0, y0 + 1), c11 = pixel(x0 + 1, y0 + 1);
    const Eigen::Vector3d value = c00 * (1.0 - dx) * (1.0 - dy) + c10 * dx * (1.0 - dy) +
                                  c01 * (1.0 - dx) * dy + c11 * dx * dy;
    for (int i = 0; i < 3; ++i) color[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(std::clamp(std::lround(value[i]), 0L, 255L));
    return true;
}

bool sampleRgb(const QImage& image, const Vec3f& point, const Calibration& calibration,
               std::array<std::uint8_t, 3>& color) {
    ImageProjection projection;
    return projectToImage(image, point, calibration, projection) && sampleRgbAt(image, projection, color);
}

bool isVisibleInImage(const ImageProjection& projection, const std::vector<float>& zBuffer,
                      int width, int height) {
    const int x = std::clamp(static_cast<int>(std::lround(projection.u)), 0, width - 1);
    const int y = std::clamp(static_cast<int>(std::lround(projection.v)), 0, height - 1);
    float nearest1 = std::numeric_limits<float>::infinity();
    for (int dy = -1; dy <= 1; ++dy) {
        const int py = y + dy;
        if (py < 0 || py >= height) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            const int px = x + dx;
            if (px < 0 || px >= width) continue;
            nearest1 = std::min(nearest1, zBuffer[static_cast<std::size_t>(py * width + px)]);
        }
    }
    // Tight tolerance on immediate 3x3 neighborhood absorbs pixel quantization while
    // rejecting background points directly behind a foreground surface.
    if (!std::isfinite(nearest1) ||
        projection.depth > nearest1 + std::max(0.06, projection.depth * 0.015)) {
        return false;
    }
    // Foreground depth-discontinuity silhouette guard (5 px circular radius):
    // rejects background wall/floor points that fall within 5 px of a closer foreground
    // object's silhouette (e.g. equipment, display stands, flagpoles, drone arms) so
    // residual pose/calibration jitter or sparse LiDAR gaps on the foreground object
    // cannot bleed foreground equipment colors onto the wall or floor.
    // Foreground points themselves are unaffected because neighbors are farther, not closer.
    const float silThresh = static_cast<float>(projection.depth - std::max(0.20, projection.depth * 0.05));
    constexpr int silRad = 5;
    for (int dy = -silRad; dy <= silRad; ++dy) {
        const int py = y + dy;
        if (py < 0 || py >= height) continue;
        const std::size_t rowOff = static_cast<std::size_t>(py * width);
        for (int dx = -silRad; dx <= silRad; ++dx) {
            if (dx * dx + dy * dy > 26 || (std::abs(dx) <= 1 && std::abs(dy) <= 1)) continue;
            const int px = x + dx;
            if (px < 0 || px >= width) continue;
            if (zBuffer[rowOff + static_cast<std::size_t>(px)] < silThresh) return false;
        }
    }
    return true;
}

std::array<float, 3> depthPseudoColor(float rangeMeters, double nearMeters, double farMeters,
                                      double gamma = 0.62, int bands = 64);

std::array<float, 3> lidarPseudoColor(const Vec3f& world, std::uint8_t reflectivity,
                                      const Options& options) {
    if (options.lidarColorMode == "edges" || options.lidarColorMode == "segments")
        return offline_segment::spatialColor(world.x(),world.y(),world.z());
    if (options.lidarColorMode == "reflectivity")
        return offline_intensity::color(reflectivity,options.intensityLow,options.intensityHigh,options.intensityGray);
    const float coordinate = options.lidarColorMode == "height" ? world.z() : world.norm();
    return depthPseudoColor(coordinate, options.lidarColorNear, options.lidarColorFar,
                            options.lidarColorGamma, options.lidarColorBands);
}

std::vector<WeightedPoint> colorized(const std::vector<Vec3f>& localPoints, const Mat4f& pose,
                                     const ScanMeta& scan, const Calibration& calibration, const Options& options,
                                     int& projected, std::vector<WeightedPoint>* rgbOnly) {
    projected = 0;
    QImage image = loadImage(scan.image);
    if (image.isNull()) throw std::runtime_error("cannot decode image " + scan.image.string());
    std::vector<WeightedPoint> geometry;
    geometry.reserve(localPoints.size());
    if (rgbOnly) rgbOnly->clear();
    if (rgbOnly) rgbOnly->reserve(localPoints.size() / 4);
    for (const auto& local : localPoints) {
        Eigen::Vector4f homogeneous(local.x(), local.y(), local.z(), 1.0f);
        const Vec3f world = (pose * homogeneous).head<3>();
        const auto fallback = lidarPseudoColor(world, 0, options);
        std::array<std::uint8_t, 3> color{
            static_cast<std::uint8_t>(std::lround(fallback[0])),
            static_cast<std::uint8_t>(std::lround(fallback[1])),
            static_cast<std::uint8_t>(std::lround(fallback[2]))};
        const bool hasColor = sampleRgb(image, local, calibration, color);
        if (hasColor) ++projected;
        geometry.push_back({world.x(), world.y(), world.z(), static_cast<float>(color[0]),
                            static_cast<float>(color[1]), static_cast<float>(color[2]), 1});
        if (hasColor && rgbOnly) {
            rgbOnly->push_back({world.x(), world.y(), world.z(), static_cast<float>(color[0]),
                                static_cast<float>(color[1]), static_cast<float>(color[2]), 1});
        }
    }
    return geometry;
}

std::array<float, 3> depthPseudoColor(float rangeMeters, double nearMeters, double farMeters,
                                      double gamma, int bands) {
    // Fixed-range, high-resolution depth ramp: near = red, far = violet-blue.
    // HSV gives hundreds of smoothly varying colours instead of a small set of
    // hand-picked stops. Optional quantisation keeps neighbouring surfaces
    // visually grouped while retaining far more depth bands than the old map.
    float t = std::clamp(static_cast<float>((rangeMeters - nearMeters) /
                                            std::max(0.001, farMeters - nearMeters)),
                         0.0f, 1.0f);
    t = std::pow(t, static_cast<float>(std::clamp(gamma, 0.15, 2.0)));
    if (bands > 1) {
        t = std::round(t * static_cast<float>(bands - 1)) /
            static_cast<float>(bands - 1);
    }
    const float hue = std::clamp((1.0f - t) * 0.72f, 0.0f, 0.72f);
    const float h = hue * 6.0f;
    const int sector = std::min(5, static_cast<int>(std::floor(h)));
    const float f = h - static_cast<float>(sector);
    constexpr float saturation = 0.92f;
    constexpr float value = 1.0f;
    const float p = value * (1.0f - saturation);
    const float q = value * (1.0f - saturation * f);
    const float u = value * (1.0f - saturation * (1.0f - f));
    float r{}, g{}, b{};
    switch (sector) {
        case 0: r = value; g = u; b = p; break;
        case 1: r = q; g = value; b = p; break;
        case 2: r = p; g = value; b = u; break;
        case 3: r = p; g = q; b = value; break;
        case 4: r = u; g = p; b = value; break;
        default: r = value; g = p; b = q; break;
    }
    return {255.0f * r, 255.0f * g, 255.0f * b};
}

std::vector<WeightedPoint> depthColorizedLidar(const std::vector<Vec3f>& localPoints, const Mat4f& pose,
                                                const Options& options) {
    std::vector<WeightedPoint> result;
    result.reserve(localPoints.size());
    for (const Vec3f& local : localPoints) {
        const Vec3f world = (pose * Eigen::Vector4f(local.x(), local.y(), local.z(), 1.0f)).head<3>();
        const auto rgb = lidarPseudoColor(world, 0, options);
        result.push_back({world.x(), world.y(), world.z(), rgb[0], rgb[1], rgb[2], 1});
    }
    return result;
}

bool rawPointInRange(const LidarPoint& point, const Options& options, Vec3f& local) {
    local = Vec3f(point.x, point.y, point.z);
    if (!local.allFinite()) return false;
    const double range = local.norm();
    return range >= options.blind && range <= options.maxRange;
}

std::vector<WeightedPoint> motionCompensatedGeometry(const std::vector<LidarPoint>& raw,
                                                      const Mat4f& startPose,
                                                      std::uint64_t scanDurationNs, const ScanMeta& scan,
                                                      const ImuPreintegrator& preintegrator,
                                                      const Calibration& calibration, const Options& options,
                                                      ImageCache& imageCache,
                                                      int& projected, std::vector<WeightedPoint>* rgbOnly,
                                                      std::vector<WeightedPoint>* lidarOnly,
                                                      bool* imageRejectedForBlur,
                                                      bool useDeskew,
                                                      const Vec3f& translationDeskewLocal,
                                                      const std::vector<offline_lio::MotionKnot>* lioMotion = nullptr,
                                                      const offline_lio::Config* lioConfig = nullptr,
                                                      const RgbPoseTimeline* rgbTimeline = nullptr,
                                                      std::uint32_t pairedImage = 0) {
    projected = 0;
    QImage image;
    if (imageRejectedForBlur) *imageRejectedForBlur = false;
    const auto maxPairingNs = static_cast<std::int64_t>(std::llround(
        (options.maxRgbPairingSec + (options.rgbKeyframes && rgbTimeline ? options.rgbKeyframeSeconds : 0.0)) * 1e9));
    double imageSharpness = 0.0;
    bool hasImage = !options.lidarOnly && std::llabs(scan.imageDelta) <= maxPairingNs &&
                    !scan.image.empty() && fs::is_regular_file(scan.image) &&
                    imageCache.get(scan.image, image, imageSharpness);
    if (hasImage && imageSharpness < options.minImageSharpness) {
        hasImage = false;
        if (imageRejectedForBlur) *imageRejectedForBlur = true;
    }
    Mat4d imageFromScan = Mat4d::Identity();
    if (hasImage && rgbTimeline) {
        Mat4d imagePose;
        const auto imageStamp = options.rgbClock == "receive" ? scan.imageReceive : scan.imageStamp;
        const auto correctedStamp = imageStamp + static_cast<std::int64_t>(
            std::llround(calibration.imageTimeOffsetSec * 1e9));
        if (!rgbTimeline->poseAt(correctedStamp, imagePose)) {
            // Keep geometry when there is no trustworthy trajectory bracket.
            hasImage = false;
        } else {
            imageFromScan = imagePose.inverse() * startPose.cast<double>();
        }
    }
    const auto atImageTime = [&](const Vec3f& scanPoint) -> Vec3f {
        return (imageFromScan * Eigen::Vector4d(scanPoint.x(), scanPoint.y(), scanPoint.z(), 1.0))
            .head<3>().cast<float>();
    };
    const double duration = static_cast<double>(std::max<std::uint64_t>(1, scanDurationNs));
    const int imageWidth = hasImage ? image.width() : 0;
    const int imageHeight = hasImage ? image.height() : 0;
    std::vector<float> zBuffer(hasImage ? static_cast<std::size_t>(imageWidth * imageHeight) : 0,
                               std::numeric_limits<float>::infinity());
    const auto localAndWorld = [&](const LidarPoint& point, double alpha,
                                   Vec3f& local, Vec3f& world) {
        if (useDeskew) {
            if (lioMotion && !lioMotion->empty() && lioConfig) {
                const offline_lio::LidarPoint lioPoint{
                    Vec3d(point.x, point.y, point.z), point.offsetNs};
                local = offline_lio::FastLioOffline::deskewPoint(lioPoint, *lioMotion,
                                                                  *lioConfig);
            } else {
                local = deskewPoint(point, scan.timebase, preintegrator, calibration);
            }
            if (!local.allFinite()) return false;
            if ((!lioMotion || lioMotion->empty()) && translationDeskewLocal.allFinite()) {
                local += static_cast<float>(std::clamp(alpha, 0.0, 1.0)) *
                         translationDeskewLocal;
            }
            world = (startPose * Eigen::Vector4f(local.x(), local.y(), local.z(), 1.0f)).head<3>();
            return world.allFinite();
        }
        local = Vec3f(point.x, point.y, point.z);
        if (!local.allFinite()) return false;
        world = (startPose * Eigen::Vector4f(local.x(), local.y(), local.z(), 1.0f)).head<3>();
        return world.allFinite();
    };
    // Splat the sparse Livox samples across one neighbouring pixel.  This
    // creates a conservative per-frame visibility test without inventing
    // depth for pixels the LiDAR did not observe.
    for (const auto& point : raw) {
        if (!hasImage || !options.rgbOcclusionCheck) break;
        Vec3f rawLocal;
        if (!rawPointInRange(point, options, rawLocal)) continue;
        ImageProjection projection;
        Vec3f local;
        Vec3f unusedWorld;
        const double alpha = std::clamp(static_cast<double>(point.offsetNs) / duration, 0.0, 1.0);
        if (!localAndWorld(point, alpha, local, unusedWorld)) continue;
        if (!projectToImage(image, atImageTime(local), calibration, projection)) continue;
        const int x = std::clamp(static_cast<int>(std::lround(projection.u)), 0, imageWidth - 1);
        const int y = std::clamp(static_cast<int>(std::lround(projection.v)), 0, imageHeight - 1);
        for (int dy = -1; dy <= 1; ++dy) {
            const int py = y + dy;
            if (py < 0 || py >= imageHeight) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                const int px = x + dx;
                if (px < 0 || px >= imageWidth) continue;
                auto& depth = zBuffer[static_cast<std::size_t>(py * imageWidth + px)];
                depth = std::min(depth, static_cast<float>(projection.depth));
            }
        }
    }
    std::vector<WeightedPoint> geometry;
    geometry.reserve(raw.size());
    if (rgbOnly) {
        rgbOnly->clear();
        rgbOnly->reserve(raw.size() / 4);
    }
    if (lidarOnly) {
        lidarOnly->clear();
        lidarOnly->reserve(raw.size());
    }
    for (const auto& point : raw) {
        Vec3f rawLocal;
        if (!rawPointInRange(point, options, rawLocal)) continue;
        const double alpha = std::clamp(static_cast<double>(point.offsetNs) / duration, 0.0, 1.0);
        Vec3f local;
        Vec3f world;
        if (!localAndWorld(point, alpha, local, world)) continue;
        const auto fallback = lidarPseudoColor(world, point.reflectivity, options);
        std::array<std::uint8_t, 3> color{
            static_cast<std::uint8_t>(std::lround(fallback[0])),
            static_cast<std::uint8_t>(std::lround(fallback[1])),
            static_cast<std::uint8_t>(std::lround(fallback[2]))};
        ImageProjection projection;
        const bool hasColor = hasImage && projectToImage(image, atImageTime(local), calibration, projection) &&
                              (!options.rgbOcclusionCheck || isVisibleInImage(projection, zBuffer, imageWidth, imageHeight)) &&
                              sampleRgbAt(image, projection, color);
        if (hasColor) ++projected;
        geometry.push_back({world.x(), world.y(), world.z(), static_cast<float>(color[0]),
                            static_cast<float>(color[1]), static_cast<float>(color[2]), 1});
        if (lidarOnly) {
            lidarOnly->push_back({world.x(), world.y(), world.z(), fallback[0], fallback[1], fallback[2], 1});
            lidarOnly->back().intensity = point.reflectivity;
            // A scan can contain points well outside the paired camera's view.
            // Only the individual points that passed projection carry its ID.
            if (hasColor) lidarOnly->back().sourceImage = pairedImage;
            if (options.surfaceFusion) {
                auto& observation = lidarOnly->back();
                const Vec3f towardSensor = startPose.block<3, 1>(0, 3) - world;
                const float range = towardSensor.norm();
                if (range > 0.0f) {
                    const Vec3f view = towardSensor / range;
                    observation.vx = view.x(); observation.vy = view.y(); observation.vz = view.z();
                    observation.weight = 1.0f / (1.0f + (range * range) / 400.0f);
                }
            }
        }
        if (hasColor && rgbOnly) {
            rgbOnly->push_back({world.x(), world.y(), world.z(), static_cast<float>(color[0]),
                                static_cast<float>(color[1]), static_cast<float>(color[2]), 1});
            auto& observation = rgbOnly->back();
            const Vec3f view = startPose.block<3, 1>(0, 3) - world;
            if (view.norm() > 1e-6f) {
                const Vec3f unit = view.normalized();
                observation.vx = unit.x(); observation.vy = unit.y(); observation.vz = unit.z();
            }
            const double edge = std::min({projection.u, projection.v,
                imageWidth - 1.0 - projection.u, imageHeight - 1.0 - projection.v});
            observation.weight = static_cast<float>(
                std::log1p(imageSharpness) * std::clamp(edge / 40.0, 0.05, 1.0) /
                (1.0 + projection.depth * projection.depth / 100.0));
        }
    }
    return geometry;
}

std::vector<WeightedPoint> motionCompensatedDepthLidar(const std::vector<LidarPoint>& raw,
                                                        const Mat4f& startPose, const Mat4f& endPose,
                                                        std::uint64_t scanDurationNs, std::uint64_t timebase,
                                                        const ImuPreintegrator& preintegrator,
                                                        const Calibration& calibration,
                                                        const Options& options) {
    const double duration = static_cast<double>(std::max<std::uint64_t>(1, scanDurationNs));
    std::vector<WeightedPoint> result;
    result.reserve(raw.size());
    for (const auto& point : raw) {
        Vec3f rawLocal;
        if (!rawPointInRange(point, options, rawLocal)) continue;
        const double alpha = std::clamp(static_cast<double>(point.offsetNs) / duration, 0.0, 1.0);
        Vec3f local;
        Vec3f world;
        if (!deskewedWorldPoint(point, timebase, preintegrator, calibration,
                                startPose, endPose, alpha, local, world)) continue;
        const auto rgb = lidarPseudoColor(world, point.reflectivity, options);
        result.push_back({world.x(), world.y(), world.z(), rgb[0], rgb[1], rgb[2], 1});
        result.back().intensity = point.reflectivity;
    }
    return result;
}

std::vector<WeightedPoint> denoiseRgb(const std::vector<WeightedPoint>& input,
                                      double stdRatio, int meanK) {
    auto cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZRGB>>();
    cloud->reserve(input.size());
    for (const auto& point : input) {
        pcl::PointXYZRGB p;
        p.x = point.x; p.y = point.y; p.z = point.z;
        p.r = static_cast<std::uint8_t>(std::clamp(std::lround(point.r), 0L, 255L));
        p.g = static_cast<std::uint8_t>(std::clamp(std::lround(point.g), 0L, 255L));
        p.b = static_cast<std::uint8_t>(std::clamp(std::lround(point.b), 0L, 255L));
        cloud->push_back(p);
    }
    pcl::StatisticalOutlierRemoval<pcl::PointXYZRGB> filter;
    filter.setInputCloud(cloud);
    filter.setMeanK(std::max(2, meanK));
    filter.setStddevMulThresh(stdRatio);
    auto resultCloud = std::make_shared<pcl::PointCloud<pcl::PointXYZRGB>>();
    filter.filter(*resultCloud);
    std::vector<WeightedPoint> output;
    output.reserve(resultCloud->size());
    for (const auto& p : *resultCloud) output.push_back({p.x, p.y, p.z, static_cast<float>(p.r),
                                                          static_cast<float>(p.g), static_cast<float>(p.b), 1});
    return output;
}

// Large maps cannot safely be passed to one PCL StatisticalOutlierRemoval
// instance: the search tree and temporary clouds duplicate many millions of
// points.  Partition the world into tiles and add a spatial halo so points at
// tile boundaries still see their nearest neighbours.  setIndices() makes
// PCL query/filter only the core tile while searching all halo points.
std::vector<WeightedPoint> denoiseRgbChunked(const std::vector<WeightedPoint>& input,
                                             double stdRatio,
                                             std::size_t fullCloudLimit,
                                             double tileSize,
                                             double halo,
                                             int meanK) {
    if (input.empty()) return {};
    if (fullCloudLimit != 0 && input.size() <= fullCloudLimit) {
        return denoiseRgb(input, stdRatio, meanK);
    }
    if (!std::isfinite(tileSize) || tileSize <= 0.0 || !std::isfinite(halo) || halo < 0.0 || meanK < 1) {
        throw std::runtime_error("invalid automatic denoise tile parameters");
    }

    std::unordered_map<VoxelKey, std::vector<std::size_t>, VoxelHash> tiles;
    tiles.reserve(std::max<std::size_t>(64, input.size() / 256));
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto& point = input[i];
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) continue;
        const VoxelKey key{
            static_cast<std::int64_t>(std::floor(static_cast<double>(point.x) / tileSize)),
            static_cast<std::int64_t>(std::floor(static_cast<double>(point.y) / tileSize)),
            static_cast<std::int64_t>(std::floor(static_cast<double>(point.z) / tileSize))};
        tiles[key].push_back(i);
    }

    std::vector<WeightedPoint> output;
    output.reserve(input.size());
    const int tileReach = std::max(1, static_cast<int>(std::ceil(halo / tileSize)));
    for (const auto& [key, coreIds] : tiles) {
        const double minX = static_cast<double>(key.x) * tileSize;
        const double minY = static_cast<double>(key.y) * tileSize;
        const double minZ = static_cast<double>(key.z) * tileSize;
        const double maxX = minX + tileSize;
        const double maxY = minY + tileSize;
        const double maxZ = minZ + tileSize;
        auto cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZRGB>>();
        auto coreIndices = pcl::IndicesPtr(new pcl::Indices());
        cloud->reserve(coreIds.size() * 2);
        coreIndices->reserve(coreIds.size());
        for (int dz = -tileReach; dz <= tileReach; ++dz) {
            for (int dy = -tileReach; dy <= tileReach; ++dy) {
                for (int dx = -tileReach; dx <= tileReach; ++dx) {
                    const VoxelKey neighbour{key.x + dx, key.y + dy, key.z + dz};
                    const auto it = tiles.find(neighbour);
                    if (it == tiles.end()) continue;
                    for (const std::size_t sourceIndex : it->second) {
                        const auto& point = input[sourceIndex];
                        const bool inCore = point.x >= minX && point.x < maxX &&
                                            point.y >= minY && point.y < maxY &&
                                            point.z >= minZ && point.z < maxZ;
                        const bool inHalo = point.x >= minX - halo && point.x < maxX + halo &&
                                            point.y >= minY - halo && point.y < maxY + halo &&
                                            point.z >= minZ - halo && point.z < maxZ + halo;
                        if (!inHalo) continue;
                        pcl::PointXYZRGB pclPoint;
                        pclPoint.x = point.x;
                        pclPoint.y = point.y;
                        pclPoint.z = point.z;
                        pclPoint.r = static_cast<std::uint8_t>(std::clamp(std::lround(point.r), 0L, 255L));
                        pclPoint.g = static_cast<std::uint8_t>(std::clamp(std::lround(point.g), 0L, 255L));
                        pclPoint.b = static_cast<std::uint8_t>(std::clamp(std::lround(point.b), 0L, 255L));
                        const int localIndex = static_cast<int>(cloud->size());
                        cloud->push_back(pclPoint);
                        if (inCore) coreIndices->push_back(localIndex);
                    }
                }
            }
        }

        // Tiny/sparse tiles do not provide reliable statistics. Keep them;
        // deleting them would damage thin pipes and distant surfaces.
        const int effectiveK = std::min<int>(meanK, static_cast<int>(cloud->size()) - 1);
        if (coreIndices->size() < 32 || effectiveK < 2) {
            for (const std::size_t sourceIndex : coreIds) output.push_back(input[sourceIndex]);
            continue;
        }
        pcl::StatisticalOutlierRemoval<pcl::PointXYZRGB> filter;
        filter.setInputCloud(cloud);
        filter.setIndices(coreIndices);
        filter.setMeanK(effectiveK);
        filter.setStddevMulThresh(stdRatio);
        auto filtered = std::make_shared<pcl::PointCloud<pcl::PointXYZRGB>>();
        filter.filter(*filtered);
        for (const auto& point : *filtered) {
            output.push_back({point.x, point.y, point.z, static_cast<float>(point.r),
                              static_cast<float>(point.g), static_cast<float>(point.b), 1});
        }
    }
    if (output.empty() && !input.empty()) return input;
    return output;
}

std::vector<WeightedPoint> removeIsolatedPoints(const std::vector<WeightedPoint>& input,
                                                double radius, int minNeighbors) {
    if (input.empty() || radius <= 0.0 || minNeighbors <= 0) return input;
    auto cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZRGB>>();
    cloud->reserve(input.size());
    for (const auto& point : input) {
        pcl::PointXYZRGB p;
        p.x = point.x; p.y = point.y; p.z = point.z;
        p.r = static_cast<std::uint8_t>(std::clamp(std::lround(point.r), 0L, 255L));
        p.g = static_cast<std::uint8_t>(std::clamp(std::lround(point.g), 0L, 255L));
        p.b = static_cast<std::uint8_t>(std::clamp(std::lround(point.b), 0L, 255L));
        cloud->push_back(p);
    }
    pcl::RadiusOutlierRemoval<pcl::PointXYZRGB> filter;
    filter.setInputCloud(cloud);
    filter.setRadiusSearch(radius);
    filter.setMinNeighborsInRadius(minNeighbors);
    auto filtered = std::make_shared<pcl::PointCloud<pcl::PointXYZRGB>>();
    filter.filter(*filtered);
    std::vector<WeightedPoint> output;
    output.reserve(filtered->size());
    for (const auto& p : *filtered) {
        output.push_back({p.x, p.y, p.z, static_cast<float>(p.r), static_cast<float>(p.g),
                          static_cast<float>(p.b), 1});
    }
    return output;
}

// Keep dense geometric edges and thin structures, but reject points that sit
// well outside an otherwise locally planar surface. Radius/SOR filters alone
// cannot remove this class of edge noise because the noise points still have
// plenty of neighbours. The query cloud includes the tile halo; only core
// indices are eligible for removal.
pcl::Indices edgeAwarePlaneIndices(const pcl::PointCloud<pcl::PointXYZ>& cloud,
                                   const pcl::Indices& candidates,
                                   int requestedK, double maxResidual,
                                   double planarityRatio,
                                   std::size_t& removed) {
    removed = 0;
    if (cloud.size() < 8 || candidates.size() < 32 || requestedK < 6 ||
        !std::isfinite(maxResidual) || maxResidual <= 0.0 ||
        !std::isfinite(planarityRatio) || planarityRatio <= 0.0) {
        return candidates;
    }
    pcl::KdTreeFLANN<pcl::PointXYZ> tree;
    tree.setInputCloud(cloud.makeShared());
    const int k = std::min<int>(requestedK, static_cast<int>(cloud.size()) - 1);
    std::vector<int> neighbours(static_cast<std::size_t>(k + 1));
    std::vector<float> distances(static_cast<std::size_t>(k + 1));
    pcl::Indices kept;
    kept.reserve(candidates.size());
    for (const int candidate : candidates) {
        if (candidate < 0 || static_cast<std::size_t>(candidate) >= cloud.size()) continue;
        const auto& point = cloud[static_cast<std::size_t>(candidate)];
        const int found = tree.nearestKSearch(point, k + 1, neighbours, distances);
        if (found < 7) {
            kept.push_back(candidate);
            continue;
        }

        Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
        int used = 0;
        for (int i = 0; i < found; ++i) {
            const int index = neighbours[static_cast<std::size_t>(i)];
            if (index == candidate || index < 0 || static_cast<std::size_t>(index) >= cloud.size()) continue;
            const auto& neighbour = cloud[static_cast<std::size_t>(index)];
            centroid += Eigen::Vector3d(neighbour.x, neighbour.y, neighbour.z);
            ++used;
        }
        if (used < 6) {
            kept.push_back(candidate);
            continue;
        }
        centroid /= static_cast<double>(used);
        Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
        for (int i = 0; i < found; ++i) {
            const int index = neighbours[static_cast<std::size_t>(i)];
            if (index == candidate || index < 0 || static_cast<std::size_t>(index) >= cloud.size()) continue;
            const auto& neighbour = cloud[static_cast<std::size_t>(index)];
            const Eigen::Vector3d delta = Eigen::Vector3d(neighbour.x, neighbour.y, neighbour.z) - centroid;
            covariance.noalias() += delta * delta.transpose();
        }
        covariance /= static_cast<double>(used);
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
        if (solver.info() != Eigen::Success) {
            kept.push_back(candidate);
            continue;
        }
        const Eigen::Vector3d eigenvalues = solver.eigenvalues();
        const double total = eigenvalues.sum();
        if (!std::isfinite(total) || total <= 1e-10) {
            kept.push_back(candidate);
            continue;
        }
        // At a real geometric edge the neighbourhood is not planar. Such
        // points are retained when their own surface has close support.
        const double localPlanarity = eigenvalues[0] / total;
        if (!std::isfinite(localPlanarity) || localPlanarity > planarityRatio) {
            // A mixed neighbourhood is common between parallel pipes. Test
            // only the compact nearest patch, and remove a point only when
            // that patch clearly describes another surface and the query has
            // no nearby support of its own.
            constexpr double kOwnSupport2 = 0.012 * 0.012;
            constexpr double kCompactPatch2 = 0.04 * 0.04;
            int closeSupport = 0;
            Eigen::Vector3d compactMean = Eigen::Vector3d::Zero();
            int compactCount = 0;
            double farthest2 = 0.0;
            for (int i = 0; i < found && compactCount < 8; ++i) {
                const int index = neighbours[static_cast<std::size_t>(i)];
                if (index == candidate || index < 0 ||
                    static_cast<std::size_t>(index) >= cloud.size()) continue;
                const double distance2 = distances[static_cast<std::size_t>(i)];
                if (distance2 <= kOwnSupport2) ++closeSupport;
                const auto& neighbour = cloud[static_cast<std::size_t>(index)];
                compactMean += Eigen::Vector3d(neighbour.x, neighbour.y, neighbour.z);
                farthest2 = distance2;
                ++compactCount;
            }
            if (closeSupport < 3 && compactCount == 8 && farthest2 <= kCompactPatch2) {
                compactMean /= static_cast<double>(compactCount);
                Eigen::Matrix3d compactCovariance = Eigen::Matrix3d::Zero();
                for (int i = 0, compactUsed = 0; i < found && compactUsed < 8; ++i) {
                    const int index = neighbours[static_cast<std::size_t>(i)];
                    if (index == candidate || index < 0 ||
                        static_cast<std::size_t>(index) >= cloud.size()) continue;
                    const auto& neighbour = cloud[static_cast<std::size_t>(index)];
                    const Eigen::Vector3d delta =
                        Eigen::Vector3d(neighbour.x, neighbour.y, neighbour.z) - compactMean;
                    compactCovariance.noalias() += delta * delta.transpose();
                    ++compactUsed;
                }
                const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> compactSolver(
                    compactCovariance / static_cast<double>(compactCount));
                if (compactSolver.info() == Eigen::Success) {
                    const Eigen::Vector3d compactValues = compactSolver.eigenvalues();
                    const double compactTotal = compactValues.sum();
                    if (compactTotal > 1e-10 &&
                        compactValues[0] / compactTotal < 0.04 &&
                        compactValues[2] > 0.008 * 0.008) {
                        const Eigen::Vector3d query(point.x, point.y, point.z);
                        const double compactResidual = std::abs(
                            compactSolver.eigenvectors().col(0).dot(query - compactMean));
                        if (compactResidual > maxResidual) {
                            ++removed;
                            continue;
                        }
                    }
                }
            }
            kept.push_back(candidate);
            continue;
        }
        const Eigen::Vector3d normal = solver.eigenvectors().col(0);
        const Eigen::Vector3d query(point.x, point.y, point.z);
        const double residual = std::abs(normal.dot(query - centroid));
        if (!std::isfinite(residual) || residual <= maxResidual) {
            kept.push_back(candidate);
            continue;
        }
        ++removed;
    }

    // A wrong normal estimate in a sparse tile must never erase most of a
    // surface. Fall back to the original candidates if the gate is too broad.
    if (removed > candidates.size() / 3) {
        removed = 0;
        return candidates;
    }
    return kept;
}

std::vector<Vec3f> estimateOutputNormals(const std::vector<WeightedPoint>& points,
                                         float radius) {
    std::vector<Vec3f> normals(points.size(), Vec3f(0.0f, 0.0f, 0.0f));
    if (points.size() < 3 || !std::isfinite(radius) || radius <= 0.0f) return normals;

    auto cloud = std::make_shared<Cloud>();
    cloud->reserve(points.size());
    for (const auto& point : points) cloud->push_back({point.x, point.y, point.z});

    pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> estimator;
    estimator.setInputCloud(cloud);
    estimator.setSearchMethod(std::make_shared<pcl::search::KdTree<pcl::PointXYZ>>());
    estimator.setRadiusSearch(std::max(0.02f, radius));
    // A fixed viewpoint gives deterministic signs for each streamed tile. A
    // downstream Poisson/MST pass may still reorient normals globally.
    estimator.setViewPoint(0.0f, 0.0f, 0.0f);
    auto estimated = std::make_shared<pcl::PointCloud<pcl::Normal>>();
    estimator.compute(*estimated);
    if (estimated->size() != points.size()) return normals;
    for (std::size_t i = 0; i < estimated->size(); ++i) {
        const auto& normal = (*estimated)[i];
        const Vec3f value(normal.normal_x, normal.normal_y, normal.normal_z);
        if (value.allFinite() && value.squaredNorm() > 1e-8f) {
            normals[i] = value.normalized();
        }
    }
    return normals;
}

void writePly(const fs::path& path, const std::vector<WeightedPoint>& points, bool colors,
              bool includeNormals = false, float normalRadius = 0.08f) {
    const auto normals = includeNormals ? estimateOutputNormals(points, normalRadius)
                                        : std::vector<Vec3f>{};
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out << "ply\nformat binary_little_endian 1.0\n";
    out << "element vertex " << points.size() << "\n";
    out << "property float x\nproperty float y\nproperty float z\n";
    if (colors) out << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
    if (includeNormals) {
        out << "property float nx\nproperty float ny\nproperty float nz\n";
    }
    out << "end_header\n";
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& point = points[i];
        out.write(reinterpret_cast<const char*>(&point.x), sizeof(float));
        out.write(reinterpret_cast<const char*>(&point.y), sizeof(float));
        out.write(reinterpret_cast<const char*>(&point.z), sizeof(float));
        if (colors) {
            const std::uint8_t rgb[3] = {
                static_cast<std::uint8_t>(std::clamp(std::lround(point.r), 0L, 255L)),
                static_cast<std::uint8_t>(std::clamp(std::lround(point.g), 0L, 255L)),
                static_cast<std::uint8_t>(std::clamp(std::lround(point.b), 0L, 255L))};
            out.write(reinterpret_cast<const char*>(rgb), 3);
        }
        if (includeNormals) {
            const Vec3f normal = i < normals.size() ? normals[i] : Vec3f::Zero();
            out.write(reinterpret_cast<const char*>(normal.data()), 3 * sizeof(float));
        }
    }
    out.flush();
    if (!out) throw std::runtime_error("write failed for " + path.string());
}

void writePlyAtomic(const fs::path& path, const std::vector<WeightedPoint>& points, bool colors,
                    bool includeNormals = false, float normalRadius = 0.08f) {
    const fs::path temporary = path.string() + ".tmp";
    writePly(temporary, points, colors, includeNormals, normalRadius);
    std::error_code ec;
    const auto size = fs::file_size(temporary, ec);
    if (ec || size < 64) {
        fs::remove(temporary, ec);
        throw std::runtime_error("temporary PLY is incomplete: " + temporary.string());
    }
    const fs::path backup = path.string() + ".previous";
    fs::remove(backup, ec);
    ec.clear();
    if (fs::exists(path)) {
        fs::rename(path, backup, ec);
        if (ec) {
            fs::remove(temporary, ec);
            throw std::runtime_error("cannot stage existing PLY " + path.string() + ": " + ec.message());
        }
    }
    ec.clear();
    fs::rename(temporary, path, ec);
    if (ec) {
        fs::remove(temporary, ec);
        std::error_code restoreError;
        if (fs::exists(backup)) fs::rename(backup, path, restoreError);
        throw std::runtime_error("cannot publish PLY " + path.string() + ": " + ec.message());
    }
    fs::remove(backup, ec);
}

struct StreamingProductStats {
    std::uint64_t beforeIsolation{};
    std::uint64_t afterSupport{};
    std::uint64_t supportRemoved{};
    std::uint64_t afterIsolation{};
    std::uint64_t afterEdgePlane{};
    std::uint64_t edgePlaneRemoved{};
    std::uint64_t afterDenoise{};
    std::uint64_t afterSurface{};
    offline_surface::Stats surface;
    offline_intensity::Range intensityRange;
    bool surfaceApplied{};
    bool isolationApplied{};
    bool supportApplied{};
    bool edgePlaneApplied{};
    bool denoiseApplied{};
    std::size_t tileCount{};
    std::unordered_map<std::uint32_t, std::uint64_t> sourceImagePoints;
    std::uint64_t mapReprojectionUnseen{};
    std::uint64_t mapReprojectionOccludedTests{};
    std::uint64_t mapReprojectionCandidates{};
    std::size_t rgbValidCameras{};
    std::size_t rgbSelectedCameras{};
    std::size_t rgbAddedCameras{};
    std::size_t rgbRefinementWindows{};
    std::size_t rgbRefinementAccepted{};
    std::size_t rgbRefinedCameras{};
    std::size_t rgbGeometryWindows{},rgbGeometryAccepted{},rgbGeometryCameras{};
};

void writePlyChunksAtomic(const fs::path& path,
                          const std::vector<DiskVoxelFusion::SpatialChunk>& chunks,
                          std::uint64_t pointCount, bool includeNormals = false,
                          float normalRadius = 0.08f,
                          const offline_segment::Model* segmentColors = nullptr,
                          const Options* lidarOptions = nullptr,
                          offline_intensity::Range* appliedIntensity = nullptr) {
    offline_intensity::Range displayRange;
    if(lidarOptions) {
        displayRange.low=lidarOptions->intensityLow;displayRange.high=lidarOptions->intensityHigh;
        if(lidarOptions->lidarColorMode=="reflectivity") {
            offline_intensity::Histogram histogram;
            for(const auto& chunk:chunks)
                for(const auto& p:DiskVoxelFusion::readChunk(chunk.path))histogram.add(p.intensity);
            const auto measured=histogram.range();
            displayRange.valid=measured.valid;displayRange.invalid=measured.invalid;
            if(lidarOptions->intensityAuto)displayRange=measured;
            if(lidarOptions->intensityAuto) {
            std::cout<<"LiDAR intensity global P02-P98 display range: "<<displayRange.low<<".."<<displayRange.high
                     <<" (raw scalar unchanged)\n";
            }
            lidarOptions->previewIntensityLow=displayRange.low;
            lidarOptions->previewIntensityHigh=displayRange.high;
            lidarOptions->previewIntensityLocked=true;
        }
    }
    if(appliedIntensity)*appliedIntensity=displayRange;
    const fs::path temporary = path.string() + ".tmp";
    std::ofstream out(temporary, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + temporary.string());
    out << "ply\nformat binary_little_endian 1.0\n";
    out << "element vertex " << pointCount << "\n";
    out << "property float x\nproperty float y\nproperty float z\n";
    out << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
    if (lidarOptions) out << "property float scalar_Intensity\n";
    if (includeNormals) {
        out << "property float nx\nproperty float ny\nproperty float nz\n";
    }
    out << "end_header\n";
    std::uint64_t written = 0;
    for (const auto& chunk : chunks) {
        const auto points = DiskVoxelFusion::readChunk(chunk.path);
        const auto normals = includeNormals ? estimateOutputNormals(points, normalRadius)
                                            : std::vector<Vec3f>{};
        if (points.size() != chunk.count) {
            throw std::runtime_error("filtered chunk count changed: " + chunk.path.string());
        }
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto& point = points[i];
            out.write(reinterpret_cast<const char*>(&point.x), sizeof(float));
            out.write(reinterpret_cast<const char*>(&point.y), sizeof(float));
            out.write(reinterpret_cast<const char*>(&point.z), sizeof(float));
            const auto color = lidarOptions && lidarOptions->lidarColorMode == "reflectivity"
                ? offline_intensity::color(point.intensity,displayRange.low,
                                           displayRange.high,lidarOptions->intensityGray)
                : segmentColors ? segmentColors->color(point.x, point.y, point.z)
                                             : std::array<float,3>{point.r, point.g, point.b};
            const std::uint8_t rgb[3] = {
                static_cast<std::uint8_t>(std::clamp(std::lround(color[0]), 0L, 255L)),
                static_cast<std::uint8_t>(std::clamp(std::lround(color[1]), 0L, 255L)),
                static_cast<std::uint8_t>(std::clamp(std::lround(color[2]), 0L, 255L))};
            out.write(reinterpret_cast<const char*>(rgb), 3);
            if (lidarOptions) out.write(reinterpret_cast<const char*>(&point.intensity),sizeof(float));
            if (includeNormals) {
                const Vec3f normal = i < normals.size() ? normals[i] : Vec3f::Zero();
                out.write(reinterpret_cast<const char*>(normal.data()), 3 * sizeof(float));
            }
        }
        written += static_cast<std::uint64_t>(points.size());
    }
    out.flush();
    out.close();
    if (!out || written != pointCount) {
        std::error_code removeError;
        fs::remove(temporary, removeError);
        throw std::runtime_error("streamed PLY is incomplete: " + temporary.string());
    }

    std::error_code ec;
    const auto size = fs::file_size(temporary, ec);
    if (ec || size < 64) {
        fs::remove(temporary, ec);
        throw std::runtime_error("temporary PLY is incomplete: " + temporary.string());
    }
    const fs::path backup = path.string() + ".previous";
    fs::remove(backup, ec);
    ec.clear();
    if (fs::exists(path)) {
        fs::rename(path, backup, ec);
        if (ec) {
            fs::remove(temporary, ec);
            throw std::runtime_error("cannot stage existing PLY " + path.string() + ": " + ec.message());
        }
    }
    ec.clear();
    fs::rename(temporary, path, ec);
    if (ec) {
        fs::remove(temporary, ec);
        std::error_code restoreError;
        if (fs::exists(backup)) fs::rename(backup, path, restoreError);
        throw std::runtime_error("cannot publish PLY " + path.string() + ": " + ec.message());
    }
    fs::remove(backup, ec);
}

StreamingProductStats finalizeProductStreaming(DiskVoxelFusion& fusion,
                                               const char* name,
                                               const fs::path& output,
                                               const fs::path& scratch,
                                               const Options& options,
                                               bool cleanupFusion = true,
                                               std::vector<DiskVoxelFusion::SpatialChunk>* retainedTiles = nullptr) {
    auto tiles = fusion.finalizeSpatial(options.denoiseTileSize);
    StreamingProductStats stats;
    stats.tileCount = tiles.size();
    for (const auto& tile : tiles) stats.beforeIsolation += tile.count;

    std::unordered_map<VoxelKey, const DiskVoxelFusion::SpatialChunk*, VoxelHash> byKey;
    byKey.reserve(tiles.size());
    for (const auto& tile : tiles) byKey.emplace(tile.key, &tile);

    const bool isLidar = name == std::string("lidar");
    const double isolationRadius = isLidar ? options.lidarIsolationRadius : options.isolationRadius;
    const int isolationMinNeighbors = isLidar ? options.lidarIsolationMinNeighbors : options.isolationMinNeighbors;
    const double denoiseStd = isLidar ? options.lidarDenoiseStd : options.denoiseStd;
    const int denoiseMeanK = isLidar ? options.lidarDenoiseMeanK : options.denoiseMeanK;
    const bool useIsolation = isolationRadius > 0.0 && isolationMinNeighbors > 0;
    const bool useSupport = isLidar && options.multiViewSupportFilter &&
                            options.lidarMinFrameSupport > 0 &&
                            options.supportRadius > 0.0 &&
                            options.supportMinNeighbors > 0;
    // Edge-aware filtering is for the pure LiDAR geometry product only. RGB
    // remains governed by its original projection/colour filtering path.
    const bool useEdgePlane = isLidar &&
                              options.edgePlaneDenoise && options.edgePlaneK >= 6 &&
                              options.edgePlaneResidual > 0.0 &&
                              options.edgePlanarityRatio > 0.0;
    const bool useDenoise = denoiseStd > 0.0 && denoiseMeanK >= 2;
    const bool useSurface = isLidar ? options.surfaceFusion : options.rgbSurfaceFusion;
    stats.surfaceApplied = useSurface && !tiles.empty();
    stats.isolationApplied = useIsolation && !tiles.empty();
    stats.supportApplied = useSupport && !tiles.empty();
    stats.edgePlaneApplied = useEdgePlane && !tiles.empty();
    stats.denoiseApplied = useDenoise && !tiles.empty();
    const double halo = std::max({useIsolation ? isolationRadius : 0.0,
                                  useSupport ? options.supportRadius : 0.0,
                                  useDenoise ? options.denoiseHalo : 0.0,
                                  useSurface ? (options.surface.reconstructSurface
                                      ? (options.surface.reconstructionMultiscale ? 3.3 : 2.2) * options.surface.reconstructionRadius
                                      : 2.0 * options.surface.radius + 2.0 * options.surface.modelVoxel) : 0.0});
    const int tileReach = halo > 0.0
        ? std::max(1, static_cast<int>(std::ceil(halo / options.denoiseTileSize)))
        : 0;

    std::vector<DiskVoxelFusion::SpatialChunk> filteredTiles;
    filteredTiles.reserve(tiles.size());
    for (std::size_t tileId = 0; tileId < tiles.size(); ++tileId) {
        const auto& tile = tiles[tileId];
        auto sourcePoints = DiskVoxelFusion::readChunk(tile.path);
        const std::size_t coreCount = sourcePoints.size();
        const double minX = static_cast<double>(tile.key.x) * options.denoiseTileSize;
        const double minY = static_cast<double>(tile.key.y) * options.denoiseTileSize;
        const double minZ = static_cast<double>(tile.key.z) * options.denoiseTileSize;
        const double maxX = minX + options.denoiseTileSize;
        const double maxY = minY + options.denoiseTileSize;
        const double maxZ = minZ + options.denoiseTileSize;

        if (halo > 0.0) {
            for (int dz = -tileReach; dz <= tileReach; ++dz) {
                for (int dy = -tileReach; dy <= tileReach; ++dy) {
                    for (int dx = -tileReach; dx <= tileReach; ++dx) {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        const VoxelKey neighbour{tile.key.x + dx, tile.key.y + dy, tile.key.z + dz};
                        const auto found = byKey.find(neighbour);
                        if (found == byKey.end()) continue;
                        const auto adjacent = DiskVoxelFusion::readChunk(found->second->path);
                        for (const auto& point : adjacent) {
                            if (point.x < minX - halo || point.x >= maxX + halo ||
                                point.y < minY - halo || point.y >= maxY + halo ||
                                point.z < minZ - halo || point.z >= maxZ + halo) continue;
                            sourcePoints.push_back(point);
                        }
                    }
                }
            }
        }

        auto cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
        cloud->reserve(sourcePoints.size());
        for (const auto& point : sourcePoints) cloud->push_back(pcl::PointXYZ(point.x, point.y, point.z));
        auto candidates = pcl::IndicesPtr(new pcl::Indices());
        candidates->reserve(coreCount);
        for (std::size_t i = 0; i < coreCount; ++i) candidates->push_back(static_cast<int>(i));

        // Low-support points can be valid pipe backsides, flanges, or
        // occluded edges. Remove them only when they also lack a compact
        // geometric neighbourhood of their own.
        if (useSupport && cloud->size() > 1 && !candidates->empty()) {
            pcl::KdTreeFLANN<pcl::PointXYZ> supportTree;
            supportTree.setInputCloud(cloud);
            std::vector<int> neighbours;
            std::vector<float> distances;
            pcl::Indices kept;
            kept.reserve(candidates->size());
            for (const int index : *candidates) {
                if (index < 0 || static_cast<std::size_t>(index) >= coreCount) continue;
                const auto& point = sourcePoints[static_cast<std::size_t>(index)];
                if (point.count >= options.lidarMinFrameSupport) {
                    kept.push_back(index);
                    continue;
                }
                neighbours.clear();
                distances.clear();
                supportTree.radiusSearch((*cloud)[static_cast<std::size_t>(index)],
                                         options.supportRadius, neighbours, distances);
                int nearby = 0;
                for (const int neighbour : neighbours) {
                    if (neighbour != index) ++nearby;
                }
                if (nearby >= options.supportMinNeighbors) kept.push_back(index);
            }
            stats.supportRemoved += static_cast<std::uint64_t>(candidates->size() - kept.size());
            candidates = pcl::IndicesPtr(new pcl::Indices(std::move(kept)));
        }
        stats.afterSupport += static_cast<std::uint64_t>(candidates->size());

        if (useIsolation && cloud->size() > 1 && !candidates->empty()) {
            pcl::RadiusOutlierRemoval<pcl::PointXYZ> filter;
            filter.setInputCloud(cloud);
            filter.setIndices(candidates);
            filter.setRadiusSearch(isolationRadius);
            filter.setMinNeighborsInRadius(isolationMinNeighbors);
            pcl::Indices kept;
            filter.filter(kept);
            candidates = pcl::IndicesPtr(new pcl::Indices(std::move(kept)));
        }
        stats.afterIsolation += static_cast<std::uint64_t>(candidates->size());

        if (useEdgePlane && candidates->size() >= 32) {
            std::size_t removed = 0;
            auto edgeKept = edgeAwarePlaneIndices(*cloud, *candidates,
                                                  options.edgePlaneK,
                                                  options.edgePlaneResidual,
                                                  options.edgePlanarityRatio,
                                                  removed);
            candidates = pcl::IndicesPtr(new pcl::Indices(std::move(edgeKept)));
            stats.edgePlaneRemoved += static_cast<std::uint64_t>(removed);
        }
        stats.afterEdgePlane += static_cast<std::uint64_t>(candidates->size());

        if (useDenoise && candidates->size() >= 32 &&
            cloud->size() > static_cast<std::size_t>(denoiseMeanK)) {
            pcl::StatisticalOutlierRemoval<pcl::PointXYZ> filter;
            filter.setInputCloud(cloud);
            filter.setIndices(candidates);
            filter.setMeanK(std::min<int>(denoiseMeanK,
                                          static_cast<int>(cloud->size()) - 1));
            filter.setStddevMulThresh(denoiseStd);
            pcl::Indices kept;
            filter.filter(kept);
            candidates = pcl::IndicesPtr(new pcl::Indices(std::move(kept)));
        }

        std::vector<WeightedPoint> filtered;
        filtered.reserve(candidates->size());
        for (const int index : *candidates) {
            if (index >= 0 && static_cast<std::size_t>(index) < coreCount) {
                filtered.push_back(sourcePoints[static_cast<std::size_t>(index)]);
            }
        }
        stats.afterDenoise += static_cast<std::uint64_t>(filtered.size());
        if (!useSurface) stats.afterSurface += static_cast<std::uint64_t>(filtered.size());
        if (!isLidar) for (const auto& point : filtered) {
            if (point.sourceImage) ++stats.sourceImagePoints[point.sourceImage];
        }
        const fs::path filteredPath = scratch /
            (std::string(name) + (useSurface ? "_denoised_" : "_filtered_") + std::to_string(tileId) + ".vxf");
        DiskVoxelFusion::writeStandaloneChunk(filteredPath, filtered);
        filteredTiles.push_back({tile.key, filteredPath,
                                 static_cast<std::uint64_t>(filtered.size())});
        if (tileId == 0 || (tileId + 1) % 25 == 0 || tileId + 1 == tiles.size()) {
            std::cout << name << " filter tile " << tileId + 1 << "/" << tiles.size() << '\n';
        }
    }

    if (useSurface) {
        // Finish rejection on all tiles before fitting. Core and halo must
        // use the same accepted set, including across partition boundaries.
        const auto denoisedTiles = std::move(filteredTiles);
        if(isLidar && !options.surfaceAuditDir.empty()) {
            fs::create_directories(options.surfaceAuditDir);
            for(std::size_t i=0;i<denoisedTiles.size();++i)
                fs::copy_file(denoisedTiles[i].path,options.surfaceAuditDir/("accepted_"+std::to_string(i)+".vxf"));
        }
        filteredTiles.clear(); filteredTiles.reserve(denoisedTiles.size());
        std::unordered_map<VoxelKey, const DiskVoxelFusion::SpatialChunk*, VoxelHash> denoisedByKey;
        for (const auto& tile : denoisedTiles) denoisedByKey.emplace(tile.key, &tile);
        for (std::size_t tileId = 0; tileId < denoisedTiles.size(); ++tileId) {
            const auto& tile = denoisedTiles[tileId];
            auto support = DiskVoxelFusion::readChunk(tile.path);
            std::vector<int> core;
            core.reserve(support.size());
            for (std::size_t i = 0; i < support.size(); ++i) core.push_back(static_cast<int>(i));
            const Vec3d minimum(tile.key.x * options.denoiseTileSize,
                               tile.key.y * options.denoiseTileSize,
                               tile.key.z * options.denoiseTileSize);
            const Vec3d maximum = minimum + Vec3d::Constant(options.denoiseTileSize);
            for (int dz = -tileReach; dz <= tileReach; ++dz)
                for (int dy = -tileReach; dy <= tileReach; ++dy)
                    for (int dx = -tileReach; dx <= tileReach; ++dx) {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        const auto found = denoisedByKey.find({tile.key.x + dx, tile.key.y + dy, tile.key.z + dz});
                        if (found == denoisedByKey.end()) continue;
                        for (const auto& point : DiskVoxelFusion::readChunk(found->second->path)) {
                            const Vec3d p(point.x, point.y, point.z);
                            if ((p.array() < (minimum.array() - halo)).any() ||
                                (p.array() >= (maximum.array() + halo)).any()) continue;
                            support.push_back(point);
                        }
                    }
            offline_surface::Stats surfaceStats;
            auto surfaceConfig = options.surface;
            if (!isLidar) surfaceConfig.cleanup = false;
            auto filtered = support.empty() || core.empty() ? std::vector<WeightedPoint>{} :
                offline_surface::fuse(support, core, surfaceConfig, surfaceStats);
            stats.surface.add(surfaceStats);
            filtered = reduceVoxels(filtered, isLidar ? options.lidarMapVoxel : options.mapVoxel,
                                    !isLidar && options.rgbBestColor);
            stats.afterSurface += static_cast<std::uint64_t>(filtered.size());
            const fs::path filteredPath = scratch /
                (std::string(name) + "_filtered_" + std::to_string(tileId) + ".vxf");
            DiskVoxelFusion::writeStandaloneChunk(filteredPath, filtered);
            filteredTiles.push_back({tile.key, filteredPath, static_cast<std::uint64_t>(filtered.size())});
            if (tileId == 0 || (tileId + 1) % 25 == 0 || tileId + 1 == denoisedTiles.size())
                std::cout << name << " accepted-support surface tile " << tileId + 1 << '/' << denoisedTiles.size() << '\n';
        }
        std::error_code removeError;
        for (const auto& tile : denoisedTiles) fs::remove(tile.path, removeError);
        if (!isLidar) {
            stats.sourceImagePoints.clear();
            for (const auto& tile : filteredTiles)
                for (const auto& point : DiskVoxelFusion::readChunk(tile.path))
                    if (point.sourceImage) ++stats.sourceImagePoints[point.sourceImage];
        }
    }

    std::unique_ptr<offline_segment::Model> segmentColors;
    if (isLidar && (options.lidarColorMode == "edges" || options.lidarColorMode == "segments")) {
        segmentColors = std::make_unique<offline_segment::Model>();
        for (const auto& tile : filteredTiles) {
            for (const auto& p : DiskVoxelFusion::readChunk(tile.path)) segmentColors->add(p.x,p.y,p.z);
        }
        segmentColors->finish();
        const auto& s = segmentColors->stats();
        std::cout << "LiDAR geometric colour: " << s.regions << " surface regions, "
                  << s.modelCells << " model cells at " << s.effectiveVoxel << " m; geometry unchanged\n";
    }
    writePlyChunksAtomic(output, filteredTiles, stats.afterSurface,
                         options.exportNormals, options.normalRadius, segmentColors.get(),isLidar?&options:nullptr,
                         isLidar?&stats.intensityRange:nullptr);
    std::error_code ec;
    if (retainedTiles) *retainedTiles = filteredTiles;
    else for (const auto& tile : filteredTiles) fs::remove(tile.path, ec);
    if (cleanupFusion && !retainedTiles) fusion.cleanup();
    if (stats.supportApplied) {
        std::cout << name << " multi-view support removed " << stats.supportRemoved
                  << " points (" << options.lidarMinFrameSupport
                  << "+ frame observations or " << options.supportMinNeighbors
                  << " neighbours within " << options.supportRadius << " m kept)\n";
    }
    std::cout << name << " streaming isolation removed "
              << (stats.beforeIsolation - stats.afterIsolation) << " / "
              << stats.beforeIsolation << " points";
    if (stats.edgePlaneApplied) std::cout << "; edge-plane removed "
                                          << stats.edgePlaneRemoved << " points";
    std::cout << "; statistical denoise removed "
              << (stats.afterEdgePlane - stats.afterDenoise) << " / "
              << stats.afterEdgePlane << " points across " << stats.tileCount << " tiles";
    std::cout << '\n';
    if (stats.surfaceApplied) {
        std::cout << name << " robust surface fusion: " << stats.surface.corrected
                  << " corrected, " << stats.surface.rejected << " rejected, "
                  << stats.surface.unchanged << " unchanged; output " << stats.afterSurface
                  << " points, mean correction "
                  << (stats.surface.corrected ? stats.surface.displacementSum /
                      static_cast<double>(stats.surface.corrected) : 0.0) << " m\n";
        if(options.surface.reconstructSurface)
            std::cout << name << " sheet reconstruction: " << stats.surface.reconstructionModels
                      << " local models, " << stats.surface.reconstructionAmbiguous
                      << " points retained by structure/ambiguity protection; no support "
                      << stats.surface.reconstructionNoSupport << ", normal conflict "
                      << stats.surface.reconstructionNormalConflict << ", depth conflict "
                      << stats.surface.reconstructionDepthConflict << ", separate structure "
                      << stats.surface.reconstructionProtected << '\n';
        if(options.surface.reconstructionDetails)
            std::cout << name << " small-scale reconstruction: " << stats.surface.detailModels
                      << " local models, " << stats.surface.detailCorrected << " points corrected\n";
        if(options.surface.reconstructionLayers)
            std::cout << name << " opposing-view layer reconstruction: " << stats.surface.layerModels
                      << " models, " << stats.surface.layerCorrected << " points corrected\n";
    }
    return stats;
}


bool replacePreviewFile(const fs::path& temporary, const fs::path& destination,
                        std::string& error) noexcept {
    try {
        std::error_code ec;
        const fs::path backup = destination.string() + ".previous";
        fs::remove(backup, ec);
        ec.clear();
        if (fs::exists(destination, ec) && !ec) {
            fs::rename(destination, backup, ec);
            if (ec) {
                error = "cannot stage " + destination.string() + ": " + ec.message();
                fs::remove(temporary, ec);
                return false;
            }
        }
        ec.clear();
        fs::rename(temporary, destination, ec);
        if (ec) {
            error = "cannot publish " + destination.string() + ": " + ec.message();
            fs::remove(temporary, ec);
            std::error_code restoreError;
            if (fs::exists(backup, restoreError)) fs::rename(backup, destination, restoreError);
            return false;
        }
        fs::remove(backup, ec);
        return true;
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
}

// All human-readable products use the same publish protocol as preview
// snapshots.  A process interruption must never turn a previously valid
// trajectory/quality/stats file into a zero-byte file that looks complete to
// the web UI or a downstream script.
// Reprojection runs after all surface coordinates are final. Visibility uses
// accumulated LiDAR geometry, including points which never had valid RGB.
struct MapRgbCamera {
    std::uint32_t sourceImage{};
    fs::path image;
    fs::path depth;
    Mat4f lidarFromWorld{Mat4f::Identity()};
    Vec3f position{Vec3f::Zero()};
    double sharpness{};
    double motionWeight{1.0};
    ImageQuality quality;
    double gain{1.0};
    double bias{};
    std::array<double, 3> colorGain{1.0, 1.0, 1.0};
    std::array<double, 3> colorBias{0.0, 0.0, 0.0};
    double vignette1{0.0};
    double vignette2{0.0};
};

inline double mapRgbVignetteScale(const MapRgbCamera& camera, const ImageProjection& p,
                                  const Calibration& calibration) {
    if (camera.vignette1 == 0.0 && camera.vignette2 == 0.0) return 1.0;
    const double du = p.u - calibration.cx;
    const double dv = p.v - calibration.cy;
    const double rmax2 = std::max(1.0, calibration.cx * calibration.cx + calibration.cy * calibration.cy);
    const double r2 = std::min(1.5, (du * du + dv * dv) / rmax2);
    return std::clamp(std::exp(camera.vignette1 * r2 + camera.vignette2 * r2 * r2), 0.78, 1.45);
}

double mapRgbViewScore(const MapRgbCamera& camera, const ImageProjection& p,
                       const Calibration& calibration, double alignment = 1.0) {
    const double edge = std::min({p.u, p.v, calibration.imageWidth - 1.0 - p.u,
                                  calibration.imageHeight - 1.0 - p.v});
    const double edgeWeight = (edge < 14.0)
        ? 0.004 * std::clamp(edge / 14.0, 0.05, 1.0)
        : std::clamp((edge - 10.0) / 50.0, 0.05, 1.0);
    const double angleWeight = std::pow(std::clamp(alignment, 0.0, 1.0), 1.5);
    // Saturate global sharpness above 100 so high-contrast windows/clutter elsewhere
    // in a frame cannot outrank a genuinely sharp close-up wall view.
    const double sharpWeight = std::log1p(std::min(std::max(0.0, camera.sharpness), 100.0));
    return angleWeight * sharpWeight * camera.motionWeight *
        camera.quality.weight(p.u, p.v, calibration.imageWidth, calibration.imageHeight,
                              camera.sharpness) *
        edgeWeight / (1.0 + p.depth * p.depth / 12.0);
}

double directRgbFallbackScore(const ImageProjection& projection, const Calibration& calibration,
                              const Vec3f& towardCamera, const Vec3f& observationView) {
    const double range = towardCamera.norm();
    if (!(range > 0.0)) return -1.0;
    const double viewNorm = observationView.norm();
    double directionWeight = 1.0;
    if (viewNorm > 0.2) {
        const double alignment = towardCamera.dot(observationView) / (range * viewNorm);
        if (alignment <= 0.0) return -1.0;
        directionWeight = std::min(alignment, 1.0);
    }
    const double edge = std::min({projection.u, projection.v, calibration.imageWidth - 1.0 - projection.u,
                                  calibration.imageHeight - 1.0 - projection.v});
    return directionWeight * std::clamp(edge / 40.0, 0.05, 1.0) / (1.0 + range * range);
}

void accumulateMapDepthBuffer(const std::vector<WeightedPoint>& points,
                              const MapRgbCamera& camera, const Calibration& calibration,
                              std::vector<float>& depths) {
    QImage dimensions(calibration.imageWidth, calibration.imageHeight, QImage::Format_RGB888);
    const std::size_t expectedSize = static_cast<std::size_t>(dimensions.width() * dimensions.height());
    if (depths.size() != expectedSize) {
        depths.assign(expectedSize, std::numeric_limits<float>::infinity());
    }
    for (const auto& point : points) {
        const Vec3f local=(camera.lidarFromWorld*Eigen::Vector4f(point.x,point.y,point.z,1)).head<3>();
        ImageProjection p;
        if (!projectToImage(dimensions,local,calibration,p)) continue;
        const int x=static_cast<int>(std::lround(p.u)),y=static_cast<int>(std::lround(p.v));
        // Distance-adaptive foreground splat radius closes inter-point Z-buffer holes on
        // close-up equipment/stands/flagpoles without over-dilating distant backgrounds.
        const int rad = std::clamp(static_cast<int>(std::ceil(0.012 * calibration.fx / std::max(0.4, p.depth))), 1, 3);
        for(int dy=-rad;dy<=rad;++dy) for(int dx=-rad;dx<=rad;++dx) {
            if (rad > 1 && dx * dx + dy * dy > rad * rad + 1) continue;
            const int px=x+dx,py=y+dy;
            if(px>=0 && px<dimensions.width() && py>=0 && py<dimensions.height()) {
                auto& depth=depths[static_cast<std::size_t>(py*dimensions.width()+px)];
                depth=std::min(depth,static_cast<float>(p.depth));
            }
        }
    }
}

std::vector<float> mapDepthBuffer(const std::vector<WeightedPoint>& points,
                                  const MapRgbCamera& camera, const Calibration& calibration) {
    std::vector<float> depths;
    accumulateMapDepthBuffer(points, camera, calibration, depths);
    return depths;
}

bool rgbCameraSeesTile(const MapRgbCamera& camera,const VoxelKey& key,
                       double size,const Calibration& calibration) {
    // Conservative frustum rejection in camera coordinates. The broad cone
    // also covers distorted image corners; projectToImage performs the exact test.
    const Eigen::Matrix3f cameraR=calibration.lidarToCameraR.cast<float>() * camera.lidarFromWorld.block<3,3>(0,0);
    const Vec3f cameraT=calibration.lidarToCameraR.cast<float>() * camera.lidarFromWorld.block<3,1>(0,3)
                          + calibration.lidarToCameraT.cast<float>();
    int behind=0,left=0,right=0,above=0,below=0;
    for(int i=0;i<8;++i) {
        Vec3f p(static_cast<float>((key.x+((i&1)?1:0))*size),
                static_cast<float>((key.y+((i&2)?1:0))*size),
                static_cast<float>((key.z+((i&4)?1:0))*size));
        p=cameraR*p+cameraT;
        behind+=p.z()<=.15f;left+=p.x() < -2*p.z();right+=p.x()>2*p.z();
        above+=p.y() < -2*p.z();below+=p.y()>2*p.z();
    }
    return behind!=8 && left!=8 && right!=8 && above!=8 && below!=8;
}

// The scan pairing pass does not decide the final photo pool: an image with
// no contemporaneous LiDAR hits may still see valid geometry acquired later.
// Keep its existing selected views, then admit other photos only when they
// add coarse map coverage or a substantial local quality improvement. The
// sampled visibility here is only a selection heuristic; the full geometry
// depth test below remains authoritative for every exported coloured point.
std::vector<MapRgbCamera> selectMapRgbCameras(
        const std::vector<DiskVoxelFusion::SpatialChunk>& tiles,
        const std::vector<RgbMeta>& images,
        const std::unordered_map<std::string,std::pair<std::uint64_t,std::uint64_t>>& usage,
        const RgbPoseTimeline& timeline, const Calibration& calibration,
        const Options& options, const fs::path& scratch, ImageCache& cache,
        StreamingProductStats& stats) {
    std::vector<MapRgbCamera> candidates;
    std::vector<bool> previouslyUsed;
    for (std::size_t i = 0; i < images.size(); ++i) {
        const auto& image = images[i];
        const bool used = usage.find(image.image.generic_string()) != usage.end();
        if ((options.rgbDirectColor || !options.rgbCoverageSelection) && !used) continue;
        Mat4d pose, before, after;
        QImage decoded; double sharpness = 0; ImageQuality quality;
        if (!timeline.poseAt(image.alignedReceiveNs, pose) ||
            !cache.get(image.image, decoded, sharpness, &quality) ||
            sharpness < options.minImageSharpness ||
            decoded.width() != calibration.imageWidth || decoded.height() != calibration.imageHeight) continue;
        MapRgbCamera camera;
        camera.sourceImage = static_cast<std::uint32_t>(i + 1); camera.image = image.image;
        camera.depth = scratch / ("visibility_" + std::to_string(i + 1) + ".bin");
        camera.lidarFromWorld = pose.inverse().cast<float>();
        // Use the optical centre, including the calibrated LiDAR/camera lever arm.
        const Vec3d centre = -calibration.lidarToCameraR.transpose() * calibration.lidarToCameraT;
        camera.position = (pose.block<3,3>(0,0) * centre + pose.block<3,1>(0,3)).cast<float>();
        camera.sharpness = sharpness; camera.quality = quality;
        if (!options.rgbDirectColor && timeline.poseAt(image.alignedReceiveNs - 10000000LL, before) &&
            timeline.poseAt(image.alignedReceiveNs + 10000000LL, after)) {
            const double speed = Eigen::AngleAxisd(before.block<3,3>(0,0).transpose() *
                                                   after.block<3,3>(0,0)).angle() / .02;
            camera.motionWeight = 1.0 / (1.0 + 25.0 * speed * speed);
        }
        candidates.push_back(std::move(camera)); previouslyUsed.push_back(used);
    }
    stats.rgbValidCameras = candidates.size();
    if (options.rgbDirectColor || !options.rgbCoverageSelection) {
        stats.rgbSelectedCameras = candidates.size(); return candidates;
    }
    std::uint64_t count = 0;
    for (const auto& tile : tiles) count += tile.count;
    constexpr std::uint64_t maxSamples = 80000;
    const std::uint64_t stride = std::max<std::uint64_t>(1, (count + maxSamples - 1) / maxSamples);
    std::vector<WeightedPoint> samples; samples.reserve(static_cast<std::size_t>(std::min(count, maxSamples)));
    std::uint64_t ordinal = 0;
    for (const auto& tile : tiles) {
        const auto points = DiskVoxelFusion::readChunk(tile.path);
        for (const auto& p : points) if ((ordinal++ % stride) == 0) samples.push_back(p);
    }
    std::vector<double> best(samples.size(), 0.0);
    std::vector<bool> selected(candidates.size(), false);
    QImage dimensions(calibration.imageWidth, calibration.imageHeight, QImage::Format_RGB888);
    const std::size_t minNew = std::min(samples.size(), std::max<std::size_t>(8, samples.size() / 10000));
    const std::size_t minBetter = std::min(samples.size(), std::max<std::size_t>(16, samples.size() / 1000));
    const auto consider = [&](std::size_t id, bool keep) {
        const auto& camera = candidates[id];
        const auto depth = mapDepthBuffer(samples, camera, calibration);
        std::vector<std::pair<std::size_t,double>> visible;
        std::size_t added = 0, improved = 0;
        for (std::size_t j = 0; j < samples.size(); ++j) {
            const auto& point = samples[j];
            const Vec3f world(point.x, point.y, point.z), toward = camera.position - world;
            const Vec3f view(point.vx, point.vy, point.vz);
            if (view.norm() > .2f && toward.dot(view) < 0) continue;
            const Vec3f local = (camera.lidarFromWorld * Eigen::Vector4f(point.x,point.y,point.z,1)).head<3>();
            ImageProjection p;
            if (!projectToImage(dimensions, local, calibration, p) ||
                !isVisibleInImage(p, depth, dimensions.width(), dimensions.height())) continue;
            const double score = mapRgbViewScore(camera, p, calibration);
            if (score <= 0) continue;
            visible.emplace_back(j, score);
            if (best[j] == 0) ++added;
            else if (score > 1.25 * best[j]) ++improved;
        }
        if (!keep && (samples.empty() || (added < minNew && improved < minBetter))) return;
        selected[id] = true;
        if (!keep) ++stats.rgbAddedCameras;
        for (const auto& v : visible) best[v.first] = std::max(best[v.first], v.second);
    };
    for (std::size_t i = 0; i < candidates.size(); ++i) if (previouslyUsed[i]) consider(i, true);
    std::vector<std::size_t> remaining;
    for (std::size_t i = 0; i < candidates.size(); ++i) if (!previouslyUsed[i]) remaining.push_back(i);
    std::stable_sort(remaining.begin(), remaining.end(), [&](std::size_t a, std::size_t b) {
        const auto score = [](const MapRgbCamera& c) {
            return std::log1p(c.sharpness) * c.motionWeight * (1.0 - .75 * c.quality.clippedFraction);
        };
        return score(candidates[a]) > score(candidates[b]);
    });
    for (const auto i : remaining) consider(i, false);
    std::vector<MapRgbCamera> result;
    for (std::size_t i = 0; i < candidates.size(); ++i) if (selected[i]) result.push_back(std::move(candidates[i]));
    stats.rgbSelectedCameras = result.size();
    std::cout << "RGB map camera selection: " << result.size() << '/' << candidates.size()
              << " valid photos; " << stats.rgbAddedCameras << " additional coverage/quality views" << std::endl;
    return result;
}

void buildMapRgbDepths(const std::vector<DiskVoxelFusion::SpatialChunk>& tiles,
                       const std::vector<MapRgbCamera>& cameras,const Calibration& calibration,
                       const Options& options) {
    // Clear only files assigned to this call; old-pose depths must never be
    // merged into a new-pose buffer after photometric adjustment.
    for(const auto& camera:cameras)fs::remove(camera.depth);
    if (cameras.empty() || tiles.empty()) return;
    const std::size_t pixels = static_cast<std::size_t>(calibration.imageWidth) * calibration.imageHeight;
    const std::size_t bytesPerBuffer = std::max<std::size_t>(1, pixels * sizeof(float));
    const std::size_t batchSize = std::max<std::size_t>(16, std::min<std::size_t>(cameras.size(), (512ULL * 1024ULL * 1024ULL) / bytesPerBuffer));
    const unsigned int hwThreads = std::thread::hardware_concurrency();
    const std::size_t numWorkers = std::max<std::size_t>(1, std::min<std::size_t>(8, hwThreads ? hwThreads : 4));

    for (std::size_t batchBegin = 0; batchBegin < cameras.size(); batchBegin += batchSize) {
        const std::size_t batchEnd = std::min(batchBegin + batchSize, cameras.size());
        const std::size_t count = batchEnd - batchBegin;
        std::vector<std::vector<float>> buffers(count);
        std::vector<bool> hasAny(count, false);
        for (std::size_t tileId = 0; tileId < tiles.size(); ++tileId) {
            const auto& tile = tiles[tileId];
            std::vector<std::size_t> visible;
            for (std::size_t local = 0; local < count; ++local) {
                if (rgbCameraSeesTile(cameras[batchBegin + local], tile.key, options.denoiseTileSize, calibration)) {
                    visible.push_back(local);
                    if (buffers[local].empty()) {
                        buffers[local].assign(pixels, std::numeric_limits<float>::infinity());
                    }
                    hasAny[local] = true;
                }
            }
            if (visible.empty()) continue;
            const auto points = DiskVoxelFusion::readChunk(tile.path);
            const std::size_t workers = std::min(numWorkers, visible.size());
            if (workers <= 1) {
                for (const std::size_t local : visible) {
                    accumulateMapDepthBuffer(points, cameras[batchBegin + local], calibration, buffers[local]);
                }
            } else {
                std::atomic<std::size_t> nextIdx{0};
                std::vector<std::thread> threads;
                threads.reserve(workers);
                for (std::size_t w = 0; w < workers; ++w) {
                    threads.emplace_back([&]() {
                        for (;;) {
                            const std::size_t idx = nextIdx.fetch_add(1);
                            if (idx >= visible.size()) break;
                            const std::size_t local = visible[idx];
                            accumulateMapDepthBuffer(points, cameras[batchBegin + local], calibration, buffers[local]);
                        }
                    });
                }
                for (auto& t : threads) t.join();
            }
            if (tileId == 0 || (tileId + 1) % 50 == 0 || tileId + 1 == tiles.size()) {
                std::cout << "map visibility batch " << batchBegin + 1 << '-' << batchEnd
                          << " tile " << tileId + 1 << '/' << tiles.size() << std::endl;
            }
        }
        for (std::size_t local = 0; local < count; ++local) {
            if (!hasAny[local]) continue;
            std::ofstream output(cameras[batchBegin + local].depth, std::ios::binary | std::ios::trunc);
            output.write(reinterpret_cast<const char*>(buffers[local].data()),
                         static_cast<std::streamsize>(buffers[local].size() * sizeof(float)));
            if (!output) throw std::runtime_error("cannot save accumulated visibility buffer");
        }
    }
}

void refineMapRgbCameras(std::vector<MapRgbCamera>& cameras,
                         const std::vector<DiskVoxelFusion::SpatialChunk>& tiles,
                         const Calibration& calibration,const Options& options,
                         ImageCache& cache,StreamingProductStats& stats);

// Global per-channel (R, G, B) affine color harmonization across all overlapping
// cameras. Compensates for camera auto-exposure (AE) and auto-white-balance (AWB)
// drift across the entire trajectory without changing geometry or poses.
void harmonizeMapRgbCameras(std::vector<MapRgbCamera>& cameras,
                            const std::vector<DiskVoxelFusion::SpatialChunk>& tiles,
                            const Calibration& calibration, const Options& options,
                            ImageCache& cache) {
    for (auto& c : cameras) {
        c.colorGain = {c.gain, c.gain, c.gain};
        c.colorBias = {c.bias, c.bias, c.bias};
        c.vignette1 = 0.0;
        c.vignette2 = 0.0;
    }
    if (cameras.size() < 2 || !options.rgbColorHarmonization) return;
    std::uint64_t totalCount = 0;
    for (const auto& tile : tiles) totalCount += tile.count;
    if (totalCount == 0) return;
    constexpr std::uint64_t maxSamples = 80000;
    const std::uint64_t stride = std::max<std::uint64_t>(1, (totalCount + maxSamples - 1) / maxSamples);
    std::vector<WeightedPoint> samples;
    samples.reserve(static_cast<std::size_t>(std::min(totalCount, maxSamples)));
    std::uint64_t ordinal = 0;
    for (const auto& tile : tiles) {
        const auto pts = DiskVoxelFusion::readChunk(tile.path);
        for (const auto& p : pts) {
            if ((ordinal++ % stride) == 0) samples.push_back(p);
        }
    }
    struct ColorObs {
        std::size_t cam{};
        float rgb[3]{};
        float r2{};
        float weight{};
    };
    std::vector<std::vector<ColorObs>> pointObs(samples.size());
    const int w = calibration.imageWidth, h = calibration.imageHeight;
    const double rmax2 = std::max(1.0, calibration.cx * calibration.cx + calibration.cy * calibration.cy);
    for (std::size_t camIdx = 0; camIdx < cameras.size(); ++camIdx) {
        const auto& camera = cameras[camIdx];
        QImage image; double sharpness = 0;
        if (!cache.get(camera.image, image, sharpness) || image.width() != w || image.height() != h) continue;
        std::vector<float> depths;
        const bool hasDepth = options.rgbOcclusionCheck && fs::exists(camera.depth);
        if (hasDepth) {
            depths.resize(static_cast<std::size_t>(w) * h);
            std::ifstream depthFile(camera.depth, std::ios::binary);
            depthFile.read(reinterpret_cast<char*>(depths.data()),
                           static_cast<std::streamsize>(depths.size() * sizeof(float)));
            if (!depthFile) continue;
        }
        for (std::size_t ptIdx = 0; ptIdx < samples.size(); ++ptIdx) {
            if (pointObs[ptIdx].size() >= 8) continue;
            const auto& pt = samples[ptIdx];
            const Vec3f world(pt.x, pt.y, pt.z);
            const Vec3f toward = camera.position - world;
            const Vec3f origView(pt.vx, pt.vy, pt.vz);
            if (origView.norm() > 0.2f && toward.dot(origView) <= 0.0f) continue;
            const Vec3f local = (camera.lidarFromWorld * Eigen::Vector4f(pt.x, pt.y, pt.z, 1)).head<3>();
            ImageProjection p;
            if (!projectToImage(image, local, calibration, p)) continue;
            if (p.u < 12.0 || p.v < 12.0 || p.u >= w - 12.0 || p.v >= h - 12.0) continue;
            if (hasDepth && !isVisibleInImage(p, depths, w, h)) continue;
            std::array<std::uint8_t, 3> rgb{};
            if (!sampleRgbAt(image, p, rgb)) continue;
            float c0 = static_cast<float>(std::clamp(camera.gain * rgb[0] + camera.bias, 0.0, 255.0));
            float c1 = static_cast<float>(std::clamp(camera.gain * rgb[1] + camera.bias, 0.0, 255.0));
            float c2 = static_cast<float>(std::clamp(camera.gain * rgb[2] + camera.bias, 0.0, 255.0));
            if (c0 < 12.f || c1 < 12.f || c2 < 12.f || c0 > 243.f || c1 > 243.f || c2 > 243.f) continue;
            const float wt = static_cast<float>(1.0 / (1.0 + p.depth * p.depth / 16.0));
            const double du = p.u - calibration.cx, dv = p.v - calibration.cy;
            const float r2 = static_cast<float>(std::min(1.5, (du * du + dv * dv) / rmax2));
            pointObs[ptIdx].push_back({camIdx, {c0 / 255.f, c1 / 255.f, c2 / 255.f}, r2, wt});
        }
    }
    // Step 0: Joint shared radial lens vignetting calibration (v1 * r^2 + v2 * r^4)
    // alongside per-camera luminance log-gain across all multi-view point observations.
    double vig1 = 0.0, vig2 = 0.0;
    {
        const int nCam = static_cast<int>(cameras.size());
        std::vector<Eigen::Triplet<double>> vTrip;
        Eigen::VectorXd vRhs = Eigen::VectorXd::Zero(nCam + 2);
        std::size_t vigPairs = 0;
        for (const auto& obs : pointObs) {
            if (obs.size() < 2) continue;
            for (std::size_t a = 0; a < obs.size(); ++a) {
                for (std::size_t b = a + 1; b < obs.size(); ++b) {
                    const auto& oa = obs[a];
                    const auto& ob = obs[b];
                    const double diff = std::max({std::abs(oa.rgb[0] - ob.rgb[0]),
                                                  std::abs(oa.rgb[1] - ob.rgb[1]),
                                                  std::abs(oa.rgb[2] - ob.rgb[2])});
                    if (diff > 0.45) continue;
                    const double dr2 = static_cast<double>(oa.r2) - static_cast<double>(ob.r2);
                    if (std::abs(dr2) < 0.05) continue;
                    const double dr4 = static_cast<double>(oa.r2) * oa.r2 - static_cast<double>(ob.r2) * ob.r2;
                    const double lumA = 0.299 * oa.rgb[0] + 0.587 * oa.rgb[1] + 0.114 * oa.rgb[2];
                    const double lumB = 0.299 * ob.rgb[0] + 0.587 * ob.rgb[1] + 0.114 * ob.rgb[2];
                    const double y = std::clamp(std::log((lumB + 0.03) / (lumA + 0.03)), -0.6, 0.6);
                    const double wt = static_cast<double>(std::min(oa.weight, ob.weight));
                    const int ia = static_cast<int>(oa.cam), ib = static_cast<int>(ob.cam);
                    const int iv1 = nCam, iv2 = nCam + 1;
                    // Residual: (l_a - l_b + v1 * dr2 + v2 * dr4) - y = 0
                    const int idx[4] = {ia, ib, iv1, iv2};
                    const double val[4] = {1.0, -1.0, dr2, dr4};
                    for (int r = 0; r < 4; ++r) {
                        vRhs[idx[r]] += wt * val[r] * y;
                        for (int c = 0; c < 4; ++c) {
                            vTrip.emplace_back(idx[r], idx[c], wt * val[r] * val[c]);
                        }
                    }
                    ++vigPairs;
                }
            }
        }
        if (vigPairs >= 200) {
            for (int i = 0; i < nCam; ++i) vTrip.emplace_back(i, i, 2.0);
            vTrip.emplace_back(nCam, nCam, 15.0);
            vTrip.emplace_back(nCam + 1, nCam + 1, 25.0);
            Eigen::SparseMatrix<double> Lv(nCam + 2, nCam + 2);
            Lv.setFromTriplets(vTrip.begin(), vTrip.end());
            Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> vSolver;
            vSolver.compute(Lv);
            if (vSolver.info() == Eigen::Success) {
                const Eigen::VectorXd sol = vSolver.solve(vRhs);
                if (vSolver.info() == Eigen::Success && sol.allFinite()) {
                    vig1 = std::clamp(sol[nCam], -0.05, 0.40);
                    vig2 = std::clamp(sol[nCam + 1], -0.15, 0.30);
                    for (auto& obs : pointObs) {
                        for (auto& o : obs) {
                            const double s = std::clamp(std::exp(vig1 * o.r2 + vig2 * o.r2 * o.r2), 0.78, 1.45);
                            for (int c = 0; c < 3; ++c) o.rgb[c] = static_cast<float>(std::min(1.0, o.rgb[c] * s));
                        }
                    }
                }
            }
        }
    }
    struct PairStats {
        int count{};
        double sw{};
        double sa[3]{}, sb[3]{}, saa[3]{}, sbb[3]{}, sab[3]{};
    };
    std::unordered_map<std::uint64_t, PairStats> pairs;
    for (const auto& obs : pointObs) {
        if (obs.size() < 2) continue;
        for (std::size_t a = 0; a < obs.size(); ++a) {
            for (std::size_t b = a + 1; b < obs.size(); ++b) {
                const auto& oa = obs[a].cam < obs[b].cam ? obs[a] : obs[b];
                const auto& ob = obs[a].cam < obs[b].cam ? obs[b] : obs[a];
                const double diff = std::max({std::abs(oa.rgb[0] - ob.rgb[0]),
                                              std::abs(oa.rgb[1] - ob.rgb[1]),
                                              std::abs(oa.rgb[2] - ob.rgb[2])});
                if (diff > 0.55) continue; // reject gross specular/dynamic outliers
                const std::uint64_t key = (static_cast<std::uint64_t>(oa.cam) << 32) |
                                          static_cast<std::uint64_t>(ob.cam);
                auto& st = pairs[key];
                const double wt = static_cast<double>(std::min(oa.weight, ob.weight));
                ++st.count;
                st.sw += wt;
                for (int c = 0; c < 3; ++c) {
                    const double va = oa.rgb[c], vb = ob.rgb[c];
                    st.sa[c] += wt * va;
                    st.sb[c] += wt * vb;
                    st.saa[c] += wt * va * va;
                    st.sbb[c] += wt * vb * vb;
                    st.sab[c] += wt * va * vb;
                }
            }
        }
    }
    std::vector<std::pair<std::pair<int, int>, PairStats>> activePairs;
    activePairs.reserve(pairs.size());
    for (const auto& [key, st] : pairs) {
        if (st.count >= 12 && st.sw > 0.0) {
            activePairs.push_back({{static_cast<int>(key >> 32), static_cast<int>(key & 0xffffffffULL)}, st});
        }
    }
    if (activePairs.empty()) {
        std::cout << "RGB color harmonization: no sufficient overlapping camera pairs" << std::endl;
        return;
    }
    const int n = static_cast<int>(cameras.size());
    double beforeSq = 0.0, afterSq = 0.0, totalW = 0.0;
    std::array<std::vector<double>, 3> solvedG, solvedB;
    for (int c = 0; c < 3; ++c) {
        // Step 1: Log-space multiplicative gain harmonization (exact graph Laplacian).
        // Solving (l_i - l_j = log(mean_j / mean_i)) eliminates the common-darkening
        // degeneracy (g_i -> 0) while correcting both AE exposure and AWB channel ratios.
        std::vector<Eigen::Triplet<double>> gTrip;
        gTrip.reserve(activePairs.size() * 4 + static_cast<std::size_t>(n));
        Eigen::VectorXd gRhs = Eigen::VectorXd::Zero(n);
        for (const auto& [ij, st] : activePairs) {
            const int i = ij.first, j = ij.second;
            const double scale = std::min(st.sw, 40.0) / st.sw;
            const double sw = st.sw * scale;
            const double saa = st.saa[c] * scale, sbb = st.sbb[c] * scale, sab = st.sab[c] * scale;
            const double ma = st.sa[c] / st.sw;
            const double mb = st.sb[c] / st.sw;
            const double delta = std::clamp(std::log((mb + 0.03) / (ma + 0.03)), -0.7, 0.7);
            gTrip.emplace_back(i, i, sw);
            gTrip.emplace_back(j, j, sw);
            gTrip.emplace_back(i, j, -sw);
            gTrip.emplace_back(j, i, -sw);
            gRhs[i] += sw * delta;
            gRhs[j] -= sw * delta;
            beforeSq += std::max(0.0, saa - 2.0 * sab + sbb);
            totalW += sw;
        }
        constexpr double lambdaLogGain = 1.5;
        for (int i = 0; i < n; ++i) gTrip.emplace_back(i, i, lambdaLogGain);
        Eigen::SparseMatrix<double> Lg(n, n);
        Lg.setFromTriplets(gTrip.begin(), gTrip.end());
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> gSolver;
        gSolver.compute(Lg);
        solvedG[c].assign(static_cast<std::size_t>(n), 1.0);
        solvedB[c].assign(static_cast<std::size_t>(n), 0.0);
        if (gSolver.info() == Eigen::Success) {
            Eigen::VectorXd l = gSolver.solve(gRhs);
            if (gSolver.info() == Eigen::Success && l.allFinite()) {
                // Enforce exact zero-mean log-gain (geometric mean gain == 1.0).
                const double meanL = l.mean();
                for (int i = 0; i < n; ++i) {
                    solvedG[c][static_cast<std::size_t>(i)] =
                        std::clamp(std::exp(l[i] - meanL), 0.70, 1.45);
                }
            }
        }
        // Step 2: Small zero-mean additive bias harmonization on post-gain residuals.
        std::vector<Eigen::Triplet<double>> bTrip;
        bTrip.reserve(activePairs.size() * 4 + static_cast<std::size_t>(n));
        Eigen::VectorXd bRhs = Eigen::VectorXd::Zero(n);
        for (const auto& [ij, st] : activePairs) {
            const int i = ij.first, j = ij.second;
            const double sw = std::min(st.sw, 40.0);
            const double ma = st.sa[c] / st.sw;
            const double mb = st.sb[c] / st.sw;
            const double gi = solvedG[c][static_cast<std::size_t>(i)];
            const double gj = solvedG[c][static_cast<std::size_t>(j)];
            const double deltaB = std::clamp(gj * mb - gi * ma, -0.25, 0.25);
            bTrip.emplace_back(i, i, sw);
            bTrip.emplace_back(j, j, sw);
            bTrip.emplace_back(i, j, -sw);
            bTrip.emplace_back(j, i, -sw);
            bRhs[i] += sw * deltaB;
            bRhs[j] -= sw * deltaB;
        }
        constexpr double lambdaBias = 8.0;
        for (int i = 0; i < n; ++i) bTrip.emplace_back(i, i, lambdaBias);
        Eigen::SparseMatrix<double> Lb(n, n);
        Lb.setFromTriplets(bTrip.begin(), bTrip.end());
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> bSolver;
        bSolver.compute(Lb);
        if (bSolver.info() == Eigen::Success) {
            Eigen::VectorXd b = bSolver.solve(bRhs);
            if (bSolver.info() == Eigen::Success && b.allFinite()) {
                const double meanB = b.mean();
                for (int i = 0; i < n; ++i) {
                    solvedB[c][static_cast<std::size_t>(i)] =
                        std::clamp(b[i] - meanB, -20.0 / 255.0, 20.0 / 255.0);
                }
            }
        }
        for (const auto& [ij, st] : activePairs) {
            const int i = ij.first, j = ij.second;
            const double scale = std::min(st.sw, 40.0) / st.sw;
            const double sw = st.sw * scale;
            const double sa = st.sa[c] * scale, sb = st.sb[c] * scale;
            const double saa = st.saa[c] * scale, sbb = st.sbb[c] * scale, sab = st.sab[c] * scale;
            const double gi = solvedG[c][static_cast<std::size_t>(i)];
            const double bi = solvedB[c][static_cast<std::size_t>(i)];
            const double gj = solvedG[c][static_cast<std::size_t>(j)];
            const double bj = solvedB[c][static_cast<std::size_t>(j)];
            const double db = bi - bj;
            const double err = gi * gi * saa + gj * gj * sbb + db * db * sw
                - 2.0 * gi * gj * sab + 2.0 * gi * db * sa - 2.0 * gj * db * sb;
            afterSq += std::max(0.0, err);
        }
    }
    for (std::size_t i = 0; i < cameras.size(); ++i) {
        cameras[i].vignette1 = vig1;
        cameras[i].vignette2 = vig2;
        for (int c = 0; c < 3; ++c) {
            const double g = solvedG[c][i];
            const double b = solvedB[c][i] * 255.0;
            cameras[i].colorGain[c] = cameras[i].gain * g;
            cameras[i].colorBias[c] = cameras[i].bias * g + b;
        }
    }
    const double rmseBefore = totalW > 0 ? std::sqrt(beforeSq / totalW) * 255.0 : 0.0;
    const double rmseAfter = totalW > 0 ? std::sqrt(afterSq / totalW) * 255.0 : 0.0;
    std::cout << "RGB global per-channel color harmonization: " << activePairs.size()
              << " overlapping camera pairs; vignette=(" << vig1 << ", " << vig2
              << "); cross-view RMSE " << rmseBefore
              << " -> " << rmseAfter << " (0-255)" << std::endl;
}

void reprojectFinalRgbWithCameras(const std::vector<DiskVoxelFusion::SpatialChunk>& lidarTiles,
                                  const std::vector<DiskVoxelFusion::SpatialChunk>& rgbTiles,
                                  std::vector<MapRgbCamera>& cameras,
                                  const Calibration& calibration,
                                  const Options& options, const fs::path& scratch,
                                  ImageCache& cache, StreamingProductStats& stats,
                                  bool runRefinement = true) {
    if(cameras.empty()) {
        const auto& geometry = options.rgbFromLidarGeometry ? lidarTiles : rgbTiles;
        for (const auto& tile : geometry) stats.mapReprojectionCandidates += tile.count;
        stats.mapReprojectionUnseen = stats.mapReprojectionCandidates;
        stats.afterSurface = 0;
        writePlyChunksAtomic(options.output, {}, 0, options.exportNormals, options.normalRadius);
        std::cout << "no valid cameras for final-map RGB reprojection; LiDAR product retained" << std::endl;
        return;
    }
    const bool needsDepth = options.rgbOcclusionCheck || (!options.rgbDirectColor &&
        (options.rgbPhotometricRefinement || options.rgbGeometricRefinement));
    if(needsDepth) buildMapRgbDepths(lidarTiles,cameras,calibration,options);
    if(!options.rgbDirectColor && runRefinement)
        refineMapRgbCameras(cameras,lidarTiles,calibration,options,cache,stats);
    if(!options.rgbDirectColor)
        harmonizeMapRgbCameras(cameras,lidarTiles,calibration,options,cache);
    else {
        for (auto& c : cameras) {
            c.colorGain = {1.0, 1.0, 1.0};
            c.colorBias = {0.0, 0.0, 0.0};
        }
    }
    std::vector<DiskVoxelFusion::SpatialChunk> coloredTiles;
    stats.sourceImagePoints.clear();stats.afterSurface=0;
    const auto& colorGeometry = options.rgbFromLidarGeometry ? lidarTiles : rgbTiles;
    const QImage dimensions(calibration.imageWidth, calibration.imageHeight, QImage::Format_RGB888);
    struct PatchKey {
        std::int64_t x{}, y{}, z{};
        std::uint8_t dir{};
        bool operator==(const PatchKey& o) const {
            return x == o.x && y == o.y && z == o.z && dir == o.dir;
        }
    };
    struct PatchHash {
        std::size_t operator()(const PatchKey& k) const {
            std::uint64_t h = static_cast<std::uint64_t>(k.x) * 73856093ULL ^
                static_cast<std::uint64_t>(k.y) * 19349663ULL ^
                static_cast<std::uint64_t>(k.z) * 83492791ULL ^
                (static_cast<std::uint64_t>(k.dir) * 2654435761ULL);
            h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
            return static_cast<std::size_t>(h);
        }
    };
    const double patchSize = std::max(0.03, options.rgbPatchSize);
    const auto makePatchKey = [patchSize](const WeightedPoint& pt) -> PatchKey {
        const auto ix = static_cast<std::int64_t>(std::floor(pt.x / patchSize));
        const auto iy = static_cast<std::int64_t>(std::floor(pt.y / patchSize));
        const auto iz = static_cast<std::int64_t>(std::floor(pt.z / patchSize));
        std::uint8_t dir = 6;
        const float ax = std::abs(pt.vx), ay = std::abs(pt.vy), az = std::abs(pt.vz);
        if (ax * ax + ay * ay + az * az > 0.04f) {
            if (ax >= ay && ax >= az) dir = pt.vx >= 0 ? 0 : 1;
            else if (ay >= ax && ay >= az) dir = pt.vy >= 0 ? 2 : 3;
            else dir = pt.vz >= 0 ? 4 : 5;
        }
        return {ix, iy, iz, dir};
    };
    const auto loadDepths = [&](const MapRgbCamera& camera, std::vector<float>& depths) {
        if (!options.rgbOcclusionCheck) return;
        depths.resize(static_cast<std::size_t>(calibration.imageWidth) * calibration.imageHeight);
        std::ifstream depthFile(camera.depth, std::ios::binary);
        depthFile.read(reinterpret_cast<char*>(depths.data()),
                       static_cast<std::streamsize>(depths.size() * sizeof(float)));
        if (!depthFile) throw std::runtime_error("cannot read accumulated visibility buffer");
    };
    const auto viewAlignment = [](const Vec3f& toward, const Vec3f& originalView, bool& backFacing) -> double {
        backFacing = false;
        const float vNorm = originalView.norm();
        if (vNorm <= 0.2f) return 1.0;
        const float tNorm = toward.norm();
        if (tNorm <= 1e-6f) { backFacing = true; return 0.0; }
        const double dot = static_cast<double>(toward.dot(originalView)) / (static_cast<double>(tNorm) * vNorm);
        if (dot <= 0.0) { backFacing = true; return 0.0; }
        return std::clamp(dot, 0.0, 1.0);
    };
    const auto computeTileNormals = [](const std::vector<WeightedPoint>& points,
                                       std::vector<Vec3f>& cellNormals,
                                       bool& hasStoredViews) {
        cellNormals.clear();
        hasStoredViews = false;
        for (std::size_t i = 0; i < std::min<std::size_t>(points.size(), 256); ++i) {
            if (Vec3f(points[i].vx, points[i].vy, points[i].vz).squaredNorm() > 0.04f) {
                hasStoredViews = true;
                break;
            }
        }
        if (hasStoredViews) return;
        struct CellAcc {
            int count{};
            Eigen::Vector3d mean = Eigen::Vector3d::Zero();
            Eigen::Matrix3d second = Eigen::Matrix3d::Zero();
        };
        constexpr double normalCell = 0.12;
        std::unordered_map<VoxelKey, CellAcc, VoxelHash> accs;
        std::vector<VoxelKey> keys(points.size());
        for (std::size_t i = 0; i < points.size(); ++i) {
            const VoxelKey k{static_cast<std::int64_t>(std::floor(points[i].x / normalCell)),
                             static_cast<std::int64_t>(std::floor(points[i].y / normalCell)),
                             static_cast<std::int64_t>(std::floor(points[i].z / normalCell))};
            keys[i] = k;
            auto& a = accs[k];
            const Eigen::Vector3d p(points[i].x, points[i].y, points[i].z);
            ++a.count;
            a.mean += p;
            a.second += p * p.transpose();
        }
        std::unordered_map<VoxelKey, Vec3f, VoxelHash> normals;
        normals.reserve(accs.size());
        for (const auto& [k, a] : accs) {
            if (a.count < 5) continue;
            const Eigen::Vector3d m = a.mean / a.count;
            const Eigen::Matrix3d cov = a.second / a.count - m * m.transpose();
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov);
            if (es.info() == Eigen::Success && es.eigenvalues()[2] > 1e-6 &&
                es.eigenvalues()[0] < 0.25 * es.eigenvalues()[1]) {
                normals.emplace(k, es.eigenvectors().col(0).normalized().cast<float>());
            }
        }
        cellNormals.assign(points.size(), Vec3f::Zero());
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto it = normals.find(keys[i]);
            if (it != normals.end()) cellNormals[i] = it->second;
        }
    };
    const auto makePatchKeyWithNormal = [patchSize](const WeightedPoint& pt, const Vec3f* normal) -> PatchKey {
        const auto ix = static_cast<std::int64_t>(std::floor(pt.x / patchSize));
        const auto iy = static_cast<std::int64_t>(std::floor(pt.y / patchSize));
        const auto iz = static_cast<std::int64_t>(std::floor(pt.z / patchSize));
        // Only split horizontal surfaces (floor/ceiling) from vertical/sloped walls in the key.
        // Do NOT split X-facing vs Y-facing walls into separate buckets, which would create an
        // artificial seam at the 45-degree tangent of curved walls; 90-degree corners are
        // separated below by checking continuous patch normal similarity.
        std::uint8_t dir = 0;
        const float vx = pt.vx, vy = pt.vy, vz = pt.vz;
        const float vNorm2 = vx * vx + vy * vy + vz * vz;
        if (normal && normal->squaredNorm() > 0.5f) {
            dir = std::abs(normal->z()) > 0.72f ? 1 : 0;
        } else if (vNorm2 > 0.04f) {
            dir = ( std::abs(vz) / std::sqrt(vNorm2) ) > 0.72f ? 1 : 0;
        }
        return {ix, iy, iz, dir};
    };

    if (!options.rgbDirectColor && !options.rgbMultiViewBlend && options.rgbPatchConsistency) {
        // Global 3-pass streaming MRF single-view selection + 3D Laplacian seam-leveling.
        // Preserves crisp single-camera high-frequency textures (text/edges) while
        // eliminating cross-camera color/exposure seams seamlessly across tile boundaries.
        std::unordered_map<PatchKey, std::size_t, PatchHash> patchToId;
        std::vector<PatchKey> idToPatch;
        std::vector<Vec3f> patchNormalSum;
        std::vector<bool> patchHasSignedView;
        std::vector<std::unordered_map<std::size_t, double>> patchCamScores;
        std::vector<std::unordered_map<std::size_t, std::uint32_t>> patchCamCounts;
        std::vector<std::uint32_t> patchPointCount;
        std::vector<std::vector<std::size_t>> tileVisibleCams(colorGeometry.size());

        // Pass 1: Score all visible cameras per global surface patch (no JPEG decoding).
        for (std::size_t tileId = 0; tileId < colorGeometry.size(); ++tileId) {
            const auto& tile = colorGeometry[tileId];
            auto points = DiskVoxelFusion::readChunk(tile.path);
            if (options.rgbFromLidarGeometry && std::abs(options.mapVoxel - options.lidarMapVoxel) > 1e-7f)
                points = reduceVoxels(points, options.mapVoxel, true);
            stats.mapReprojectionCandidates += points.size();
            std::vector<Vec3f> cellNormals;
            bool hasStoredViews = false;
            computeTileNormals(points, cellNormals, hasStoredViews);
            std::vector<std::size_t> ptPatchId(points.size());
            for (std::size_t i = 0; i < points.size(); ++i) {
                const Vec3f* nPtr = cellNormals.empty() ? nullptr : &cellNormals[i];
                const PatchKey k = makePatchKeyWithNormal(points[i], nPtr);
                auto it = patchToId.find(k);
                std::size_t pid = 0;
                if (it == patchToId.end()) {
                    pid = idToPatch.size();
                    patchToId.emplace(k, pid);
                    idToPatch.push_back(k);
                    patchNormalSum.push_back(Vec3f::Zero());
                    patchHasSignedView.push_back(false);
                    patchCamScores.emplace_back();
                    patchCamCounts.emplace_back();
                    patchPointCount.push_back(0);
                } else {
                    pid = it->second;
                }
                ptPatchId[i] = pid;
                ++patchPointCount[pid];
                const Vec3f ov(points[i].vx, points[i].vy, points[i].vz);
                if (ov.squaredNorm() > 0.04f) {
                    patchNormalSum[pid] += ov.normalized();
                    patchHasSignedView[pid] = true;
                } else if (nPtr && nPtr->squaredNorm() > 0.5f) {
                    Vec3f cn = *nPtr;
                    if (patchNormalSum[pid].squaredNorm() > 1e-6f && patchNormalSum[pid].dot(cn) < 0.0f) cn = -cn;
                    patchNormalSum[pid] += cn;
                }
            }
            for (std::size_t camIdx = 0; camIdx < cameras.size(); ++camIdx) {
                const auto& camera = cameras[camIdx];
                if (!rgbCameraSeesTile(camera, tile.key, options.denoiseTileSize, calibration)) continue;
                tileVisibleCams[tileId].push_back(camIdx);
                std::vector<float> depths;
                loadDepths(camera, depths);
                for (std::size_t i = 0; i < points.size(); ++i) {
                    const auto& point = points[i];
                    const Vec3f world(point.x, point.y, point.z);
                    const Vec3f toward = camera.position - world;
                    const Vec3f origView(point.vx, point.vy, point.vz);
                    bool backFacing = false;
                    double align = viewAlignment(toward, origView, backFacing);
                    if (backFacing) continue;
                    bool hasNormal = (origView.squaredNorm() > 0.04f);
                    if (!cellNormals.empty() && cellNormals[i].squaredNorm() > 0.5f) {
                        const float tNorm = toward.norm();
                        if (tNorm > 1e-6f) {
                            align = std::clamp(static_cast<double>(std::abs(toward.dot(cellNormals[i])) / tNorm), 0.0, 1.0);
                            hasNormal = true;
                        }
                    }
                    if (hasNormal && align < 0.25) continue;
                    const Vec3f local = (camera.lidarFromWorld * Eigen::Vector4f(point.x, point.y, point.z, 1)).head<3>();
                    ImageProjection p;
                    if (!projectToImage(dimensions, local, calibration, p)) continue;
                    if (options.rgbOcclusionCheck &&
                        !isVisibleInImage(p, depths, calibration.imageWidth, calibration.imageHeight)) {
                        ++stats.mapReprojectionOccludedTests;
                        continue;
                    }
                    const double score = mapRgbViewScore(camera, p, calibration, align);
                    if (score <= 0.0) continue;
                    const std::size_t pid = ptPatchId[i];
                    patchCamScores[pid][camIdx] += score;
                    patchCamCounts[pid][camIdx] += 1;
                }
            }
            if (tileId == 0 || (tileId + 1) % 25 == 0 || tileId + 1 == colorGeometry.size())
                std::cout << "RGB patch scoring tile " << tileId + 1 << '/' << colorGeometry.size() << std::endl;
        }

        // Global MRF ICM smoothing over the 18-connected normal-compatible patch graph.
        const std::size_t nPatches = idToPatch.size();
        std::vector<Vec3f> patchNormal(nPatches, Vec3f::Zero());
        for (std::size_t pid = 0; pid < nPatches; ++pid) {
            if (patchNormalSum[pid].squaredNorm() > 1e-6f) patchNormal[pid] = patchNormalSum[pid].normalized();
        }
        patchNormalSum.clear(); patchNormalSum.shrink_to_fit();
        const auto normalsCompatible = [&](std::size_t a, std::size_t b) -> bool {
            if (patchNormal[a].squaredNorm() < 0.25f || patchNormal[b].squaredNorm() < 0.25f) return true;
            const float d = patchNormal[a].dot(patchNormal[b]);
            return (patchHasSignedView[a] && patchHasSignedView[b]) ? (d > 0.65f) : (std::abs(d) > 0.65f);
        };
        std::vector<std::vector<std::size_t>> adj(nPatches);
        for (std::size_t pid = 0; pid < nPatches; ++pid) {
            const PatchKey& k = idToPatch[pid];
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dz = -1; dz <= 1; ++dz) {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        if (std::abs(dx) + std::abs(dy) + std::abs(dz) > 2) continue;
                        const auto it = patchToId.find({k.x + dx, k.y + dy, k.z + dz, k.dir});
                        if (it != patchToId.end() && normalsCompatible(pid, it->second)) {
                            adj[pid].push_back(it->second);
                        }
                    }
        }
        std::vector<int> patchCam(nPatches, -1);
        std::vector<int> fallbackBestCam(nPatches, -1);
        std::vector<double> patchBestScore(nPatches, 0.0);
        std::vector<std::uint32_t> patchMaxCount(nPatches, 0);
        for (std::size_t pid = 0; pid < nPatches; ++pid) {
            for (const auto& [camIdx, sc] : patchCamScores[pid]) {
                if (sc > patchBestScore[pid] || (sc == patchBestScore[pid] && static_cast<int>(camIdx) < fallbackBestCam[pid])) {
                    patchBestScore[pid] = sc;
                    fallbackBestCam[pid] = static_cast<int>(camIdx);
                }
            }
            for (const auto& [camIdx, ct] : patchCamCounts[pid]) {
                (void)camIdx;
                if (ct > patchMaxCount[pid]) patchMaxCount[pid] = ct;
            }
        }
        // Greedy large-region set-cover initialization weighted by raw patch quality:
        // favours sharp, low-motion, close-up views that cover large contiguous regions
        // instead of letting blurry/distant wide-FOV frames steal textured walls.
        std::vector<std::vector<std::pair<std::size_t, double>>> camGoodPatches(cameras.size());
        std::vector<std::vector<std::pair<std::size_t, double>>> patchGoodCams(nPatches);
        std::vector<double> camGain(cameras.size(), 0.0);
        for (std::size_t pid = 0; pid < nPatches; ++pid) {
            if (patchBestScore[pid] <= 0.0) continue;
            const auto minCnt = static_cast<std::uint32_t>(0.70 * patchMaxCount[pid]);
            for (const auto& [camIdx, sc] : patchCamScores[pid]) {
                if (sc >= 0.72 * patchBestScore[pid] && patchCamCounts[pid][camIdx] >= minCnt) {
                    camGoodPatches[camIdx].emplace_back(pid, sc);
                    patchGoodCams[pid].emplace_back(camIdx, sc);
                    camGain[camIdx] += sc;
                }
            }
        }
        for (;;) {
            int bestC = -1;
            double bestG = 0.0;
            for (std::size_t c = 0; c < cameras.size(); ++c) {
                if (camGain[c] > bestG) {
                    bestG = camGain[c];
                    bestC = static_cast<int>(c);
                }
            }
            if (bestC < 0) break;
            camGain[static_cast<std::size_t>(bestC)] = 0.0;
            for (const auto& [pid, unusedSc] : camGoodPatches[static_cast<std::size_t>(bestC)]) {
                (void)unusedSc;
                if (patchCam[pid] >= 0) continue;
                patchCam[pid] = bestC;
                for (const auto& [otherC, w] : patchGoodCams[pid]) {
                    if (static_cast<int>(otherC) != bestC) camGain[otherC] -= w;
                }
            }
        }
        camGoodPatches.clear(); camGoodPatches.shrink_to_fit();
        patchGoodCams.clear(); patchGoodCams.shrink_to_fit();
        for (std::size_t pid = 0; pid < nPatches; ++pid) {
            if (patchCam[pid] < 0) patchCam[pid] = fallbackBestCam[pid];
        }

        constexpr double mrfBeta = 0.55;
        for (int iter = 0; iter < 10; ++iter) {
            std::size_t changed = 0;
            for (std::size_t pid = 0; pid < nPatches; ++pid) {
                if (patchCam[pid] < 0 || patchBestScore[pid] <= 0.0) continue;
                std::unordered_map<std::size_t, int> nbrVotes;
                for (const std::size_t nb : adj[pid]) {
                    if (patchCam[nb] >= 0) ++nbrVotes[static_cast<std::size_t>(patchCam[nb])];
                }
                double bestObj = -1.0;
                int bestC = patchCam[pid];
                for (const auto& [camIdx, sc] : patchCamScores[pid]) {
                    const std::uint32_t ct = patchCamCounts[pid][camIdx];
                    if (sc < 0.35 * patchBestScore[pid] || ct < static_cast<std::uint32_t>(0.55 * patchMaxCount[pid])) continue;
                    const auto vit = nbrVotes.find(camIdx);
                    const int votes = vit == nbrVotes.end() ? 0 : vit->second;
                    const double obj = (sc / patchBestScore[pid]) + mrfBeta * votes;
                    if (obj > bestObj || (obj == bestObj && static_cast<int>(camIdx) < bestC)) {
                        bestObj = obj;
                        bestC = static_cast<int>(camIdx);
                    }
                }
                if (bestC != patchCam[pid]) {
                    patchCam[pid] = bestC;
                    ++changed;
                }
            }
            if (changed == 0) break;
        }
        // Keep a compact top-K candidate list per patch for the photo-consistent seam MRF.
        constexpr int kSeamCands = 10;
        std::vector<std::array<int, kSeamCands>> patchCands(nPatches);
        std::vector<std::array<float, kSeamCands>> patchCandData(nPatches);
        for (std::size_t pid = 0; pid < nPatches; ++pid) {
            patchCands[pid].fill(-1);
            patchCandData[pid].fill(1.0f);
            if (patchBestScore[pid] <= 0.0) continue;
            std::vector<std::pair<double, int>> list;
            for (const auto& [camIdx, sc] : patchCamScores[pid]) {
                const std::uint32_t ct = patchCamCounts[pid][camIdx];
                const bool isCur = static_cast<int>(camIdx) == patchCam[pid];
                if (!isCur && (sc < 0.35 * patchBestScore[pid] ||
                               ct < static_cast<std::uint32_t>(0.55 * patchMaxCount[pid]))) continue;
                list.emplace_back(isCur ? 1e30 : sc, static_cast<int>(camIdx));
            }
            std::sort(list.begin(), list.end(), [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            for (int k = 0; k < kSeamCands && k < static_cast<int>(list.size()); ++k) {
                const int c = list[static_cast<std::size_t>(k)].second;
                patchCands[pid][static_cast<std::size_t>(k)] = c;
                const double sc = patchCamScores[pid][static_cast<std::size_t>(c)];
                patchCandData[pid][static_cast<std::size_t>(k)] =
                    static_cast<float>(1.0 - std::clamp(sc / patchBestScore[pid], 0.0, 1.0));
            }
        }
        // Release scoring maps to free RAM before Pass 2.
        patchCamScores.clear(); patchCamScores.shrink_to_fit();
        patchCamCounts.clear(); patchCamCounts.shrink_to_fit();

        struct SeamEdge { std::size_t p{}, q{}; };
        std::vector<SeamEdge> seams;
        struct PatchSeamLink { std::size_t seamIdx{}; std::size_t partnerCam{}; float sign{}; };
        std::unordered_map<std::size_t, std::vector<PatchSeamLink>> patchSeamLinks;
        if (options.rgbSeamLeveling) {
            for (std::size_t p = 0; p < nPatches; ++p) {
                if (patchCam[p] < 0) continue;
                for (const std::size_t q : adj[p]) {
                    if (q > p && patchCam[q] >= 0 && patchCam[q] != patchCam[p]) {
                        const std::size_t sIdx = seams.size();
                        seams.push_back({p, q});
                        patchSeamLinks[p].push_back({sIdx, static_cast<std::size_t>(patchCam[q]), 1.0f});
                        patchSeamLinks[q].push_back({sIdx, static_cast<std::size_t>(patchCam[p]), -1.0f});
                    }
                }
            }
        }
        std::cout << "RGB MRF region selection: " << nPatches << " patches, " << seams.size() << " camera seams" << std::endl;

        // Post-MRF Seam-Graph Sub-Pixel Alignment: directly locks every pair of adjacent
        // winning cameras that meet at an MRF seam (even if separated by 40+ frames or a
        // 3x-4x depth difference!) via 3D-tangent-plane scale-invariant ZNCC + exact
        // depth-ratio normal equations.
        const auto alignSeamGraph = [&]() {
            if (!options.rgbGeometricRefinement || seams.empty() || cameras.size() < 2) return;
            struct PairSample { Vec3f pos; Vec3f normal; };
            std::unordered_map<std::uint64_t, std::vector<PairSample>> pairPoints;
            std::unordered_map<std::size_t, std::vector<std::uint64_t>> camToPairs;
            for (const auto& s : seams) {
                const std::size_t ca = static_cast<std::size_t>(std::min(patchCam[s.p], patchCam[s.q]));
                const std::size_t cb = static_cast<std::size_t>(std::max(patchCam[s.p], patchCam[s.q]));
                const std::uint64_t pkey = (static_cast<std::uint64_t>(ca) << 32) | static_cast<std::uint64_t>(cb);
                pairPoints[pkey];
                camToPairs[ca].push_back(pkey);
                camToPairs[cb].push_back(pkey);
            }
            for (auto& [cid, vec] : camToPairs) {
                std::sort(vec.begin(), vec.end());
                vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
            }
            for (std::size_t tileId = 0; tileId < colorGeometry.size(); ++tileId) {
                const auto& tile = colorGeometry[tileId];
                auto points = DiskVoxelFusion::readChunk(tile.path);
                if (options.rgbFromLidarGeometry && std::abs(options.mapVoxel - options.lidarMapVoxel) > 1e-7f)
                    points = reduceVoxels(points, options.mapVoxel, true);
                std::vector<Vec3f> cellNormals;
                bool hasStoredViews = false;
                computeTileNormals(points, cellNormals, hasStoredViews);
                for (std::size_t i = 0; i < points.size(); i += 5) {
                    const PatchKey k = makePatchKeyWithNormal(points[i], cellNormals.empty() ? nullptr : &cellNormals[i]);
                    const auto pit = patchToId.find(k);
                    if (pit == patchToId.end() || patchCam[pit->second] < 0) continue;
                    const std::size_t ownerCam = static_cast<std::size_t>(patchCam[pit->second]);
                    const auto qit = camToPairs.find(ownerCam);
                    if (qit == camToPairs.end()) continue;
                    const Vec3f wpt(points[i].x, points[i].y, points[i].z);
                    const Vec3f nrm = patchNormal[pit->second];
                    for (const std::uint64_t pkey : qit->second) {
                        auto& ptsVec = pairPoints[pkey];
                        if (ptsVec.size() >= 240) continue;
                        const std::size_t ca = static_cast<std::size_t>(pkey >> 32);
                        const std::size_t cb = static_cast<std::size_t>(pkey & 0xffffffffULL);
                        const std::size_t other = (ownerCam == ca) ? cb : ca;
                        const Vec3f locOther = (cameras[other].lidarFromWorld * Eigen::Vector4f(wpt.x(), wpt.y(), wpt.z(), 1.f)).head<3>();
                        ImageProjection pOther;
                        if (!projectToImage(dimensions, locOther, calibration, pOther)) continue;
                        if (pOther.u < 20.0 || pOther.u >= calibration.imageWidth - 20.0 ||
                            pOther.v < 20.0 || pOther.v >= calibration.imageHeight - 20.0) continue;
                        ptsVec.push_back({wpt, nrm});
                    }
                }
            }
            const auto extractGray = [](const QImage& im) {
                const int w = im.width(), h = im.height();
                std::vector<float> g(static_cast<std::size_t>(w) * h);
                for (int y = 0; y < h; ++y) {
                    const auto* row = im.constScanLine(y);
                    for (int x = 0; x < w; ++x) {
                        g[static_cast<std::size_t>(y * w + x)] =
                            0.299f * row[x * 3] + 0.587f * row[x * 3 + 1] + 0.114f * row[x * 3 + 2];
                    }
                }
                return g;
            };
            const auto sampleGrayBilinear = [](const std::vector<float>& g, int w, int h, double u, double v) -> double {
                const int x0 = std::clamp(static_cast<int>(std::floor(u)), 0, w - 2);
                const int y0 = std::clamp(static_cast<int>(std::floor(v)), 0, h - 2);
                const double dx = u - x0, dy = v - y0;
                const std::size_t row0 = static_cast<std::size_t>(y0 * w + x0);
                const std::size_t row1 = static_cast<std::size_t>((y0 + 1) * w + x0);
                return g[row0] * (1.0 - dx) * (1.0 - dy) + g[row0 + 1] * dx * (1.0 - dy) +
                       g[row1] * (1.0 - dx) * dy + g[row1 + 1] * dx * dy;
            };
            struct SeamShiftConstraint {
                std::size_t ca{}, cb{};
                double du{}, dv{}, rz{}, depthRatio{}, weight{};
            };
            const int w = calibration.imageWidth, h = calibration.imageHeight;
            constexpr int rad = 5, searchRad = 14;
            constexpr int pLen = (2 * rad + 1) * (2 * rad + 1);
            // Pre-decode grayscale + depth for unique active seam cameras (thread-safe read-only for workers).
            std::unordered_map<std::size_t, std::vector<float>> activeGray;
            std::unordered_map<std::size_t, std::vector<float>> activeDep;
            std::vector<std::pair<std::uint64_t, const std::vector<PairSample>*>> jobs;
            jobs.reserve(pairPoints.size());
            for (const auto& [pkey, ptsVec] : pairPoints) {
                if (ptsVec.size() < 8) continue;
                jobs.emplace_back(pkey, &ptsVec);
                const std::size_t c1 = static_cast<std::size_t>(pkey >> 32);
                const std::size_t c2 = static_cast<std::size_t>(pkey & 0xffffffffULL);
                for (const std::size_t cid : {c1, c2}) {
                    if (activeGray.find(cid) != activeGray.end()) continue;
                    QImage im; double sh = 0;
                    if (!cache.get(cameras[cid].image, im, sh)) {
                        activeGray.emplace(cid, std::vector<float>{});
                        continue;
                    }
                    activeGray.emplace(cid, extractGray(im));
                    std::vector<float> dep;
                    loadDepths(cameras[cid], dep);
                    activeDep.emplace(cid, std::move(dep));
                }
            }
            std::vector<SeamShiftConstraint> jobResults(jobs.size());
            std::vector<bool> jobValid(jobs.size(), false);
            const auto runJob = [&](std::size_t ji) {
                const std::uint64_t pkey = jobs[ji].first;
                const auto& ptsVec = *jobs[ji].second;
                std::size_t ca = static_cast<std::size_t>(pkey >> 32);
                std::size_t cb = static_cast<std::size_t>(pkey & 0xffffffffULL);
                double sumZA = 0.0, sumZB = 0.0; int cntZ = 0;
                for (std::size_t i = 0; i < std::min<std::size_t>(ptsVec.size(), 24); ++i) {
                    const Vec3f& wp = ptsVec[i].pos;
                    const float zA = (cameras[ca].lidarFromWorld * Eigen::Vector4f(wp.x(), wp.y(), wp.z(), 1.f)).z();
                    const float zB = (cameras[cb].lidarFromWorld * Eigen::Vector4f(wp.x(), wp.y(), wp.z(), 1.f)).z();
                    if (zA > 0.2f && zB > 0.2f) { sumZA += zA; sumZB += zB; ++cntZ; }
                }
                if (cntZ > 0 && sumZA > sumZB) std::swap(ca, cb);
                const auto& grayA = activeGray.at(ca);
                const auto& grayB = activeGray.at(cb);
                if (grayA.empty() || grayB.empty()) return;
                const auto& depA = activeDep.at(ca);
                const auto& depB = activeDep.at(cb);
                std::vector<double> dxs, dys, uRels, vRels, ratios;
                for (const auto& sample : ptsVec) {
                    const Vec3f& wpt = sample.pos;
                    const Vec3f locA = (cameras[ca].lidarFromWorld * Eigen::Vector4f(wpt.x(), wpt.y(), wpt.z(), 1.f)).head<3>();
                    const Vec3f locB = (cameras[cb].lidarFromWorld * Eigen::Vector4f(wpt.x(), wpt.y(), wpt.z(), 1.f)).head<3>();
                    ImageProjection pA, pB;
                    if (!projectToImage(dimensions, locA, calibration, pA) || !projectToImage(dimensions, locB, calibration, pB)) continue;
                    if (options.rgbOcclusionCheck &&
                        (!isVisibleInImage(pA, depA, w, h) || !isVisibleInImage(pB, depB, w, h))) continue;
                    const double depthRatio = std::clamp(pA.depth / std::max(0.2, pB.depth), 0.12, 1.5);
                    Vec3f nrm = sample.normal;
                    if (nrm.squaredNorm() < 0.25f) nrm = (cameras[cb].position - wpt).normalized();
                    else nrm.normalize();
                    Vec3f up = (std::abs(nrm.z()) < 0.9f) ? Vec3f(0.f, 0.f, 1.f) : Vec3f(1.f, 0.f, 0.f);
                    Vec3f t1 = up.cross(nrm).normalized();
                    Vec3f t2 = nrm.cross(t1).normalized();
                    const float step3D = static_cast<float>(std::max(pA.depth, pB.depth) / calibration.fx);
                    double ref[pLen], meanA = 0.0;
                    int bCoordsU[pLen], bCoordsV[pLen];
                    bool gridOk = true;
                    int k = 0;
                    for (int dy = -rad; dy <= rad && gridOk; ++dy) {
                        for (int dx = -rad; dx <= rad; ++dx) {
                            const Vec3f q3 = wpt + (static_cast<float>(dx) * t1 + static_cast<float>(dy) * t2) * step3D;
                            const Vec3f qA = (cameras[ca].lidarFromWorld * Eigen::Vector4f(q3.x(), q3.y(), q3.z(), 1.f)).head<3>();
                            const Vec3f qB = (cameras[cb].lidarFromWorld * Eigen::Vector4f(q3.x(), q3.y(), q3.z(), 1.f)).head<3>();
                            ImageProjection pqA, pqB;
                            if (!projectToImage(dimensions, qA, calibration, pqA) || !projectToImage(dimensions, qB, calibration, pqB)) {
                                gridOk = false; break;
                            }
                            if (pqA.u < 2.0 || pqA.u >= w - 3.0 || pqA.v < 2.0 || pqA.v >= h - 3.0) {
                                gridOk = false; break;
                            }
                            const int bx0 = static_cast<int>(std::lround(pqB.u));
                            const int by0 = static_cast<int>(std::lround(pqB.v));
                            if (bx0 < searchRad + 1 || bx0 >= w - searchRad - 1 ||
                                by0 < searchRad + 1 || by0 >= h - searchRad - 1) {
                                gridOk = false; break;
                            }
                            const double valA = sampleGrayBilinear(grayA, w, h, pqA.u, pqA.v);
                            ref[k] = valA; meanA += valA;
                            bCoordsU[k] = bx0; bCoordsV[k] = by0;
                            ++k;
                        }
                    }
                    if (!gridOk) continue;
                    meanA /= pLen;
                    double varA = 0.0;
                    for (int i = 0; i < pLen; ++i) { ref[i] -= meanA; varA += ref[i] * ref[i]; }
                    if (varA < 36.0 * pLen) continue;
                    const double invNormA = 1.0 / std::sqrt(varA);
                    double scoresGrid[2 * searchRad + 1][2 * searchRad + 1];
                    double bestC = -2.0; int bx = 0, by = 0;
                    for (int sy = -searchRad; sy <= searchRad; ++sy) {
                        for (int sx = -searchRad; sx <= searchRad; ++sx) {
                            double meanB = 0.0, sumB2 = 0.0, dotAB = 0.0;
                            for (int j = 0; j < pLen; ++j) {
                                const double vb = grayB[static_cast<std::size_t>((bCoordsV[j] + sy) * w + (bCoordsU[j] + sx))];
                                meanB += vb; sumB2 += vb * vb; dotAB += ref[j] * vb;
                            }
                            const double varB = sumB2 - (meanB * meanB) / pLen;
                            const double corr = varB > 12.0 * pLen ? (dotAB * invNormA / std::sqrt(varB)) : -2.0;
                            scoresGrid[sy + searchRad][sx + searchRad] = corr;
                            if (corr > bestC) { bestC = corr; bx = sx; by = sy; }
                        }
                    }
                    const double minCorr = (depthRatio < 0.6) ? 0.78 : 0.84;
                    if (bestC < minCorr || std::abs(bx) == searchRad || std::abs(by) == searchRad) continue;
                    const double cxL = scoresGrid[by + searchRad][bx + searchRad - 1];
                    const double cxR = scoresGrid[by + searchRad][bx + searchRad + 1];
                    const double cyU = scoresGrid[by + searchRad - 1][bx + searchRad];
                    const double cyD = scoresGrid[by + searchRad + 1][bx + searchRad];
                    const double subX = (cxL + cxR - 2.0 * bestC < -1e-6) ? std::clamp(0.5 * (cxL - cxR) / (cxL + cxR - 2.0 * bestC), -0.5, 0.5) : 0.0;
                    const double subY = (cyU + cyD - 2.0 * bestC < -1e-6) ? std::clamp(0.5 * (cyU - cyD) / (cyU + cyD - 2.0 * bestC), -0.5, 0.5) : 0.0;
                    dxs.push_back(static_cast<double>(bx) + subX);
                    dys.push_back(static_cast<double>(by) + subY);
                    uRels.push_back(pB.u - calibration.cx);
                    vRels.push_back(pB.v - calibration.cy);
                    ratios.push_back(depthRatio);
                }
                if (dxs.size() < 4) return;
                auto vecMedian = [](std::vector<double> v) {
                    const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
                    std::nth_element(v.begin(), mid, v.end());
                    return *mid;
                };
                const double medX = vecMedian(dxs), medY = vecMedian(dys), medR = vecMedian(ratios);
                std::vector<double> errs; errs.reserve(dxs.size());
                for (std::size_t i = 0; i < dxs.size(); ++i) errs.push_back(std::hypot(dxs[i] - medX, dys[i] - medY));
                if (vecMedian(errs) > 2.5) return;
                // Robust 3-DoF (du, dv, roll rz) fit on inliers:
                // dx_i = du - rz * vRel_i,  dy_i = dv + rz * uRel_i
                Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
                Eigen::Vector3d g = Eigen::Vector3d::Zero();
                int nInliers = 0;
                for (std::size_t i = 0; i < dxs.size(); ++i) {
                    if (errs[i] > 3.0) continue;
                    const double u = uRels[i], v = vRels[i];
                    Eigen::RowVector3d Jx(1.0, 0.0, -v);
                    Eigen::RowVector3d Jy(0.0, 1.0, u);
                    H += Jx.transpose() * Jx + Jy.transpose() * Jy;
                    g += Jx.transpose() * dxs[i] + Jy.transpose() * dys[i];
                    ++nInliers;
                }
                double fitDu = medX, fitDv = medY, fitRz = 0.0;
                if (nInliers >= 6) {
                    H(2, 2) += 60000.0; // strong ridge prior: only activate roll when points span wide lever arm
                    const Eigen::Vector3d sol = H.ldlt().solve(g);
                    if (sol.allFinite() && std::hypot(sol[0] - medX, sol[1] - medY) < 4.0) {
                        fitDu = sol[0];
                        fitDv = sol[1];
                        fitRz = std::clamp(sol[2], -0.028, 0.028);
                    }
                }
                jobResults[ji] = {ca, cb, fitDu, fitDv, fitRz, medR, std::min<double>(static_cast<double>(dxs.size()), 25.0)};
                jobValid[ji] = true;
            };
            if (!jobs.empty()) {
                const std::size_t workers = std::min<std::size_t>(
                    std::max<unsigned>(1u, std::thread::hardware_concurrency()), jobs.size());
                if (workers <= 1) {
                    for (std::size_t ji = 0; ji < jobs.size(); ++ji) runJob(ji);
                } else {
                    std::atomic<std::size_t> nextJob{0};
                    std::vector<std::thread> threads;
                    threads.reserve(workers);
                    for (std::size_t t = 0; t < workers; ++t) {
                        threads.emplace_back([&]() {
                            for (;;) {
                                const std::size_t ji = nextJob.fetch_add(1);
                                if (ji >= jobs.size()) break;
                                runJob(ji);
                            }
                        });
                    }
                    for (auto& th : threads) th.join();
                }
            }
            std::vector<SeamShiftConstraint> constraints;
            for (std::size_t ji = 0; ji < jobs.size(); ++ji) {
                if (jobValid[ji]) constraints.push_back(jobResults[ji]);
            }
            if (!constraints.empty()) {
                const int nC = static_cast<int>(cameras.size());
                std::vector<Eigen::Triplet<double>> trip, rzTrip;
                trip.reserve(constraints.size() * 4 + static_cast<std::size_t>(nC));
                rzTrip.reserve(constraints.size() * 4 + static_cast<std::size_t>(nC));
                Eigen::VectorXd rhsU = Eigen::VectorXd::Zero(nC);
                Eigen::VectorXd rhsV = Eigen::VectorXd::Zero(nC);
                Eigen::VectorXd rhsRz = Eigen::VectorXd::Zero(nC);
                double beforeErr = 0.0, totalW = 0.0;
                for (const auto& c : constraints) {
                    const int ia = static_cast<int>(c.ca), ib = static_cast<int>(c.cb);
                    const double s = c.depthRatio;
                    trip.emplace_back(ia, ia, c.weight * s * s);
                    trip.emplace_back(ib, ib, c.weight);
                    trip.emplace_back(ia, ib, -c.weight * s);
                    trip.emplace_back(ib, ia, -c.weight * s);
                    rhsU[ib] += c.weight * c.du; rhsU[ia] -= c.weight * s * c.du;
                    rhsV[ib] += c.weight * c.dv; rhsV[ia] -= c.weight * s * c.dv;
                    // Roll graph Laplacian: rz_b - rz_a = c.rz
                    rzTrip.emplace_back(ia, ia, c.weight);
                    rzTrip.emplace_back(ib, ib, c.weight);
                    rzTrip.emplace_back(ia, ib, -c.weight);
                    rzTrip.emplace_back(ib, ia, -c.weight);
                    rhsRz[ib] += c.weight * c.rz; rhsRz[ia] -= c.weight * c.rz;
                    beforeErr += c.weight * std::hypot(c.du, c.dv);
                    totalW += c.weight;
                }
                constexpr double lamShift = 0.15;
                constexpr double lamRoll = 2.0;
                for (int i = 0; i < nC; ++i) {
                    trip.emplace_back(i, i, lamShift);
                    rzTrip.emplace_back(i, i, lamRoll);
                }
                Eigen::SparseMatrix<double> L(nC, nC), Lrz(nC, nC);
                L.setFromTriplets(trip.begin(), trip.end());
                Lrz.setFromTriplets(rzTrip.begin(), rzTrip.end());
                Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver, rzSolver;
                solver.compute(L);
                rzSolver.compute(Lrz);
                if (solver.info() == Eigen::Success) {
                    const Eigen::VectorXd solU = solver.solve(rhsU);
                    const Eigen::VectorXd solV = solver.solve(rhsV);
                    Eigen::VectorXd solRz = Eigen::VectorXd::Zero(nC);
                    if (rzSolver.info() == Eigen::Success) {
                        const Eigen::VectorXd r = rzSolver.solve(rhsRz);
                        if (rzSolver.info() == Eigen::Success && r.allFinite()) solRz = r;
                    }
                    if (solver.info() == Eigen::Success && solU.allFinite() && solV.allFinite()) {
                        double afterErr = 0.0;
                        for (const auto& c : constraints) {
                            const double ru = (solU[static_cast<Eigen::Index>(c.cb)] - c.depthRatio * solU[static_cast<Eigen::Index>(c.ca)]) - c.du;
                            const double rv = (solV[static_cast<Eigen::Index>(c.cb)] - c.depthRatio * solV[static_cast<Eigen::Index>(c.ca)]) - c.dv;
                            afterErr += c.weight * std::hypot(ru, rv);
                        }
                        Mat4d camFromLidar = Mat4d::Identity();
                        camFromLidar.block<3, 3>(0, 0) = calibration.lidarToCameraR;
                        camFromLidar.block<3, 1>(0, 3) = calibration.lidarToCameraT;
                        const Mat4d lidarFromCam = camFromLidar.inverse();
                        std::vector<MapRgbCamera> updatedCams;
                        std::size_t shiftedCount = 0;
                        for (int i = 0; i < nC; ++i) {
                            const double du = std::clamp(solU[i], -12.0, 12.0);
                            const double dv = std::clamp(solV[i], -12.0, 12.0);
                            const double rz = std::clamp(solRz[i], -0.025, 0.025);
                            if (std::hypot(du, dv) < 0.15 && std::abs(rz) < 0.001) continue;
                            const double ry = du / calibration.fx;
                            const double rx = -dv / calibration.fy;
                            Mat4d delta = Mat4d::Identity();
                            delta.block<3, 3>(0, 0) =
                                (Eigen::AngleAxisd(rz, Eigen::Vector3d::UnitZ()) *
                                 Eigen::AngleAxisd(rx, Eigen::Vector3d::UnitX()) *
                                 Eigen::AngleAxisd(ry, Eigen::Vector3d::UnitY())).toRotationMatrix();
                            const Mat4d w2c = delta * camFromLidar * cameras[static_cast<std::size_t>(i)].lidarFromWorld.cast<double>();
                            cameras[static_cast<std::size_t>(i)].lidarFromWorld = (lidarFromCam * w2c).cast<float>();
                            cameras[static_cast<std::size_t>(i)].position = w2c.inverse().block<3, 1>(0, 3).cast<float>();
                            updatedCams.push_back(cameras[static_cast<std::size_t>(i)]);
                            ++shiftedCount;
                        }
                        if (options.rgbOcclusionCheck && !updatedCams.empty()) {
                            buildMapRgbDepths(lidarTiles, updatedCams, calibration, options);
                        }
                        std::cout << "RGB seam-graph 3-DoF ZNCC alignment: " << constraints.size()
                                  << " winning camera pairs, " << shiftedCount << " cameras aligned; residual "
                                  << (totalW > 0 ? beforeErr / totalW : 0.0) << " -> "
                                  << (totalW > 0 ? afterErr / totalW : 0.0) << " px" << std::endl;
                    }
                }
            }
        };
        alignSeamGraph();

        // Photo-consistent seam MRF (Lempitsky/Waechter style): measure, for every patch and
        // every pair of its candidate cameras, how different the two views actually look on
        // the same 3D sample points (after colour harmonization, with DC removed). Seams are
        // then pushed onto plain surfaces where views agree, and away from text/edges where
        // any residual misregistration would show up as a visible step or doubled letters.
        if (std::getenv("OFFLINE_RGB_NO_SEAM_MRF") == nullptr) {
            constexpr int kSamples = 48;
            const std::size_t K = kSeamCands;
            std::vector<std::int16_t> samples(nPatches * K * kSamples, static_cast<std::int16_t>(-1));
            std::vector<float> gradSum(nPatches * K, 0.0f), gradCnt(nPatches * K, 0.0f);
            for (std::size_t tileId = 0; tileId < colorGeometry.size(); ++tileId) {
                const auto& tile = colorGeometry[tileId];
                auto points = DiskVoxelFusion::readChunk(tile.path);
                if (options.rgbFromLidarGeometry && std::abs(options.mapVoxel - options.lidarMapVoxel) > 1e-7f)
                    points = reduceVoxels(points, options.mapVoxel, true);
                std::vector<Vec3f> cellNormals;
                bool hasStoredViews = false;
                computeTileNormals(points, cellNormals, hasStoredViews);
                std::unordered_map<std::size_t, std::vector<std::size_t>> patchSamplePts;
                std::unordered_map<std::size_t, std::uint32_t> seen;
                for (std::size_t i = 0; i < points.size(); ++i) {
                    const PatchKey k = makePatchKeyWithNormal(points[i], cellNormals.empty() ? nullptr : &cellNormals[i]);
                    const auto it = patchToId.find(k);
                    if (it == patchToId.end()) continue;
                    const std::size_t pid = it->second;
                    if (patchCands[pid][0] < 0) continue;
                    const std::uint32_t stride = std::max<std::uint32_t>(1, patchPointCount[pid] / kSamples);
                    const std::uint32_t n = seen[pid]++;
                    auto& v = patchSamplePts[pid];
                    if (n % stride == 0 && v.size() < static_cast<std::size_t>(kSamples)) v.push_back(i);
                }
                std::unordered_map<int, std::vector<std::pair<std::size_t, std::size_t>>> camJobs;
                for (const auto& [pid, pts] : patchSamplePts) {
                    (void)pts;
                    for (std::size_t c = 0; c < K; ++c)
                        if (patchCands[pid][c] >= 0) camJobs[patchCands[pid][c]].emplace_back(pid, c);
                }
                for (const auto& [camIdx, jobs] : camJobs) {
                    const auto& camera = cameras[static_cast<std::size_t>(camIdx)];
                    QImage image; double sharpness = 0;
                    if (!cache.get(camera.image, image, sharpness)) continue;
                    std::vector<float> depths;
                    loadDepths(camera, depths);
                    for (const auto& [pid, c] : jobs) {
                        const auto& pts = patchSamplePts[pid];
                        for (std::size_t s = 0; s < pts.size(); ++s) {
                            const auto& point = points[pts[s]];
                            const Vec3f local = (camera.lidarFromWorld * Eigen::Vector4f(point.x, point.y, point.z, 1)).head<3>();
                            ImageProjection p;
                            if (!projectToImage(image, local, calibration, p)) continue;
                            if (options.rgbOcclusionCheck &&
                                !isVisibleInImage(p, depths, image.width(), image.height())) continue;
                            std::array<std::uint8_t, 3> rgb{};
                            if (!sampleRgbAt(image, p, rgb)) continue;
                            const double vig = mapRgbVignetteScale(camera, p, calibration);
                            const double lum =
                                0.299 * std::clamp(camera.colorGain[0] * (rgb[0] * vig) + camera.colorBias[0], 0.0, 255.0) +
                                0.587 * std::clamp(camera.colorGain[1] * (rgb[1] * vig) + camera.colorBias[1], 0.0, 255.0) +
                                0.114 * std::clamp(camera.colorGain[2] * (rgb[2] * vig) + camera.colorBias[2], 0.0, 255.0);
                            samples[(pid * K + c) * kSamples + s] = static_cast<std::int16_t>(std::lround(lum * 8.0));
                            // Local gradient magnitude (Waechter-style GMI): blurred/motion-smeared
                            // views have weak gradients on the very same 3D text/edges.
                            const int gx = std::clamp(static_cast<int>(std::lround(p.u)), 1, image.width() - 2);
                            const int gy = std::clamp(static_cast<int>(std::lround(p.v)), 1, image.height() - 2);
                            const auto grayAt = [&image](int x, int y) {
                                const auto* q = image.constScanLine(y) + x * 3;
                                return 0.299 * q[0] + 0.587 * q[1] + 0.114 * q[2];
                            };
                            const double ddx = grayAt(gx + 1, gy) - grayAt(gx - 1, gy);
                            const double ddy = grayAt(gx, gy + 1) - grayAt(gx, gy - 1);
                            gradSum[pid * K + c] += static_cast<float>(0.5 * std::sqrt(ddx * ddx + ddy * ddy));
                            gradCnt[pid * K + c] += 1.0f;
                        }
                    }
                }
            }
            // Per-patch K x K disagreement matrix (gray levels, DC removed + 25% of DC gap).
            std::vector<float> patchDiff(nPatches * K * K, -1.0f);
            for (std::size_t pid = 0; pid < nPatches; ++pid) {
                for (std::size_t a = 0; a < K; ++a) {
                    if (patchCands[pid][a] < 0) continue;
                    patchDiff[(pid * K + a) * K + a] = 0.0f;
                    for (std::size_t b = a + 1; b < K; ++b) {
                        if (patchCands[pid][b] < 0) continue;
                        const std::int16_t* sa = &samples[(pid * K + a) * kSamples];
                        const std::int16_t* sb = &samples[(pid * K + b) * kSamples];
                        double ma = 0, mb = 0; int n = 0;
                        for (int s = 0; s < kSamples; ++s)
                            if (sa[s] >= 0 && sb[s] >= 0) { ma += sa[s]; mb += sb[s]; ++n; }
                        if (n < 6) continue;
                        ma /= n; mb /= n;
                        double acc = 0;
                        for (int s = 0; s < kSamples; ++s)
                            if (sa[s] >= 0 && sb[s] >= 0) acc += std::abs((sa[s] - ma) - (sb[s] - mb));
                        const float d = static_cast<float>((acc / n + 0.25 * std::abs(ma - mb)) / 8.0);
                        patchDiff[(pid * K + a) * K + b] = d;
                        patchDiff[(pid * K + b) * K + a] = d;
                    }
                }
            }
            samples.clear(); samples.shrink_to_fit();
            const auto candIndex = [&](std::size_t pid, int cam) -> int {
                for (std::size_t k = 0; k < K; ++k) if (patchCands[pid][k] == cam) return static_cast<int>(k);
                return -1;
            };
            constexpr double seamBase = 0.35, seamKappa = 4.0, unverifiedDiff = 30.0, wData = 1.6;
            const auto pairCost = [&](std::size_t p, int a, std::size_t q, int b) -> double {
                if (a == b) return 0.0;
                double sum = 0.0; int n = 0;
                const int pa = candIndex(p, a), pb = candIndex(p, b);
                if (pa >= 0 && pb >= 0) {
                    const float d = patchDiff[(p * K + static_cast<std::size_t>(pa)) * K + static_cast<std::size_t>(pb)];
                    if (d >= 0.0f) { sum += d; ++n; }
                }
                const int qa = candIndex(q, a), qb = candIndex(q, b);
                if (qa >= 0 && qb >= 0) {
                    const float d = patchDiff[(q * K + static_cast<std::size_t>(qa)) * K + static_cast<std::size_t>(qb)];
                    if (d >= 0.0f) { sum += d; ++n; }
                }
                const double diff = n > 0 ? sum / n : unverifiedDiff;
                return seamBase * (1.0 + diff / seamKappa);
            };
            const auto totalEnergy = [&]() {
                double e = 0.0;
                for (std::size_t p = 0; p < nPatches; ++p) {
                    if (patchCam[p] < 0) continue;
                    for (const std::size_t q : adj[p])
                        if (q > p && patchCam[q] >= 0) e += pairCost(p, patchCam[p], q, patchCam[q]);
                }
                return e;
            };
            // Unary data term: view score + local blur (gradient vs. sharpest candidate) + coverage
            // + cross-view photometric consensus (penalizes views occluded by unmodeled/glass foreground objects).
            std::vector<float> unary(nPatches * K, 10.0f);
            for (std::size_t pid = 0; pid < nPatches; ++pid) {
                float gBest = 0.0f, cMax = 0.0f;
                for (std::size_t k = 0; k < K; ++k) cMax = std::max(cMax, gradCnt[pid * K + k]);
                for (std::size_t k = 0; k < K; ++k) {
                    if (patchCands[pid][k] < 0 || gradCnt[pid * K + k] < 0.5f * cMax || gradCnt[pid * K + k] < 1.0f) continue;
                    gBest = std::max(gBest, gradSum[pid * K + k] / gradCnt[pid * K + k]);
                }
                std::array<float, kSeamCands> medDiff{};
                medDiff.fill(-1.0f);
                float minMed = std::numeric_limits<float>::infinity();
                int validConsensus = 0;
                for (std::size_t k = 0; k < K; ++k) {
                    if (patchCands[pid][k] < 0) continue;
                    std::vector<float> ds;
                    for (std::size_t j = 0; j < K; ++j) {
                        if (j == k || patchCands[pid][j] < 0) continue;
                        const float d = patchDiff[(pid * K + k) * K + j];
                        if (d >= 0.0f) ds.push_back(d);
                    }
                    if (ds.size() >= 2) {
                        const auto mid = ds.begin() + static_cast<std::ptrdiff_t>(ds.size() / 2);
                        std::nth_element(ds.begin(), mid, ds.end());
                        medDiff[k] = *mid;
                        minMed = std::min(minMed, *mid);
                        ++validConsensus;
                    }
                }
                for (std::size_t k = 0; k < K; ++k) {
                    if (patchCands[pid][k] < 0) continue;
                    const float cnt = gradCnt[pid * K + k];
                    const float g = cnt > 0.0f ? gradSum[pid * K + k] / cnt : 0.0f;
                    const double blur = gBest >= 3.0f ? std::clamp(1.0 - g / gBest, 0.0, 1.0) : 0.0;
                    const double vis = (cMax > 0.0f && cnt < 0.5f * cMax) ? 0.6 : 0.0;
                    const double outlier = (validConsensus >= 3 && medDiff[k] >= 0.0f)
                        ? std::clamp(static_cast<double>(medDiff[k] - minMed - 5.0f) / 14.0, 0.0, 2.5)
                        : 0.0;
                    unary[pid * K + k] = static_cast<float>(wData * (0.6 * patchCandData[pid][k] + 1.0 * blur + vis + outlier));
                }
            }
            gradSum.clear(); gradSum.shrink_to_fit(); gradCnt.clear(); gradCnt.shrink_to_fit();
            const auto unaryOf = [&](std::size_t p, int cam) -> double {
                const int k = candIndex(p, cam);
                return k < 0 ? 10.0 : unary[p * K + static_cast<std::size_t>(k)];
            };
            const double eBefore = totalEnergy();

            // Graph-cut alpha-expansion (Boykov-Veksler-Zabih) so that whole regions can move to
            // a sharper camera, which plain ICM cannot do once a large region is established.
            struct MaxFlow {
                struct Edge { int to; double cap; };
                std::vector<Edge> edges;
                std::vector<std::vector<int>> g;
                std::vector<int> level, it;
                explicit MaxFlow(int n) : g(static_cast<std::size_t>(n)), level(static_cast<std::size_t>(n)), it(static_cast<std::size_t>(n)) {}
                void add(int u, int v, double c, double rc = 0.0) {
                    g[static_cast<std::size_t>(u)].push_back(static_cast<int>(edges.size())); edges.push_back({v, c});
                    g[static_cast<std::size_t>(v)].push_back(static_cast<int>(edges.size())); edges.push_back({u, rc});
                }
                bool bfs(int s, int t) {
                    std::fill(level.begin(), level.end(), -1);
                    std::vector<int> q{s}; level[static_cast<std::size_t>(s)] = 0;
                    for (std::size_t h = 0; h < q.size(); ++h) {
                        const int u = q[h];
                        for (const int e : g[static_cast<std::size_t>(u)]) {
                            const auto& E = edges[static_cast<std::size_t>(e)];
                            if (E.cap > 1e-12 && level[static_cast<std::size_t>(E.to)] < 0) {
                                level[static_cast<std::size_t>(E.to)] = level[static_cast<std::size_t>(u)] + 1;
                                q.push_back(E.to);
                            }
                        }
                    }
                    return level[static_cast<std::size_t>(t)] >= 0;
                }
                double dfs(int u, int t, double f) {
                    if (u == t) return f;
                    for (int& i = it[static_cast<std::size_t>(u)]; i < static_cast<int>(g[static_cast<std::size_t>(u)].size()); ++i) {
                        const int e = g[static_cast<std::size_t>(u)][static_cast<std::size_t>(i)];
                        auto& E = edges[static_cast<std::size_t>(e)];
                        if (E.cap > 1e-12 && level[static_cast<std::size_t>(E.to)] == level[static_cast<std::size_t>(u)] + 1) {
                            const double d = dfs(E.to, t, std::min(f, E.cap));
                            if (d > 1e-12) {
                                E.cap -= d;
                                edges[static_cast<std::size_t>(e ^ 1)].cap += d;
                                return d;
                            }
                        }
                    }
                    return 0.0;
                }
                void run(int s, int t) {
                    while (bfs(s, t)) {
                        std::fill(it.begin(), it.end(), 0);
                        while (dfs(s, t, 1e30) > 1e-12) {}
                    }
                }
            };
            std::unordered_map<int, std::vector<std::size_t>> labelPatches;
            for (std::size_t p = 0; p < nPatches; ++p) {
                if (patchCam[p] < 0) continue;
                for (std::size_t k = 0; k < K; ++k)
                    if (patchCands[p][k] >= 0) labelPatches[patchCands[p][k]].push_back(p);
            }
            std::vector<std::pair<std::size_t, int>> labelOrder;
            for (const auto& [lab, v] : labelPatches) labelOrder.emplace_back(v.size(), lab);
            std::sort(labelOrder.begin(), labelOrder.end(), [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            std::vector<int> nodeOf(nPatches, -1);
            std::size_t acceptedMoves = 0;
            for (int sweep = 0; sweep < 4; ++sweep) {
                std::size_t sweepChanged = 0;
                for (const auto& [unusedSize, alpha] : labelOrder) {
                    (void)unusedSize;
                    std::vector<std::size_t> nodes;
                    for (const std::size_t p : labelPatches[alpha])
                        if (patchCam[p] != alpha) nodes.push_back(p);
                    if (nodes.empty()) continue;
                    for (std::size_t i = 0; i < nodes.size(); ++i) nodeOf[nodes[i]] = static_cast<int>(i);
                    const int n = static_cast<int>(nodes.size());
                    const int S = n, T = n + 1;
                    MaxFlow mf(n + 2);
                    std::vector<double> u0(static_cast<std::size_t>(n), 0.0), u1(static_cast<std::size_t>(n), 0.0);
                    for (int i = 0; i < n; ++i) {
                        const std::size_t p = nodes[static_cast<std::size_t>(i)];
                        const int lp = patchCam[p];
                        u0[static_cast<std::size_t>(i)] += unaryOf(p, lp);
                        u1[static_cast<std::size_t>(i)] += unaryOf(p, alpha);
                        for (const std::size_t q : adj[p]) {
                            if (patchCam[q] < 0) continue;
                            const int j = nodeOf[q];
                            if (j < 0) {
                                u0[static_cast<std::size_t>(i)] += pairCost(p, lp, q, patchCam[q]);
                                u1[static_cast<std::size_t>(i)] += pairCost(p, alpha, q, patchCam[q]);
                            } else if (q > p) {
                                const int lq = patchCam[q];
                                double A = pairCost(p, lp, q, lq);
                                const double B = pairCost(p, lp, q, alpha);
                                const double C = pairCost(p, alpha, q, lq);
                                if (A > B + C) A = B + C; // truncate non-submodular term
                                // E = A + (C-A) x_p + (0-C) x_q + (B+C-A) (1-x_p) x_q
                                u0[static_cast<std::size_t>(i)] += A;
                                u1[static_cast<std::size_t>(i)] += C;
                                u1[static_cast<std::size_t>(j)] += -C;
                                mf.add(i, j, B + C - A);
                            }
                        }
                    }
                    for (int i = 0; i < n; ++i) {
                        const double a0 = u0[static_cast<std::size_t>(i)], a1 = u1[static_cast<std::size_t>(i)];
                        const double m = std::min(a0, a1);
                        if (a1 - m > 0.0) mf.add(S, i, a1 - m);   // cut if x=1 (sink side)
                        if (a0 - m > 0.0) mf.add(i, T, a0 - m);   // cut if x=0 (source side)
                    }
                    mf.run(S, T);
                    mf.bfs(S, T); // residual reachability: level>=0 => source side (keep)
                    std::vector<std::pair<std::size_t, int>> changes;
                    for (int i = 0; i < n; ++i)
                        if (mf.level[static_cast<std::size_t>(i)] < 0) changes.emplace_back(nodes[static_cast<std::size_t>(i)], patchCam[nodes[static_cast<std::size_t>(i)]]);
                    if (!changes.empty()) {
                        // Exact local energy check (guards against truncated terms).
                        const auto localE = [&]() {
                            double e = 0.0;
                            for (const auto& [p, unusedOld] : changes) {
                                (void)unusedOld;
                                e += unaryOf(p, patchCam[p]);
                                for (const std::size_t q : adj[p]) {
                                    if (patchCam[q] < 0) continue;
                                    const bool qChanged = nodeOf[q] >= 0 && mf.level[static_cast<std::size_t>(nodeOf[q])] < 0;
                                    if (qChanged && q < p) continue;
                                    e += pairCost(p, patchCam[p], q, patchCam[q]);
                                }
                            }
                            return e;
                        };
                        const double before = localE();
                        for (const auto& c : changes) patchCam[c.first] = alpha;
                        const double after = localE();
                        if (after > before - 1e-9) {
                            for (const auto& c : changes) patchCam[c.first] = c.second;
                        } else {
                            sweepChanged += changes.size();
                            ++acceptedMoves;
                        }
                    }
                    for (const std::size_t p : nodes) nodeOf[p] = -1;
                }
                if (sweepChanged == 0) break;
            }
            const double eAfter = totalEnergy();
            std::cout << "RGB alpha-expansion: " << acceptedMoves << " accepted moves over "
                      << labelOrder.size() << " candidate cameras" << std::endl;
            // Rebuild seam list for colour leveling with the final labels.
            seams.clear();
            patchSeamLinks.clear();
            if (options.rgbSeamLeveling) {
                for (std::size_t p = 0; p < nPatches; ++p) {
                    if (patchCam[p] < 0) continue;
                    for (const std::size_t q : adj[p]) {
                        if (q > p && patchCam[q] >= 0 && patchCam[q] != patchCam[p]) {
                            const std::size_t sIdx = seams.size();
                            seams.push_back({p, q});
                            patchSeamLinks[p].push_back({sIdx, static_cast<std::size_t>(patchCam[q]), 1.0f});
                            patchSeamLinks[q].push_back({sIdx, static_cast<std::size_t>(patchCam[p]), -1.0f});
                        }
                    }
                }
            }
            std::cout << "RGB photo-consistent seam MRF: seam energy " << eBefore << " -> " << eAfter
                      << ", " << seams.size() << " camera seams" << std::endl;
            // Re-lock any new winning camera pairs introduced by alpha-expansion.
            alignSeamGraph();
        }

        // Pass 2: Sample crisp single-camera RGB per tile + measure exact dual-camera seam jumps.
        std::vector<std::array<std::vector<float>, 3>> seamDiffs(seams.size());
        std::vector<fs::path> rawTilePaths(colorGeometry.size());
        std::vector<fs::path> pidTilePaths(colorGeometry.size());
        std::vector<std::uint64_t> rawTileCounts(colorGeometry.size(), 0);
        std::uint64_t parallaxCleanedPoints = 0;
        for (std::size_t tileId = 0; tileId < colorGeometry.size(); ++tileId) {
            const auto& tile = colorGeometry[tileId];
            auto points = DiskVoxelFusion::readChunk(tile.path);
            if (options.rgbFromLidarGeometry && std::abs(options.mapVoxel - options.lidarMapVoxel) > 1e-7f)
                points = reduceVoxels(points, options.mapVoxel, true);
            std::vector<Vec3f> cellNormals;
            bool hasStoredViews = false;
            computeTileNormals(points, cellNormals, hasStoredViews);
            std::vector<std::size_t> ptPatchId(points.size());
            std::unordered_map<std::size_t, std::vector<std::size_t>> camPoints;
            for (std::size_t i = 0; i < points.size(); ++i) {
                const PatchKey k = makePatchKeyWithNormal(points[i], cellNormals.empty() ? nullptr : &cellNormals[i]);
                const std::size_t pid = patchToId.at(k);
                ptPatchId[i] = pid;
                if (patchCam[pid] >= 0) camPoints[static_cast<std::size_t>(patchCam[pid])].push_back(i);
            }
            std::vector<double> scores(points.size(), -1.0);
            std::vector<float> winDepths(points.size(), 0.0f);
            for (const auto& [camIdx, indices] : camPoints) {
                const auto& camera = cameras[camIdx];
                QImage image; double sharpness = 0;
                if (!cache.get(camera.image, image, sharpness))
                    throw std::runtime_error("cannot decode selected RGB keyframe");
                std::vector<float> depths;
                loadDepths(camera, depths);
                for (const std::size_t i : indices) {
                    auto& point = points[i];
                    const Vec3f world(point.x, point.y, point.z);
                    const Vec3f toward = camera.position - world;
                    const Vec3f origView(point.vx, point.vy, point.vz);
                    bool backFacing = false;
                    const double align = viewAlignment(toward, origView, backFacing);
                    if (backFacing) continue;
                    const Vec3f local = (camera.lidarFromWorld * Eigen::Vector4f(point.x, point.y, point.z, 1)).head<3>();
                    ImageProjection p;
                    if (!projectToImage(image, local, calibration, p)) continue;
                    if (options.rgbOcclusionCheck &&
                        !isVisibleInImage(p, depths, image.width(), image.height())) continue;
                    const double score = mapRgbViewScore(camera, p, calibration, align);
                    if (score <= 0.0) continue;
                    std::array<std::uint8_t, 3> rgb{};
                    if (!sampleRgbAt(image, p, rgb)) continue;
                    const double vig = mapRgbVignetteScale(camera, p, calibration);
                    scores[i] = score;
                    winDepths[i] = static_cast<float>(p.depth);
                    point.r = static_cast<float>(std::clamp(camera.colorGain[0] * (rgb[0] * vig) + camera.colorBias[0], 0.0, 255.0));
                    point.g = static_cast<float>(std::clamp(camera.colorGain[1] * (rgb[1] * vig) + camera.colorBias[1], 0.0, 255.0));
                    point.b = static_cast<float>(std::clamp(camera.colorGain[2] * (rgb[2] * vig) + camera.colorBias[2], 0.0, 255.0));
                    point.sourceImage = camera.sourceImage;
                    point.weight = static_cast<float>(score);
                }
            }
            // Fallback for locally occluded points whose patch winner could not see them.
            std::vector<std::size_t> missing;
            for (std::size_t i = 0; i < points.size(); ++i) {
                if (scores[i] < 0.0) missing.push_back(i);
            }
            if (!missing.empty()) {
                for (const std::size_t camIdx : tileVisibleCams[tileId]) {
                    const auto& camera = cameras[camIdx];
                    QImage image; double sharpness = 0;
                    if (!cache.get(camera.image, image, sharpness)) continue;
                    std::vector<float> depths;
                    loadDepths(camera, depths);
                    for (const std::size_t i : missing) {
                        auto& point = points[i];
                        const Vec3f world(point.x, point.y, point.z);
                        const Vec3f toward = camera.position - world;
                        const Vec3f origView(point.vx, point.vy, point.vz);
                        bool backFacing = false;
                        double align = viewAlignment(toward, origView, backFacing);
                        if (backFacing) continue;
                        if (!cellNormals.empty() && cellNormals[i].squaredNorm() > 0.5f) {
                            const float tNorm = toward.norm();
                            if (tNorm > 1e-6f) align = std::clamp(static_cast<double>(std::abs(toward.dot(cellNormals[i])) / tNorm), 0.0, 1.0);
                        }
                        const Vec3f local = (camera.lidarFromWorld * Eigen::Vector4f(point.x, point.y, point.z, 1)).head<3>();
                        ImageProjection p;
                        if (!projectToImage(image, local, calibration, p)) continue;
                        if (options.rgbOcclusionCheck &&
                            !isVisibleInImage(p, depths, image.width(), image.height())) continue;
                        const double score = mapRgbViewScore(camera, p, calibration, align);
                        if (score <= 0.0 || score <= scores[i]) continue;
                        std::array<std::uint8_t, 3> rgb{};
                        if (!sampleRgbAt(image, p, rgb)) continue;
                        const double vig = mapRgbVignetteScale(camera, p, calibration);
                        scores[i] = score;
                        winDepths[i] = static_cast<float>(p.depth);
                        point.r = static_cast<float>(std::clamp(camera.colorGain[0] * (rgb[0] * vig) + camera.colorBias[0], 0.0, 255.0));
                        point.g = static_cast<float>(std::clamp(camera.colorGain[1] * (rgb[1] * vig) + camera.colorBias[1], 0.0, 255.0));
                        point.b = static_cast<float>(std::clamp(camera.colorGain[2] * (rgb[2] * vig) + camera.colorBias[2], 0.0, 255.0));
                        point.sourceImage = camera.sourceImage;
                        point.weight = static_cast<float>(score);
                    }
                }
            }
            // Point-level multi-view parallax occluder rejection:
            // Thin/shiny/glass foreground objects (e.g. metal flagpoles, glass display cases,
            // cables) often have ZERO LiDAR points so no Z-buffer can block them. Because they
            // sit in front of the wall/floor, parallax shifts them across spatially separated
            // cameras: if >=3 baseline-separated views strongly agree on the background color
            // (consensusMAD < 12) while the winning view disagrees by >24, replace that point
            // with the best agreeing view. Real surface text has zero parallax and stays untouched.
            if (tileVisibleCams[tileId].size() >= 4 && !points.empty()) {
                std::vector<std::size_t> candRefs = tileVisibleCams[tileId];
                std::sort(candRefs.begin(), candRefs.end(), [&](std::size_t a, std::size_t b) {
                    const double qa = cameras[a].motionWeight * std::log1p(std::min(std::max(0.0, cameras[a].sharpness), 100.0));
                    const double qb = cameras[b].motionWeight * std::log1p(std::min(std::max(0.0, cameras[b].sharpness), 100.0));
                    return qa > qb;
                });
                std::vector<std::size_t> refCams;
                refCams.reserve(18);
                for (const std::size_t c : candRefs) {
                    bool farEnough = true;
                    for (const std::size_t prev : refCams) {
                        if ((cameras[c].position - cameras[prev].position).squaredNorm() < 0.30f * 0.30f) {
                            farEnough = false;
                            break;
                        }
                    }
                    if (farEnough) {
                        refCams.push_back(c);
                        if (refCams.size() >= 18) break;
                    }
                }
                if (refCams.size() >= 3) {
                    constexpr std::size_t kMaxRefObs = 9;
                    struct RefObs { float r{}, g{}, b{}, sc{}; std::uint32_t src{}; };
                    std::vector<RefObs> refBuf(points.size() * kMaxRefObs);
                    std::vector<std::uint8_t> refCnt(points.size(), 0);
                    for (const std::size_t refIdx : refCams) {
                        const auto& camera = cameras[refIdx];
                        QImage image; double sharpness = 0;
                        if (!cache.get(camera.image, image, sharpness)) continue;
                        std::vector<float> depths;
                        loadDepths(camera, depths);
                        for (std::size_t i = 0; i < points.size(); ++i) {
                            if (scores[i] < 0.0 || refCnt[i] >= kMaxRefObs) continue;
                            const int winCam = patchCam[ptPatchId[i]];
                            if (winCam >= 0 &&
                                (camera.position - cameras[static_cast<std::size_t>(winCam)].position).squaredNorm() < 0.30f * 0.30f) {
                                continue;
                            }
                            const auto& point = points[i];
                            const Vec3f world(point.x, point.y, point.z);
                            const Vec3f toward = camera.position - world;
                            const Vec3f origView(point.vx, point.vy, point.vz);
                            bool backFacing = false;
                            double align = viewAlignment(toward, origView, backFacing);
                            if (backFacing) continue;
                            if (!cellNormals.empty() && cellNormals[i].squaredNorm() > 0.5f) {
                                const float tNorm = toward.norm();
                                if (tNorm > 1e-6f) align = std::clamp(static_cast<double>(std::abs(toward.dot(cellNormals[i])) / tNorm), 0.0, 1.0);
                            }
                            if (align < 0.25) continue;
                            const Vec3f local = (camera.lidarFromWorld * Eigen::Vector4f(point.x, point.y, point.z, 1)).head<3>();
                            ImageProjection p;
                            if (!projectToImage(image, local, calibration, p)) continue;
                            // Never let a distant lower-resolution camera outvote a sharp close-up view
                            // (protects fine surface text from being eroded by far-away blurred frames).
                            if (winDepths[i] > 0.2f && p.depth > static_cast<double>(winDepths[i]) * 1.45) continue;
                            const double edge = std::min({p.u, p.v, image.width() - 1.0 - p.u, image.height() - 1.0 - p.v});
                            if (edge < 14.0) continue;
                            if (options.rgbOcclusionCheck &&
                                !isVisibleInImage(p, depths, image.width(), image.height())) continue;
                            std::array<std::uint8_t, 3> rgb{};
                            if (!sampleRgbAt(image, p, rgb)) continue;
                            const double vig = mapRgbVignetteScale(camera, p, calibration);
                            const double sc = mapRgbViewScore(camera, p, calibration, align);
                            if (sc <= 0.0) continue;
                            const std::uint8_t slot = refCnt[i]++;
                            refBuf[i * kMaxRefObs + slot] = {
                                static_cast<float>(std::clamp(camera.colorGain[0] * (rgb[0] * vig) + camera.colorBias[0], 0.0, 255.0)),
                                static_cast<float>(std::clamp(camera.colorGain[1] * (rgb[1] * vig) + camera.colorBias[1], 0.0, 255.0)),
                                static_cast<float>(std::clamp(camera.colorGain[2] * (rgb[2] * vig) + camera.colorBias[2], 0.0, 255.0)),
                                static_cast<float>(sc),
                                camera.sourceImage
                            };
                        }
                    }
                    auto smallMedian = [](float* arr, int n) -> float {
                        std::sort(arr, arr + n);
                        return arr[n / 2];
                    };
                    for (std::size_t i = 0; i < points.size(); ++i) {
                        const int cnt = refCnt[i];
                        if (cnt < 3) continue;
                        const RefObs* obs = &refBuf[i * kMaxRefObs];
                        float rs[kMaxRefObs], gs[kMaxRefObs], bs[kMaxRefObs];
                        for (int k = 0; k < cnt; ++k) { rs[k] = obs[k].r; gs[k] = obs[k].g; bs[k] = obs[k].b; }
                        const float mr = smallMedian(rs, cnt);
                        const float mg = smallMedian(gs, cnt);
                        const float mb = smallMedian(bs, cnt);
                        float devs[kMaxRefObs];
                        for (int k = 0; k < cnt; ++k) {
                            devs[k] = std::max({std::abs(obs[k].r - mr), std::abs(obs[k].g - mg), std::abs(obs[k].b - mb)});
                        }
                        const float consensusMAD = smallMedian(devs, cnt);
                        if (consensusMAD >= 11.0f) continue;
                        auto& pt = points[i];
                        const float ownDiff = std::max({std::abs(pt.r - mr), std::abs(pt.g - mg), std::abs(pt.b - mb)});
                        if (ownDiff <= 22.0f) continue;
                        int bestK = -1;
                        float bestSc = -1.0f;
                        for (int k = 0; k < cnt; ++k) {
                            const float d = std::max({std::abs(obs[k].r - mr), std::abs(obs[k].g - mg), std::abs(obs[k].b - mb)});
                            if (d <= 16.0f && obs[k].sc > bestSc) {
                                bestSc = obs[k].sc;
                                bestK = k;
                            }
                        }
                        if (bestK >= 0) {
                            pt.r = obs[bestK].r;
                            pt.g = obs[bestK].g;
                            pt.b = obs[bestK].b;
                            pt.sourceImage = obs[bestK].src;
                            ++parallaxCleanedPoints;
                        }
                    }
                }
            }
            // Measure dual-camera same-point seam color differences for seam-leveling.
            if (options.rgbSeamLeveling && !seams.empty()) {
                struct SeamQuery { std::size_t ptIdx{}; std::size_t seamIdx{}; float sign{}; };
                std::unordered_map<std::size_t, std::vector<SeamQuery>> partnerQueries;
                for (std::size_t i = 0; i < points.size(); ++i) {
                    if (scores[i] < 0.0) continue;
                    const auto lit = patchSeamLinks.find(ptPatchId[i]);
                    if (lit == patchSeamLinks.end()) continue;
                    for (const auto& link : lit->second) {
                        if (seamDiffs[link.seamIdx][0].size() >= 64) continue;
                        partnerQueries[link.partnerCam].push_back({i, link.seamIdx, link.sign});
                    }
                }
                for (const auto& [partnerCam, queries] : partnerQueries) {
                    const auto& camera = cameras[partnerCam];
                    QImage image; double sharpness = 0;
                    if (!cache.get(camera.image, image, sharpness)) continue;
                    std::vector<float> depths;
                    loadDepths(camera, depths);
                    for (const auto& q : queries) {
                        if (seamDiffs[q.seamIdx][0].size() >= 64) continue;
                        const auto& point = points[q.ptIdx];
                        const Vec3f local = (camera.lidarFromWorld * Eigen::Vector4f(point.x, point.y, point.z, 1)).head<3>();
                        ImageProjection p;
                        if (!projectToImage(image, local, calibration, p)) continue;
                        if (options.rgbOcclusionCheck &&
                            !isVisibleInImage(p, depths, image.width(), image.height())) continue;
                        std::array<std::uint8_t, 3> rgb{};
                        if (!sampleRgbAt(image, p, rgb)) continue;
                        const double vig = mapRgbVignetteScale(camera, p, calibration);
                        const float pr[3] = {
                            static_cast<float>(std::clamp(camera.colorGain[0] * (rgb[0] * vig) + camera.colorBias[0], 0.0, 255.0)),
                            static_cast<float>(std::clamp(camera.colorGain[1] * (rgb[1] * vig) + camera.colorBias[1], 0.0, 255.0)),
                            static_cast<float>(std::clamp(camera.colorGain[2] * (rgb[2] * vig) + camera.colorBias[2], 0.0, 255.0))
                        };
                        const float own[3] = {point.r, point.g, point.b};
                        for (int c = 0; c < 3; ++c) {
                            seamDiffs[q.seamIdx][c].push_back(q.sign * (pr[c] - own[c]));
                        }
                    }
                }
            }
            std::vector<WeightedPoint> colored;
            std::vector<std::uint32_t> coloredPids;
            colored.reserve(points.size());
            coloredPids.reserve(points.size());
            for (std::size_t i = 0; i < points.size(); ++i) {
                if (scores[i] < 0.0) { ++stats.mapReprojectionUnseen; continue; }
                colored.push_back(points[i]);
                coloredPids.push_back(static_cast<std::uint32_t>(ptPatchId[i]));
                ++stats.sourceImagePoints[points[i].sourceImage];
            }
            rawTilePaths[tileId] = scratch / ("raw_reproj_" + std::to_string(tileId) + ".vxf");
            pidTilePaths[tileId] = scratch / ("raw_reproj_pid_" + std::to_string(tileId) + ".bin");
            DiskVoxelFusion::writeStandaloneChunk(rawTilePaths[tileId], colored);
            rawTileCounts[tileId] = static_cast<std::uint64_t>(colored.size());
            if (options.rgbSeamLeveling && !seams.empty()) {
                std::ofstream pidOut(pidTilePaths[tileId], std::ios::binary | std::ios::trunc);
                if (!coloredPids.empty()) {
                    pidOut.write(reinterpret_cast<const char*>(coloredPids.data()),
                                 static_cast<std::streamsize>(coloredPids.size() * sizeof(std::uint32_t)));
                }
            }
            if (tileId == 0 || (tileId + 1) % 25 == 0 || tileId + 1 == colorGeometry.size())
                std::cout << "RGB single-view sampling tile " << tileId + 1 << '/' << colorGeometry.size() << std::endl;
        }
        if (parallaxCleanedPoints > 0) {
            std::cout << "RGB multi-view parallax occluder filter: cleaned " << parallaxCleanedPoints
                      << " unmodeled-foreground points" << std::endl;
        }

        // Global 3D Patch Laplacian Seam-Leveling Solve (zero-mean, zero blur!).
        std::vector<std::array<double, 3>> deltaPatch(nPatches, {0.0, 0.0, 0.0});
        bool leveled = false;
        if (options.rgbSeamLeveling && !seams.empty() && nPatches > 0) {
            std::vector<Eigen::Triplet<double>> triplets;
            triplets.reserve(nPatches * 8 + seams.size() * 4);
            std::array<Eigen::VectorXd, 3> rhs = {
                Eigen::VectorXd::Zero(static_cast<Eigen::Index>(nPatches)),
                Eigen::VectorXd::Zero(static_cast<Eigen::Index>(nPatches)),
                Eigen::VectorXd::Zero(static_cast<Eigen::Index>(nPatches))
            };
            constexpr double wSmooth = 1.0;
            for (std::size_t p = 0; p < nPatches; ++p) {
                if (patchCam[p] < 0) continue;
                for (const std::size_t q : adj[p]) {
                    if (q > p && patchCam[q] == patchCam[p]) {
                        const int pi = static_cast<int>(p), qi = static_cast<int>(q);
                        triplets.emplace_back(pi, pi, wSmooth);
                        triplets.emplace_back(qi, qi, wSmooth);
                        triplets.emplace_back(pi, qi, -wSmooth);
                        triplets.emplace_back(qi, pi, -wSmooth);
                    }
                }
            }
            std::size_t measuredSeams = 0;
            constexpr double wSeam = 12.0;
            for (std::size_t s = 0; s < seams.size(); ++s) {
                if (seamDiffs[s][0].size() < 5) continue;
                ++measuredSeams;
                const int pi = static_cast<int>(seams[s].p), qi = static_cast<int>(seams[s].q);
                triplets.emplace_back(pi, pi, wSeam);
                triplets.emplace_back(qi, qi, wSeam);
                triplets.emplace_back(pi, qi, -wSeam);
                triplets.emplace_back(qi, pi, -wSeam);
                for (int c = 0; c < 3; ++c) {
                    auto& vec = seamDiffs[s][c];
                    const auto mid = vec.begin() + static_cast<std::ptrdiff_t>(vec.size() / 2);
                    std::nth_element(vec.begin(), mid, vec.end());
                    const double delta = std::clamp(static_cast<double>(*mid), -80.0, 80.0);
                    rhs[c][pi] += wSeam * delta;
                    rhs[c][qi] -= wSeam * delta;
                }
            }
            constexpr double lam0 = 0.02;
            for (std::size_t p = 0; p < nPatches; ++p) {
                triplets.emplace_back(static_cast<int>(p), static_cast<int>(p), lam0);
            }
            if (measuredSeams > 0) {
                Eigen::SparseMatrix<double> L(static_cast<Eigen::Index>(nPatches), static_cast<Eigen::Index>(nPatches));
                L.setFromTriplets(triplets.begin(), triplets.end());
                Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
                solver.compute(L);
                if (solver.info() == Eigen::Success) {
                    for (int c = 0; c < 3; ++c) {
                        Eigen::VectorXd sol = solver.solve(rhs[c]);
                        if (solver.info() != Eigen::Success || !sol.allFinite()) continue;
                        double sum = 0.0; std::size_t activeCount = 0;
                        for (std::size_t p = 0; p < nPatches; ++p) {
                            if (patchCam[p] >= 0) { sum += sol[static_cast<Eigen::Index>(p)]; ++activeCount; }
                        }
                        const double mean = activeCount > 0 ? sum / static_cast<double>(activeCount) : 0.0;
                        for (std::size_t p = 0; p < nPatches; ++p) {
                            if (patchCam[p] >= 0) {
                                deltaPatch[p][c] = std::clamp(sol[static_cast<Eigen::Index>(p)] - mean, -65.0, 65.0);
                            }
                        }
                    }
                    leveled = true;
                    std::cout << "RGB 3D Laplacian seam-leveling: solved across " << measuredSeams
                              << '/' << seams.size() << " dual-view seams" << std::endl;
                }
            }
        }

        // Pass 3: Apply trilinearly interpolated same-camera low-frequency offset & publish.
        const bool debugLabels = std::getenv("OFFLINE_RGB_DEBUG_LABELS") != nullptr;
        std::vector<DiskVoxelFusion::SpatialChunk> labelTiles;
        std::uint64_t labelCount = 0;
        for (std::size_t tileId = 0; tileId < colorGeometry.size(); ++tileId) {
            const auto& tile = colorGeometry[tileId];
            if (!leveled) {
                coloredTiles.push_back({tile.key, rawTilePaths[tileId], rawTileCounts[tileId]});
                stats.afterSurface += rawTileCounts[tileId];
                std::error_code ec;
                fs::remove(pidTilePaths[tileId], ec);
                continue;
            }
            auto colored = DiskVoxelFusion::readChunk(rawTilePaths[tileId]);
            std::vector<std::uint32_t> coloredPids(colored.size());
            if (!colored.empty()) {
                std::ifstream pidIn(pidTilePaths[tileId], std::ios::binary);
                pidIn.read(reinterpret_cast<char*>(coloredPids.data()),
                           static_cast<std::streamsize>(coloredPids.size() * sizeof(std::uint32_t)));
            }
            for (std::size_t i = 0; i < colored.size(); ++i) {
                auto& pt = colored[i];
                const std::size_t pid = coloredPids[i];
                const PatchKey& pk = idToPatch[pid];
                const int cam = patchCam[pid];
                double d[3] = {0.0, 0.0, 0.0};
                double wSum = 0.0;
                if (cam >= 0) {
                    for (int dx = -1; dx <= 1; ++dx)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dz = -1; dz <= 1; ++dz) {
                                const auto it = patchToId.find({pk.x + dx, pk.y + dy, pk.z + dz, pk.dir});
                                if (it == patchToId.end() || patchCam[it->second] != cam || !normalsCompatible(pid, it->second)) continue;
                                const double cx = (static_cast<double>(pk.x + dx) + 0.5) * patchSize;
                                const double cy = (static_cast<double>(pk.y + dy) + 0.5) * patchSize;
                                const double cz = (static_cast<double>(pk.z + dz) + 0.5) * patchSize;
                                const double wx = std::max(0.0, 1.0 - std::abs(pt.x - cx) / patchSize);
                                const double wy = std::max(0.0, 1.0 - std::abs(pt.y - cy) / patchSize);
                                const double wz = std::max(0.0, 1.0 - std::abs(pt.z - cz) / patchSize);
                                const double w = wx * wy * wz;
                                if (w <= 0.0) continue;
                                const auto& dp = deltaPatch[it->second];
                                d[0] += w * dp[0]; d[1] += w * dp[1]; d[2] += w * dp[2];
                                wSum += w;
                            }
                }
                if (wSum > 1e-8) {
                    d[0] /= wSum; d[1] /= wSum; d[2] /= wSum;
                } else {
                    d[0] = deltaPatch[pid][0]; d[1] = deltaPatch[pid][1]; d[2] = deltaPatch[pid][2];
                }
                pt.r = static_cast<float>(std::clamp(static_cast<double>(pt.r) + d[0], 0.0, 255.0));
                pt.g = static_cast<float>(std::clamp(static_cast<double>(pt.g) + d[1], 0.0, 255.0));
                pt.b = static_cast<float>(std::clamp(static_cast<double>(pt.b) + d[2], 0.0, 255.0));
            }
            const fs::path finalPath = scratch / ("reprojected_" + std::to_string(tileId) + ".vxf");
            DiskVoxelFusion::writeStandaloneChunk(finalPath, colored);
            coloredTiles.push_back({tile.key, finalPath, static_cast<std::uint64_t>(colored.size())});
            stats.afterSurface += colored.size();
            if (debugLabels) {
                auto lab = colored;
                for (std::size_t i = 0; i < lab.size(); ++i) {
                    const int cam = patchCam[coloredPids[i]];
                    const std::uint32_t h = static_cast<std::uint32_t>(cam + 1) * 2654435761u;
                    lab[i].r = static_cast<float>(40 + (h & 0xff) % 200);
                    lab[i].g = static_cast<float>(40 + ((h >> 8) & 0xff) % 200);
                    lab[i].b = static_cast<float>(40 + ((h >> 16) & 0xff) % 200);
                }
                const fs::path labPath = scratch / ("labels_" + std::to_string(tileId) + ".vxf");
                DiskVoxelFusion::writeStandaloneChunk(labPath, lab);
                labelTiles.push_back({tile.key, labPath, static_cast<std::uint64_t>(lab.size())});
                labelCount += lab.size();
            }
            std::error_code ec;
            fs::remove(rawTilePaths[tileId], ec);
            fs::remove(pidTilePaths[tileId], ec);
        }
        writePlyChunksAtomic(options.output, coloredTiles, stats.afterSurface, options.exportNormals, options.normalRadius);
        if (debugLabels && !labelTiles.empty()) {
            fs::path labOut = options.output;
            labOut.replace_filename(options.output.stem().string() + "_labels.ply");
            writePlyChunksAtomic(labOut, labelTiles, labelCount, false, options.normalRadius);
            for (const auto& t : labelTiles) fs::remove(t.path);
        }
        for (const auto& tile : coloredTiles) fs::remove(tile.path);
        for (const auto& camera : cameras) fs::remove(camera.depth);
        std::cout << "final-map RGB reprojection: " << stats.afterSurface << " colored; "
                  << stats.mapReprojectionUnseen << " without a visible colour view; "
                  << stats.mapReprojectionOccludedTests << " occluded projections rejected" << std::endl;
        return;
    }

    for(std::size_t tileId=0;tileId<colorGeometry.size();++tileId) {
        const auto& tile=colorGeometry[tileId];auto points=DiskVoxelFusion::readChunk(tile.path);
        if(options.rgbFromLidarGeometry && std::abs(options.mapVoxel-options.lidarMapVoxel)>1e-7f)
            points=reduceVoxels(points,options.mapVoxel,true);
        // When recoloring from an external PLY without stored observation views,
        // estimate unsigned local surface normals on 0.08 m cells so grazing
        // floor/wall angles are still properly downweighted.
        std::vector<Vec3f> cellNormals;
        bool hasStoredViews = false;
        for (std::size_t i = 0; i < std::min<std::size_t>(points.size(), 256); ++i) {
            if (Vec3f(points[i].vx, points[i].vy, points[i].vz).squaredNorm() > 0.04f) {
                hasStoredViews = true;
                break;
            }
        }
        if (!hasStoredViews && !options.rgbDirectColor) {
            struct CellAcc {
                int count{};
                Eigen::Vector3d mean = Eigen::Vector3d::Zero();
                Eigen::Matrix3d second = Eigen::Matrix3d::Zero();
            };
            constexpr double normalCell = 0.08;
            std::unordered_map<VoxelKey, CellAcc, VoxelHash> accs;
            std::vector<VoxelKey> keys(points.size());
            for (std::size_t i = 0; i < points.size(); ++i) {
                const VoxelKey k{static_cast<std::int64_t>(std::floor(points[i].x / normalCell)),
                                 static_cast<std::int64_t>(std::floor(points[i].y / normalCell)),
                                 static_cast<std::int64_t>(std::floor(points[i].z / normalCell))};
                keys[i] = k;
                auto& a = accs[k];
                const Eigen::Vector3d p(points[i].x, points[i].y, points[i].z);
                ++a.count;
                a.mean += p;
                a.second += p * p.transpose();
            }
            std::unordered_map<VoxelKey, Vec3f, VoxelHash> normals;
            normals.reserve(accs.size());
            for (const auto& [k, a] : accs) {
                if (a.count < 5) continue;
                const Eigen::Vector3d m = a.mean / a.count;
                const Eigen::Matrix3d cov = a.second / a.count - m * m.transpose();
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov);
                if (es.info() == Eigen::Success && es.eigenvalues()[2] > 1e-6 &&
                    es.eigenvalues()[0] < 0.25 * es.eigenvalues()[1]) {
                    normals.emplace(k, es.eigenvectors().col(0).normalized().cast<float>());
                }
            }
            cellNormals.assign(points.size(), Vec3f::Zero());
            for (std::size_t i = 0; i < points.size(); ++i) {
                const auto it = normals.find(keys[i]);
                if (it != normals.end()) cellNormals[i] = it->second;
            }
        }
        const auto effectiveAlignment = [&](std::size_t i, const Vec3f& toward,
                                            const Vec3f& originalView, bool& backFacing) -> double {
            const double align = viewAlignment(toward, originalView, backFacing);
            if (!cellNormals.empty() && !backFacing) {
                const Vec3f& n = cellNormals[i];
                if (n.squaredNorm() > 0.5f) {
                    const float tNorm = toward.norm();
                    if (tNorm > 1e-6f) {
                        return std::clamp(static_cast<double>(std::abs(toward.dot(n)) / tNorm), 0.0, 1.0);
                    }
                }
            }
            return align;
        };
        std::vector<double> scores(points.size(),-1.0);
        stats.mapReprojectionCandidates+=points.size();
        if (!options.rgbDirectColor && options.rgbMultiViewBlend) {
            struct TopObs {
                double score{-1.0};
                float r{}, g{}, b{};
                std::uint32_t sourceImage{};
            };
            constexpr int kTopK = 4;
            std::vector<std::array<TopObs, kTopK>> topK(points.size());
            std::vector<int> topCount(points.size(), 0);
            for (const auto& camera : cameras) {
                if (!rgbCameraSeesTile(camera, tile.key, options.denoiseTileSize, calibration)) continue;
                QImage image; double sharpness = 0;
                if (!cache.get(camera.image, image, sharpness))
                    throw std::runtime_error("cannot decode selected RGB keyframe");
                std::vector<float> depths;
                loadDepths(camera, depths);
                for (std::size_t i = 0; i < points.size(); ++i) {
                    const auto& point = points[i];
                    const Vec3f world(point.x, point.y, point.z);
                    const Vec3f toward = camera.position - world;
                    const Vec3f originalView(point.vx, point.vy, point.vz);
                    bool backFacing = false;
                    const double align = effectiveAlignment(i, toward, originalView, backFacing);
                    if (backFacing) continue;
                    const Vec3f local = (camera.lidarFromWorld * Eigen::Vector4f(point.x, point.y, point.z, 1)).head<3>();
                    ImageProjection p;
                    if (!projectToImage(image, local, calibration, p)) continue;
                    if (options.rgbOcclusionCheck &&
                        !isVisibleInImage(p, depths, image.width(), image.height())) {
                        ++stats.mapReprojectionOccludedTests;
                        continue;
                    }
                    const double score = mapRgbViewScore(camera, p, calibration, align);
                    if (score <= 0.0) continue;
                    auto& arr = topK[i];
                    int& cnt = topCount[i];
                    if (cnt == kTopK && score <= arr[kTopK - 1].score) continue;
                    std::array<std::uint8_t, 3> rgb{};
                    if (!sampleRgbAt(image, p, rgb)) continue;
                    TopObs obs{
                        score,
                        static_cast<float>(std::clamp(camera.colorGain[0] * rgb[0] + camera.colorBias[0], 0.0, 255.0)),
                        static_cast<float>(std::clamp(camera.colorGain[1] * rgb[1] + camera.colorBias[1], 0.0, 255.0)),
                        static_cast<float>(std::clamp(camera.colorGain[2] * rgb[2] + camera.colorBias[2], 0.0, 255.0)),
                        camera.sourceImage
                    };
                    int pos = cnt < kTopK ? cnt++ : kTopK - 1;
                    while (pos > 0 && obs.score > arr[pos - 1].score) {
                        arr[pos] = arr[pos - 1];
                        --pos;
                    }
                    arr[pos] = obs;
                }
            }
            for (std::size_t i = 0; i < points.size(); ++i) {
                const int cnt = topCount[i];
                if (cnt <= 0) continue;
                const auto& arr = topK[i];
                const auto& best = arr[0];
                double sr = 0.0, sg = 0.0, sb = 0.0, sw = 0.0;
                for (int k = 0; k < cnt; ++k) {
                    const auto& o = arr[k];
                    if (k > 0) {
                        if (o.score < 0.45 * best.score) break;
                        const float maxDiff = std::max({std::abs(o.r - best.r),
                                                        std::abs(o.g - best.g),
                                                        std::abs(o.b - best.b)});
                        if (maxDiff > 55.0f) continue; // reject specular/glare outliers
                    }
                    const double ratio = o.score / best.score;
                    const double w = ratio * ratio * ratio * ratio; // sharp power-4 blend
                    sr += w * o.r; sg += w * o.g; sb += w * o.b; sw += w;
                }
                if (sw > 0.0) {
                    scores[i] = best.score;
                    points[i].r = static_cast<float>(std::clamp(sr / sw, 0.0, 255.0));
                    points[i].g = static_cast<float>(std::clamp(sg / sw, 0.0, 255.0));
                    points[i].b = static_cast<float>(std::clamp(sb / sw, 0.0, 255.0));
                    points[i].sourceImage = best.sourceImage;
                    points[i].weight = static_cast<float>(best.score);
                }
            }
        } else if (!options.rgbDirectColor && options.rgbPatchConsistency) {
            std::vector<PatchKey> pointPatches(points.size());
            for (std::size_t i = 0; i < points.size(); ++i) pointPatches[i] = makePatchKey(points[i]);
            std::unordered_map<PatchKey, std::unordered_map<std::size_t, double>, PatchHash> patchScores;
            std::vector<int> fallbackCam(points.size(), -1);
            std::vector<double> fallbackScore(points.size(), -1.0);
            for (std::size_t camIdx = 0; camIdx < cameras.size(); ++camIdx) {
                const auto& camera = cameras[camIdx];
                if (!rgbCameraSeesTile(camera, tile.key, options.denoiseTileSize, calibration)) continue;
                std::vector<float> depths;
                loadDepths(camera, depths);
                for (std::size_t i = 0; i < points.size(); ++i) {
                    const auto& point = points[i];
                    const Vec3f world(point.x, point.y, point.z);
                    const Vec3f toward = camera.position - world;
                    const Vec3f originalView(point.vx, point.vy, point.vz);
                    bool backFacing = false;
                    const double align = viewAlignment(toward, originalView, backFacing);
                    if (backFacing) continue;
                    const Vec3f local = (camera.lidarFromWorld * Eigen::Vector4f(point.x, point.y, point.z, 1)).head<3>();
                    ImageProjection p;
                    if (!projectToImage(dimensions, local, calibration, p)) continue;
                    if (options.rgbOcclusionCheck &&
                        !isVisibleInImage(p, depths, calibration.imageWidth, calibration.imageHeight)) {
                        ++stats.mapReprojectionOccludedTests;
                        continue;
                    }
                    const double score = mapRgbViewScore(camera, p, calibration, align);
                    if (score <= 0.0) continue;
                    patchScores[pointPatches[i]][camIdx] += score;
                    if (score > fallbackScore[i]) {
                        fallbackScore[i] = score;
                        fallbackCam[i] = static_cast<int>(camIdx);
                    }
                }
            }
            std::unordered_map<PatchKey, std::size_t, PatchHash> patchWinner;
            patchWinner.reserve(patchScores.size());
            for (const auto& [key, camMap] : patchScores) {
                std::size_t bestCam = 0;
                double bestSum = -1.0;
                for (const auto& [camIdx, sum] : camMap) {
                    if (sum > bestSum || (sum == bestSum && camIdx < bestCam)) {
                        bestSum = sum;
                        bestCam = camIdx;
                    }
                }
                if (bestSum > 0.0) patchWinner.emplace(key, bestCam);
            }
            std::unordered_map<std::size_t, std::vector<std::size_t>> winnerPoints;
            for (std::size_t i = 0; i < points.size(); ++i) {
                const auto it = patchWinner.find(pointPatches[i]);
                if (it != patchWinner.end()) winnerPoints[it->second].push_back(i);
            }
            const auto applyCameraToPoints = [&](std::size_t camIdx, const std::vector<std::size_t>& indices) {
                if (indices.empty()) return;
                const auto& camera = cameras[camIdx];
                QImage image; double sharpness = 0;
                if (!cache.get(camera.image, image, sharpness))
                    throw std::runtime_error("cannot decode selected RGB keyframe");
                std::vector<float> depths;
                loadDepths(camera, depths);
                for (const std::size_t i : indices) {
                    if (scores[i] >= 0.0) continue;
                    auto& point = points[i];
                    const Vec3f world(point.x, point.y, point.z);
                    const Vec3f toward = camera.position - world;
                    const Vec3f originalView(point.vx, point.vy, point.vz);
                    bool backFacing = false;
                    const double align = viewAlignment(toward, originalView, backFacing);
                    if (backFacing) continue;
                    const Vec3f local = (camera.lidarFromWorld * Eigen::Vector4f(point.x, point.y, point.z, 1)).head<3>();
                    ImageProjection p;
                    if (!projectToImage(image, local, calibration, p)) continue;
                    if (options.rgbOcclusionCheck &&
                        !isVisibleInImage(p, depths, image.width(), image.height())) continue;
                    const double score = mapRgbViewScore(camera, p, calibration, align);
                    if (score <= 0.0) continue;
                    std::array<std::uint8_t, 3> rgb{};
                    if (!sampleRgbAt(image, p, rgb)) continue;
                    scores[i] = score;
                    point.r = static_cast<float>(std::clamp(camera.colorGain[0] * rgb[0] + camera.colorBias[0], 0., 255.));
                    point.g = static_cast<float>(std::clamp(camera.colorGain[1] * rgb[1] + camera.colorBias[1], 0., 255.));
                    point.b = static_cast<float>(std::clamp(camera.colorGain[2] * rgb[2] + camera.colorBias[2], 0., 255.));
                    point.sourceImage = camera.sourceImage;
                    point.weight = static_cast<float>(score);
                }
            };
            for (const auto& [camIdx, indices] : winnerPoints) applyCameraToPoints(camIdx, indices);
            std::unordered_map<std::size_t, std::vector<std::size_t>> fallbackGroups;
            for (std::size_t i = 0; i < points.size(); ++i) {
                if (scores[i] < 0.0 && fallbackCam[i] >= 0) {
                    fallbackGroups[static_cast<std::size_t>(fallbackCam[i])].push_back(i);
                }
            }
            for (const auto& [camIdx, indices] : fallbackGroups) applyCameraToPoints(camIdx, indices);
        } else {
            std::vector<std::uint32_t> pairedImages;
            if(options.rgbDirectColor) {
                pairedImages.reserve(points.size());
                for(const auto& point:points) pairedImages.push_back(point.sourceImage);
            }
            for(const auto& camera:cameras) {
                if(!rgbCameraSeesTile(camera,tile.key,options.denoiseTileSize,calibration)) continue;
                QImage image;double sharpness=0;
                if(!cache.get(camera.image,image,sharpness)) throw std::runtime_error("cannot decode selected RGB keyframe");
                std::vector<float> depths;
                loadDepths(camera, depths);
                for(std::size_t i=0;i<points.size();++i) {
                    auto& point=points[i];
                    if(options.rgbDirectColor && scores[i]>=2.) continue;
                    const Vec3f world(point.x,point.y,point.z);
                    const Vec3f toward=camera.position-world;
                    const Vec3f originalView(point.vx,point.vy,point.vz);
                    bool backFacing = false;
                    const double align = viewAlignment(toward, originalView, backFacing);
                    if(!options.rgbDirectColor && backFacing) continue;
                    const Vec3f local=(camera.lidarFromWorld*Eigen::Vector4f(point.x,point.y,point.z,1)).head<3>();
                    ImageProjection p;
                    if(!projectToImage(image,local,calibration,p)) continue;
                    if(options.rgbOcclusionCheck && !isVisibleInImage(p,depths,image.width(),image.height())) {
                        ++stats.mapReprojectionOccludedTests;continue;
                    }
                    // Keep a valid per-point pairing. Otherwise compare compatible
                    // viewpoints rather than allowing image iteration order to win.
                    const double score=options.rgbDirectColor ?
                        (camera.sourceImage==pairedImages[i] ? 2. : directRgbFallbackScore(p,calibration,toward,originalView)) :
                        mapRgbViewScore(camera,p,calibration,align);
                    if(score<=0) continue;
                    if(score<=scores[i]) continue;
                    std::array<std::uint8_t,3> rgb{};
                    if(!sampleRgbAt(image,p,rgb)) continue;
                    scores[i]=score;
                    point.r=options.rgbDirectColor ? rgb[0] : static_cast<float>(std::clamp(camera.colorGain[0]*rgb[0]+camera.colorBias[0],0.,255.));
                    point.g=options.rgbDirectColor ? rgb[1] : static_cast<float>(std::clamp(camera.colorGain[1]*rgb[1]+camera.colorBias[1],0.,255.));
                    point.b=options.rgbDirectColor ? rgb[2] : static_cast<float>(std::clamp(camera.colorGain[2]*rgb[2]+camera.colorBias[2],0.,255.));
                    point.sourceImage=camera.sourceImage;point.weight=static_cast<float>(score);
                }
            }
        }
        std::vector<WeightedPoint> colored;colored.reserve(points.size());
        for(std::size_t i=0;i<points.size();++i) {
            if(scores[i]<0) {++stats.mapReprojectionUnseen;continue;}
            colored.push_back(points[i]);++stats.sourceImagePoints[points[i].sourceImage];
        }
        const fs::path path=scratch/("reprojected_"+std::to_string(tileId)+".vxf");
        DiskVoxelFusion::writeStandaloneChunk(path,colored);
        coloredTiles.push_back({tile.key,path,static_cast<std::uint64_t>(colored.size())});
        stats.afterSurface+=colored.size();
        std::cout << "final RGB tile " << tileId+1 << '/' << colorGeometry.size() << std::endl;
    }
    writePlyChunksAtomic(options.output,coloredTiles,stats.afterSurface,options.exportNormals,options.normalRadius);
    for(const auto& tile:coloredTiles) fs::remove(tile.path);
    for(const auto& camera:cameras) fs::remove(camera.depth);
    std::cout << "final-map RGB reprojection: " << stats.afterSurface << " colored; "
              << stats.mapReprojectionUnseen << " without a visible colour view; "
              << stats.mapReprojectionOccludedTests << " occluded projections rejected" << std::endl;
}

void reprojectFinalRgb(const std::vector<DiskVoxelFusion::SpatialChunk>& lidarTiles,
                      const std::vector<DiskVoxelFusion::SpatialChunk>& rgbTiles,
                      const std::vector<RgbMeta>& images,
                      const std::unordered_map<std::string,std::pair<std::uint64_t,std::uint64_t>>& usage,
                      const RgbPoseTimeline& timeline,const Calibration& calibration,
                      const Options& options,const fs::path& scratch,
                      ImageCache& cache,StreamingProductStats& stats) {
    auto cameras = selectMapRgbCameras(lidarTiles, images, usage, timeline, calibration,
                                       options, scratch, cache, stats);
    reprojectFinalRgbWithCameras(lidarTiles, rgbTiles, cameras, calibration, options,
                                 scratch, cache, stats, true);
}

class AtomicTextFile {
public:
    explicit AtomicTextFile(fs::path destination)
        : destination_(std::move(destination)), temporary_(destination_.string() + ".tmp"),
          stream_(temporary_, std::ios::binary) {
        if (!stream_) throw std::runtime_error("cannot write " + temporary_.string());
    }

    AtomicTextFile(const AtomicTextFile&) = delete;
    AtomicTextFile& operator=(const AtomicTextFile&) = delete;

    ~AtomicTextFile() {
        if (!committed_) {
            stream_.close();
            std::error_code ec;
            fs::remove(temporary_, ec);
        }
    }

    std::ofstream& stream() { return stream_; }

    void commit() {
        stream_.flush();
        if (!stream_) throw std::runtime_error("write failed for " + temporary_.string());
        stream_.close();
        std::string error;
        if (!replacePreviewFile(temporary_, destination_, error)) {
            throw std::runtime_error(error.empty() ? "cannot publish " + destination_.string() : error);
        }
        committed_ = true;
    }

private:
    fs::path destination_;
    fs::path temporary_;
    std::ofstream stream_;
    bool committed_{};
};

void refineMapRgbCameras(std::vector<MapRgbCamera>& cameras,
                         const std::vector<DiskVoxelFusion::SpatialChunk>& tiles,
                         const Calibration& calibration,const Options& options,
                         ImageCache& cache,StreamingProductStats& stats) {
    AtomicTextFile audit(options.output.parent_path()/"rgb_photometric_windows.csv");
    audit.stream()<<"first_image,last_image,accepted,reason,pairs,training,tuning,validation,tuning_mean_before,tuning_mean_after,step_scale,heldout_mean_before,heldout_mean_after,heldout_p90_before,heldout_p90_after,max_translation_m,max_rotation_deg,changed_frames\n";
    AtomicTextFile geometryAudit(options.output.parent_path()/"rgb_geometric_windows.csv");
    geometryAudit.stream()<<"first_image,last_image,accepted,reason,attempted,matches,training,tuning,validation,step_scale,heldout_mean_px_before,heldout_mean_px_after,heldout_p90_px_before,heldout_p90_px_after,max_translation_m,max_rotation_deg,changed_frames,patch_rejected,ambiguous,curvature_rejected,cycle_rejected,eligible_frames,affected_matches,training_mean_px_before,training_mean_px_after,tuning_mean_px_before,tuning_mean_px_after\n";
    const auto initial=cameras;
    if((options.rgbPhotometricRefinement||options.rgbGeometricRefinement)&&cameras.size()>=3) {
        std::uint64_t count=0;for(const auto& tile:tiles)count+=tile.count;
        constexpr std::uint64_t limit=400000;
        const auto stride=std::max<std::uint64_t>(1,(count+limit-1)/limit);
        std::vector<Eigen::Vector3f> world;world.reserve(static_cast<std::size_t>(std::min(count,limit)));
        std::uint64_t ordinal=0;
        for(const auto& tile:tiles)for(const auto& p:DiskVoxelFusion::readChunk(tile.path))
            if(ordinal++%stride==0)world.emplace_back(p.x,p.y,p.z);
        offline_rgb::CameraModel model{calibration.imageWidth,calibration.imageHeight,
            calibration.fx,calibration.fy,calibration.cx,calibration.cy,calibration.distortion};
        Mat4d cameraFromLidar=Mat4d::Identity();
        cameraFromLidar.block<3,3>(0,0)=calibration.lidarToCameraR;
        cameraFromLidar.block<3,1>(0,3)=calibration.lidarToCameraT;
        // Jointly link up to 96 selected cameras across the former 16-photo
        // boundaries. Windows remain bounded; a camera receives at most one
        // geometric correction; cumulative bounds use its original LiDAR trajectory.
        constexpr std::size_t geometryWindow=96,photometricWindow=16;
        const auto loadFrames=[&](std::size_t begin,std::size_t end,std::vector<offline_rgb::Frame>& frames) {
            frames.clear();frames.reserve(end-begin);
            for(std::size_t i=begin;i<end;++i) {
                const auto& camera=cameras[i];QImage image;double sharpness=0;
                if(!cache.get(camera.image,image,sharpness)||!fs::exists(camera.depth)||
                   image.width()!=model.width||image.height()!=model.height)return false;
                offline_rgb::Frame frame;frame.id=camera.sourceImage;
                frame.worldToCamera=cameraFromLidar*camera.lidarFromWorld.cast<double>();
                frame.gain=camera.gain;frame.bias=camera.bias;
                const auto pixels=static_cast<std::size_t>(model.width)*model.height;
                frame.gray.resize(pixels);frame.depth.resize(pixels);
                for(int y=0;y<model.height;++y) {
                    const auto* row=image.constScanLine(y);
                    for(int x=0;x<model.width;++x)
                        frame.gray[static_cast<std::size_t>(y*model.width+x)]=
                            .299f*row[x*3]+.587f*row[x*3+1]+.114f*row[x*3+2];
                }
                std::ifstream input(camera.depth,std::ios::binary);
                input.read(reinterpret_cast<char*>(frame.depth.data()),static_cast<std::streamsize>(pixels*sizeof(float)));
                if(!input)return false;
                frames.push_back(std::move(frame));
            }
            return true;
        };
        const auto applyFrames=[&](std::size_t begin,const std::vector<offline_rgb::Frame>& frames) {
            for(std::size_t j=0;j<frames.size();++j) {
                auto& camera=cameras[begin+j];const auto& frame=frames[j];
                const Mat4d previous=cameraFromLidar*camera.lidarFromWorld.cast<double>();
                // Preserve the original float transform exactly for untouched
                // anchors and exposure-only changes; avoid inverse round trips.
                if((previous-frame.worldToCamera).norm()>1e-10) {
                    camera.lidarFromWorld=(cameraFromLidar.inverse()*frame.worldToCamera).cast<float>();
                    const Mat4d worldFromCamera=frame.worldToCamera.inverse();
                    camera.position=worldFromCamera.block<3,1>(0,3).cast<float>();
                }
                camera.gain=frame.gain;camera.bias=frame.bias;
            }
        };
        if(options.rgbPhotometricRefinement)
        // Illumination can change locally. Keep exposure validation in small
        // windows so one poorly observed region cannot veto unrelated photos.
        for(std::size_t begin=0;begin<cameras.size();begin+=photometricWindow) {
            const auto end=std::min(begin+photometricWindow,cameras.size());
            std::vector<offline_rgb::Frame> frames;
            const bool readable=loadFrames(begin,end,frames);
            offline_rgb::Report report;
            if(readable) {
                offline_rgb::Config config;
                config.exposure = options.rgbExposureCorrection;
                // Keep 16-photo photometric windows exposure-only so independent
                // 16-photo anchors cannot introduce pose steps across window boundaries;
                // 96-photo geometric refinement below handles pose alignment.
                config.adjustPose = !options.rgbGeometricRefinement;
                report=offline_rgb::refine(frames,world,model,config);
            } else report.reason="missing_image_or_depth";
            ++stats.rgbRefinementWindows;
            if(report.accepted) {
                ++stats.rgbRefinementAccepted;stats.rgbRefinedCameras+=report.changedFrames;
                applyFrames(begin,frames);
            }
            audit.stream()<<cameras[begin].sourceImage<<','<<cameras[end-1].sourceImage<<','
                <<report.accepted<<','<<report.reason<<','<<report.pairs<<','<<report.training<<','
                <<report.tuning<<','<<report.validation<<','<<report.tuningBefore<<','<<report.tuningAfter<<','
                <<report.acceptedScale<<','<<report.beforeMean<<','<<report.afterMean<<','
                <<report.beforeP90<<','<<report.afterP90<<','<<report.maxTranslation<<','
                <<report.maxRotationDeg<<','<<report.changedFrames<<'\n';
            std::cout<<"RGB photometric window "<<begin+1<<'-'<<end<<": "<<report.reason
                     <<"; held-out intensity "<<report.beforeMean<<" -> "<<report.afterMean<<std::endl;
        }
        if(stats.rgbRefinementAccepted && !options.rgbGeometricRefinement)
            buildMapRgbDepths(tiles,cameras,calibration,options);
        // Geometric polishing follows the accepted photometric result. Failure
        // preserves that result; cumulative bounds use original LiDAR poses.
        if(options.rgbGeometricRefinement) {
            for(std::size_t begin=0;begin<cameras.size();begin+=geometryWindow) {
                const auto end=std::min(begin+geometryWindow,cameras.size());
                std::vector<offline_rgb::Frame> frames;offline_rgb::GeometryReport report;
                if(loadFrames(begin,end,frames)) {
                    offline_rgb::Config config;
                    config.maxPairGap = 6;
                    config.maxTranslation = 0.04;
                    config.maxRotationDeg = 1.5;
                    for(std::size_t i=begin;i<end;++i)
                        config.referenceWorldToCamera.push_back(cameraFromLidar*initial[i].lidarFromWorld.cast<double>());
                    report=offline_rgb::refineGeometry(frames,world,model,config);
                }
                else report.reason="missing_image_or_depth";
                ++stats.rgbGeometryWindows;
                if(report.accepted) {
                    ++stats.rgbGeometryAccepted;stats.rgbGeometryCameras+=report.changedFrames;
                    applyFrames(begin,frames);
                }
                geometryAudit.stream()<<cameras[begin].sourceImage<<','<<cameras[end-1].sourceImage<<','
                    <<report.accepted<<','<<report.reason<<','<<report.attempted<<','<<report.matches<<','
                    <<report.training<<','<<report.tuning<<','<<report.validation<<','<<report.acceptedScale<<','
                    <<report.beforeMean<<','<<report.afterMean<<','<<report.beforeP90<<','<<report.afterP90<<','
                    <<report.maxTranslation<<','<<report.maxRotationDeg<<','<<report.changedFrames<<','
                    <<report.patchRejected<<','<<report.ambiguous<<','<<report.curvatureRejected<<','<<report.cycleRejected<<','
                    <<report.eligibleFrames<<','<<report.optimizedMatches<<','<<report.trainingBefore<<','<<report.trainingAfter<<','
                    <<report.tuningBefore<<','<<report.tuningAfter<<'\n';
                std::cout<<"RGB geometric window "<<begin+1<<'-'<<end<<": "<<report.reason
                    <<"; verified matches "<<report.matches<<"; held-out pixels "<<report.beforeMean<<" -> "<<report.afterMean<<std::endl;
            }
            if(stats.rgbGeometryAccepted)buildMapRgbDepths(tiles,cameras,calibration,options);
        }
    }
    audit.commit();
    geometryAudit.commit();
    AtomicTextFile poses(options.output.parent_path()/"rgb_refined_camera_poses.csv");
    poses.stream()<<"source_image,image_file,lidar_tx,lidar_ty,lidar_tz,lidar_qx,lidar_qy,lidar_qz,lidar_qw,gain,bias,translation_correction_m,rotation_correction_deg\n"<<std::setprecision(17);
    for(std::size_t i=0;i<cameras.size();++i) {
        const auto& camera=cameras[i];const Mat4d pose=camera.lidarFromWorld.cast<double>().inverse();
        const Mat4d prior=initial[i].lidarFromWorld.cast<double>().inverse();
        const Eigen::Quaterniond q(pose.block<3,3>(0,0));
        poses.stream()<<camera.sourceImage<<",\""<<camera.image.generic_string()<<"\","
            <<pose(0,3)<<','<<pose(1,3)<<','<<pose(2,3)<<','<<q.x()<<','<<q.y()<<','<<q.z()<<','<<q.w()<<','
            <<camera.gain<<','<<camera.bias<<','<<(pose.block<3,1>(0,3)-prior.block<3,1>(0,3)).norm()<<','
            <<Eigen::AngleAxisd(pose.block<3,3>(0,0)*prior.block<3,3>(0,0).transpose()).angle()*180./kPi<<'\n';
    }
    poses.commit();
}

void writeFusionStats(const fs::path& path, const StreamingProductStats& lidar,
                       const StreamingProductStats& rgb, const Options& options) {
    AtomicTextFile file(path);
    auto& out = file.stream();
    out << "{\n  \"surface_fusion_enabled\": " << (options.surfaceFusion ? "true" : "false")
        << ",\n  \"surface_mode\": \"" << (options.surface.reconstructSurface ? "sheets" : "legacy") << "\""
        << ",\n  \"surface_reconstruction_radius_m\": " << options.surface.reconstructionRadius
        << ",\n  \"surface_reconstruction_displacement_limit_m\": " << options.surface.reconstructionMaxDisplacement
        << ",\n  \"surface_reconstruction_strength\": " << options.surface.reconstructionStrength
        << ",\n  \"surface_reconstruction_models\": " << lidar.surface.reconstructionModels
        << ",\n  \"surface_reconstruction_ambiguous_points\": " << lidar.surface.reconstructionAmbiguous
        << ",\n  \"surface_wide_support\": " << (options.surface.reconstructionWideSupport ? "true" : "false")
        << ",\n  \"surface_multiscale\": " << (options.surface.reconstructionMultiscale ? "true" : "false")
        << ",\n  \"surface_fine_guard\": " << (options.surface.reconstructionFineGuard ? "true" : "false")
        << ",\n  \"surface_details\": " << (options.surface.reconstructionDetails ? "true" : "false")
        << ",\n  \"surface_layers_experimental\": " << (options.surface.reconstructionLayers ? "true" : "false")
        << ",\n  \"surface_layer_models\": " << lidar.surface.layerModels
        << ",\n  \"surface_layer_corrected\": " << lidar.surface.layerCorrected
        << ",\n  \"surface_layer_ambiguous\": " << lidar.surface.layerAmbiguous
        << ",\n  \"surface_detail_models\": " << lidar.surface.detailModels
        << ",\n  \"surface_detail_corrected\": " << lidar.surface.detailCorrected
        << ",\n  \"surface_corners_experimental\": " << (options.surface.reconstructionCorners ? "true" : "false")
        << ",\n  \"surface_corner_models\": " << lidar.surface.cornerModels
        << ",\n  \"surface_corner_corrected\": " << lidar.surface.cornerCorrected
        << ",\n  \"surface_no_support\": " << lidar.surface.reconstructionNoSupport
        << ",\n  \"surface_normal_conflict\": " << lidar.surface.reconstructionNormalConflict
        << ",\n  \"surface_depth_conflict\": " << lidar.surface.reconstructionDepthConflict
        << ",\n  \"surface_structure_protected\": " << lidar.surface.reconstructionProtected
        << ",\n  \"surface_displacement_limited\": " << lidar.surface.reconstructionLimited
        << ",\n  \"surface_cleanup_enabled\": " << (options.surface.cleanup ? "true" : "false")
        << ",\n  \"surface_radius_m\": " << options.surface.radius
        << ",\n  \"surface_strength\": " << options.surface.strength
        << ",\n  \"surface_displacement_limit_m\": " << options.surface.maxDisplacement
        << ",\n  \"lidar_points_before_surface\": " << lidar.afterDenoise
        << ",\n  \"lidar_output_points\": " << lidar.afterSurface
        << ",\n  \"intensity_auto_range\": " << (options.intensityAuto?"true":"false")
        << ",\n  \"intensity_display_min\": " << lidar.intensityRange.low
        << ",\n  \"intensity_display_max\": " << lidar.intensityRange.high
        << ",\n  \"intensity_valid_points\": " << lidar.intensityRange.valid
        << ",\n  \"rgb_output_points\": " << rgb.afterSurface
        << ",\n  \"rgb_photometric_refinement_enabled\": " << (options.rgbPhotometricRefinement?"true":"false")
        << ",\n  \"rgb_geometric_refinement_enabled\": " << (options.rgbGeometricRefinement?"true":"false")
        << ",\n  \"rgb_geometric_windows\": " << rgb.rgbGeometryWindows
        << ",\n  \"rgb_geometric_accepted_windows\": " << rgb.rgbGeometryAccepted
        << ",\n  \"rgb_geometric_changed_cameras\": " << rgb.rgbGeometryCameras
        << ",\n  \"rgb_photometric_windows\": " << rgb.rgbRefinementWindows
        << ",\n  \"rgb_photometric_accepted_windows\": " << rgb.rgbRefinementAccepted
        << ",\n  \"rgb_photometric_changed_cameras\": " << rgb.rgbRefinedCameras
        << ",\n  \"surface_corrected\": " << lidar.surface.corrected
        << ",\n  \"surface_rejected\": " << lidar.surface.rejected
        << ",\n  \"surface_unchanged\": " << lidar.surface.unchanged
        << ",\n  \"surface_mean_displacement_m\": "
        << (lidar.surface.corrected ? lidar.surface.displacementSum /
            static_cast<double>(lidar.surface.corrected) : 0.0)
        << ",\n  \"surface_max_displacement_m\": " << lidar.surface.maxDisplacement
        << ",\n  \"rgb_surface_fusion_enabled\": " << (rgb.surfaceApplied ? "true" : "false")
        << ",\n  \"rgb_surface_cleanup_enabled\": false"
        << ",\n  \"rgb_from_final_lidar_geometry\": " << (options.rgbFromLidarGeometry ? "true" : "false")
        << ",\n  \"rgb_surface_corrected\": " << rgb.surface.corrected
        << ",\n  \"rgb_surface_rejected\": " << rgb.surface.rejected
        << ",\n  \"rgb_surface_unchanged\": " << rgb.surface.unchanged
        << ",\n  \"rgb_surface_mean_displacement_m\": "
        << (rgb.surface.corrected ? rgb.surface.displacementSum /
            static_cast<double>(rgb.surface.corrected) : 0.0)
        << ",\n  \"rgb_surface_max_displacement_m\": " << rgb.surface.maxDisplacement
        << "\n}\n";
    file.commit();
}

void exportContributingRgbImages(const fs::path& outputDir,
                                const std::vector<RgbMeta>& images,
                                const StreamingProductStats& stats) {
    const fs::path destination = outputDir / "rgb_keyframes";
    const fs::path pending = outputDir / "rgb_keyframes.pending";
    if (fs::exists(destination) || fs::exists(pending)) {
        throw std::runtime_error("RGB photo export already exists; use a new output directory: " + destination.string());
    }
    fs::create_directories(pending);
    AtomicTextFile manifest(pending / "frames.csv");
    auto& out = manifest.stream();
    out << "image_file,source_file,image_stamp_ns,receive_stamp_ns,final_rgb_point_count\n";
    for (std::size_t i = 0; i < images.size(); ++i) {
        const auto found = stats.sourceImagePoints.find(static_cast<std::uint32_t>(i + 1));
        if (found == stats.sourceImagePoints.end() || !found->second) continue;
        const auto& image = images[i];
        const std::string filename = std::to_string(i + 1) + "_" + image.image.filename().string();
        fs::copy_file(image.image, pending / filename);
        if (fs::file_size(image.image) != fs::file_size(pending / filename)) {
            throw std::runtime_error("incomplete RGB keyframe copy: " + filename);
        }
        out << '"' << filename << "\",\"" << image.image.generic_string() << "\","
            << image.imageStampNs << ',' << image.receiveNs << ',' << found->second << '\n';
    }
    manifest.commit();
    fs::rename(pending, destination);
}

void writePointRetentionSvg(const fs::path& path, const StreamingProductStats& lidar,
                            const StreamingProductStats& rgb) {
    const std::uint64_t scale = std::max<std::uint64_t>(1,
        std::max({lidar.beforeIsolation, rgb.beforeIsolation, rgb.afterSurface}));
    AtomicTextFile file(path);
    auto& out = file.stream();
    out << std::fixed << std::setprecision(1)
        << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1100\" height=\"520\" viewBox=\"0 0 1100 520\">\n"
        << "<rect width=\"1100\" height=\"520\" fill=\"#ffffff\"/>\n"
        << "<text x=\"70\" y=\"48\" font-family=\"Arial,sans-serif\" font-size=\"25\" font-weight=\"bold\" fill=\"#18212f\">Point retention through final filtering</text>\n"
        << "<text x=\"70\" y=\"75\" font-family=\"Arial,sans-serif\" font-size=\"14\" fill=\"#526070\">Measured fused voxel counts; bars share one absolute scale</text>\n";
    const auto draw = [&](const char* label, const StreamingProductStats& stats,
                          double top, const char* color) {
        out << "<text x=\"70\" y=\"" << top << "\" font-family=\"Arial,sans-serif\" font-size=\"19\" font-weight=\"bold\" fill=\"#263548\">"
            << label << "</text>\n";
        std::array<std::pair<const char*, std::uint64_t>, 5> stages{{
            {"Fused", stats.beforeIsolation}, {"Isolation", stats.afterIsolation},
            {"Edge-aware", stats.afterEdgePlane}, {"Statistical", stats.afterDenoise},
            {"Surface", stats.afterSurface}}};
        const bool directReprojection = stats.mapReprojectionCandidates > 0 && stats.beforeIsolation == 0;
        if (directReprojection) stages = {{{"Visible RGB", stats.afterSurface}, {"Not run", 0},
                                         {"Not run", 0}, {"Not run", 0}, {"Final RGB", stats.afterSurface}}};
        for (std::size_t i = 0; i < stages.size(); ++i) {
            const double y = top + 18.0 + static_cast<double>(i) * 34.0;
            const double barWidth = 620.0 * static_cast<double>(stages[i].second) /
                                    static_cast<double>(scale);
            const auto denominator = directReprojection ? stats.mapReprojectionCandidates : stats.beforeIsolation;
            const double percent = denominator == 0 ? 0.0 :
                100.0 * static_cast<double>(stages[i].second) /
                static_cast<double>(denominator);
            out << "<text x=\"70\" y=\"" << y + 14.0
                << "\" font-family=\"Arial,sans-serif\" font-size=\"14\" fill=\"#526070\">"
                << stages[i].first << "</text>\n"
                << "<rect x=\"175\" y=\"" << y << "\" width=\"620\" height=\"20\" fill=\"#eef2f5\"/>\n"
                << "<rect x=\"175\" y=\"" << y << "\" width=\"" << barWidth
                << "\" height=\"20\" fill=\"" << color << "\"/>\n"
                << "<text x=\"810\" y=\"" << y + 15.0
                << "\" font-family=\"Arial,sans-serif\" font-size=\"14\" fill=\"#263548\">"
                << stages[i].second << " (" << percent << "%)</text>\n";
        }
    };
    draw("LiDAR", lidar, 116.0, "#158d9d");
    draw("RGB", rgb, 312.0, "#cf8144");
    out << "</svg>\n";
    file.commit();
}

void reportPreviewFailure(const std::string& error) noexcept {
    static std::size_t failures = 0;
    ++failures;
    if (failures == 1 || failures % 100 == 0) {
        std::cerr << "warning: live preview update skipped: " << error
                  << " (preview failures never affect reconstruction)\n";
    }
}

std::string jsonEscaped(const std::string& value) {
    std::string result;
    result.reserve(value.size() + 16);
    for (const char character : value) {
        switch (character) {
            case '\\': result += "\\\\"; break;
            case '"': result += "\\\""; break;
            case '\n': result += "\\n"; break;
            case '\r': result += "\\r"; break;
            case '\t': result += "\\t"; break;
            default:
                if (static_cast<unsigned char>(character) >= 0x20) result += character;
                break;
        }
    }
    return result;
}

void writePreviewErrorArtifact(const fs::path& directory, const std::string& message) noexcept {
    try {
        fs::create_directories(directory);
        const fs::path destination = directory / "preview_error.json";
        const fs::path temporary = destination.string() + ".tmp";
        {
            std::ofstream out(temporary, std::ios::binary);
            if (!out) return;
            out << "{\n  \"phase\": \"failed\",\n  \"message\": \""
                << jsonEscaped(message) << "\"\n}\n";
            out.flush();
            if (!out) return;
        }
        std::string error;
        replacePreviewFile(temporary, destination, error);
    } catch (...) {
        // Preview diagnostics must never mask the reconstruction error.
    }
}

bool writePreviewPly(const fs::path& path, const std::vector<offline_preview::Point>& cloud,
                     const Options& options, std::string& error) noexcept {
    const fs::path temporary = path.string() + ".tmp";
    std::vector<WeightedPoint> points;
    try {
        // Preview data is already bounded. Rebuild only every three seconds;
        // interaction and registration never wait for a full-map segmentation.
        static std::unique_ptr<offline_segment::Model> previewSegments;
        static auto lastSegmentUpdate = std::chrono::steady_clock::time_point{};
        static fs::path lastPreviewDirectory;
        const bool edgeRegions = options.lidarColorMode == "edges" || options.lidarColorMode == "segments";
        if(options.lidarColorMode=="reflectivity"&&options.intensityAuto&&
           !options.previewIntensityLocked&&!cloud.empty()) {
            offline_intensity::Histogram histogram;
            for(const auto& p:cloud)histogram.add(p.intensity);
            const auto range=histogram.range();
            if(range.valid>=2000) {
                options.previewIntensityLow=range.low;options.previewIntensityHigh=range.high;
                options.previewIntensityLocked=true;
            }
        }
        const double intensityLow=options.intensityAuto&&options.previewIntensityLocked?
            options.previewIntensityLow:options.intensityLow;
        const double intensityHigh=options.intensityAuto&&options.previewIntensityLocked?
            options.previewIntensityHigh:options.intensityHigh;
        if (edgeRegions && !cloud.empty()) {
            const auto now = std::chrono::steady_clock::now();
            if (!previewSegments || lastPreviewDirectory != path.parent_path() ||
                now - lastSegmentUpdate >= std::chrono::seconds(3)) {
                offline_segment::Config c;
                c.voxel = 0.06; c.normalRadius = 0.18; c.connectionRadius = 0.15;
                c.maxModelCells = 50000;
                auto next = std::make_unique<offline_segment::Model>(c);
                for (const auto& p : cloud) next->add(p.x,p.y,p.z);
                next->finish();
                previewSegments = std::move(next);
                lastSegmentUpdate = now;
                lastPreviewDirectory = path.parent_path();
            }
        }
        points.reserve(cloud.size());
        {
            for (const auto& point : cloud) {
                const Vec3f position(point.x, point.y, point.z);
                const auto color = edgeRegions && previewSegments
                    ? previewSegments->color(point.x, point.y, point.z)
                    : options.lidarColorMode == "reflectivity"
                    ? offline_intensity::color(point.intensity, intensityLow,
                                               intensityHigh, options.intensityGray)
                    : lidarPseudoColor(position, 0, options);
                points.push_back({point.x, point.y, point.z, color[0], color[1], color[2], 1});
            }
        }
        writePly(temporary, points, true);
        std::error_code ec;
        const auto size = fs::file_size(temporary, ec);
        if (ec || size < 64) {
            error = "incomplete preview PLY " + temporary.string();
            fs::remove(temporary, ec);
            return false;
        }
        return replacePreviewFile(temporary, path, error);
    } catch (const std::exception& exception) {
        error = exception.what();
        std::error_code ec;
        fs::remove(temporary, ec);
        return false;
    }
}

bool writePreviewArtifacts(const fs::path& directory, const std::vector<offline_preview::Point>& cloud,
                           const std::vector<TrajectoryRow>& trajectory,
                           std::size_t processed, std::size_t total,
                           const char* phase, const Options& options) noexcept {
    try {
        fs::create_directories(directory);
        static std::uint64_t sequence = 0;
        const std::uint64_t snapshot = ++sequence;
        // Three rotating slots ensure the writer never modifies the snapshot
        // currently named by preview_state.json.  The state file is committed
        // last and acts as the transaction marker for the Python viewer.
        const std::uint64_t slot = snapshot % 3;
        const std::string cloudName = "preview_" + std::to_string(slot) + ".ply";
        const std::string trajectoryName = "preview_trajectory_" + std::to_string(slot) + ".csv";
        std::string error;
        if (!writePreviewPly(directory / cloudName, cloud, options, error)) {
            reportPreviewFailure(error);
            return false;
        }
        const fs::path trajectoryPath = directory / trajectoryName;
        const fs::path trajectoryTmp = trajectoryPath.string() + ".tmp";
        {
            std::ofstream out(trajectoryTmp, std::ios::binary);
            if (!out) throw std::runtime_error("cannot write " + trajectoryTmp.string());
            out << "scan_index,stamp_ns,x,y,z,fitness,rmse,accepted\n";
            // A one-hour capture can contain tens of thousands of rows.  The
            // viewer only needs a bounded snapshot; writing the entire
            // trajectory every preview tick turns the optional UI into an
            // avoidable O(n^2) disk workload.  Keep the first/last samples and
            // a deterministic uniform subset in between.
            constexpr std::size_t kMaxPreviewTrajectoryRows = 6000;
            const std::size_t stride = trajectory.size() <= kMaxPreviewTrajectoryRows
                                           ? 1
                                           : (trajectory.size() + kMaxPreviewTrajectoryRows - 1) /
                                                 kMaxPreviewTrajectoryRows;
            for (std::size_t rowIndex = 0; rowIndex < trajectory.size(); rowIndex += stride) {
                const auto& row = trajectory[rowIndex];
                out << row.index << ',' << row.stamp << ',' << row.position.x() << ','
                    << row.position.y() << ',' << row.position.z() << ',' << row.fitness << ','
                    << row.rmse << ',' << (row.accepted ? 1 : 0) << '\n';
            }
            if (!trajectory.empty() && (trajectory.size() - 1) % stride != 0) {
                const auto& row = trajectory.back();
                out << row.index << ',' << row.stamp << ',' << row.position.x() << ','
                    << row.position.y() << ',' << row.position.z() << ',' << row.fitness << ','
                    << row.rmse << ',' << (row.accepted ? 1 : 0) << '\n';
            }
            out.flush();
            if (!out) throw std::runtime_error("cannot finalize " + trajectoryTmp.string());
        }
        if (!replacePreviewFile(trajectoryTmp, trajectoryPath, error)) {
            reportPreviewFailure(error);
            return false;
        }
        const fs::path statePath = directory / "preview_state.json";
        const fs::path stateTmp = statePath.string() + ".tmp";
        const double progress = total == 0 ? 0.0 : 100.0 * static_cast<double>(processed) /
                                                    static_cast<double>(total);
        {
            std::ofstream out(stateTmp, std::ios::binary);
            if (!out) throw std::runtime_error("cannot write " + stateTmp.string());
            out << "{\n  \"snapshot\": " << snapshot << ",\n"
                << "  \"cloud_file\": \"" << cloudName << "\",\n"
                << "  \"trajectory_file\": \"" << trajectoryName << "\",\n"
                << "  \"phase\": \"" << phase << "\",\n"
                << "  \"processed\": " << processed << ",\n"
                << "  \"total\": " << total << ",\n"
                << "  \"progress_percent\": " << progress << ",\n"
                << "  \"points\": " << cloud.size() << "\n}\n";
            out.flush();
            if (!out) throw std::runtime_error("cannot finalize " + stateTmp.string());
        }
        if (!replacePreviewFile(stateTmp, statePath, error)) {
            reportPreviewFailure(error);
            return false;
        }
        return true;
    } catch (const std::exception& exception) {
        reportPreviewFailure(exception.what());
        return false;
    }
}

// The map snapshot is intentionally low-rate, but the current pose is tiny
// and can be published after every accepted scan.  The viewer interpolates
// between these atomic pose snapshots, so visual motion stays smooth without
// making the preview cloud part of the registration workload.
bool writePreviewPoseArtifact(const fs::path& directory, const TrajectoryRow& row,
                              const char* phase) noexcept {
    try {
        fs::create_directories(directory);
        const fs::path destination = directory / "preview_pose.json";
        const fs::path temporary = destination.string() + ".tmp";
        {
            std::ofstream out(temporary, std::ios::binary);
            if (!out) throw std::runtime_error("cannot write preview pose " + temporary.string());
            out << std::setprecision(17)
                << "{\n  \"scan_index\": " << row.index << ",\n"
                << "  \"stamp_ns\": " << row.stamp << ",\n"
                << "  \"x\": " << row.position.x() << ",\n"
                << "  \"y\": " << row.position.y() << ",\n"
                << "  \"z\": " << row.position.z() << ",\n"
                << "  \"accepted\": " << (row.accepted ? "true" : "false") << ",\n"
                << "  \"phase\": \"" << phase << "\"\n}\n";
            out.flush();
            if (!out) throw std::runtime_error("cannot finalize preview pose " + temporary.string());
        }
        std::string error;
        if (!replacePreviewFile(temporary, destination, error)) {
            reportPreviewFailure(error);
            return false;
        }
        return true;
    } catch (const std::exception& exception) {
        reportPreviewFailure(exception.what());
        return false;
    }
}

CloudPtr boundedPreviewCloud(const CloudPtr& accumulated, float voxel,
                             std::size_t maxPoints, bool stableOrder = false) {
    auto reduced = voxelCloud(accumulated, voxel);
    if (stableOrder) {
        const auto priority = [voxel](const auto& point) {
            const VoxelKey key{
                static_cast<std::int64_t>(std::floor(static_cast<double>(point.x) / voxel)),
                static_cast<std::int64_t>(std::floor(static_cast<double>(point.y) / voxel)),
                static_cast<std::int64_t>(std::floor(static_cast<double>(point.z) / voxel))};
            return VoxelHash{}(key);
        };
        std::sort(reduced->points.begin(), reduced->points.end(), [&](const auto& a, const auto& b) {
            const auto priorityA = priority(a);
            const auto priorityB = priority(b);
            if (priorityA != priorityB) return priorityA < priorityB;
            if (a.x != b.x) return a.x < b.x;
            if (a.y != b.y) return a.y < b.y;
            return a.z < b.z;
        });
    }
    if (reduced->size() <= maxPoints) return reduced;
    auto bounded = std::make_shared<Cloud>();
    bounded->reserve(maxPoints);
    if (stableOrder) {
        // ``reduced`` is hash-sorted for deterministic snapshots.  Taking its
        // prefix biases the preview toward a small subset of hash buckets and
        // produces the scan-line/striped image seen in the viewer.  Stratify
        // the complete sorted range instead so every spatial hash range is
        // represented while retaining deterministic output.
        const std::size_t stride = (reduced->size() + maxPoints - 1) / maxPoints;
        for (std::size_t bucket = 0; bucket < maxPoints; ++bucket) {
            const std::size_t begin = bucket * stride;
            if (begin >= reduced->size()) break;
            const std::size_t end = std::min(reduced->size(), begin + stride);
            const std::size_t middle = begin + (end - begin - 1) / 2;
            bounded->push_back((*reduced)[middle]);
        }
        return bounded;
    }
    const std::size_t stride = (reduced->size() + maxPoints - 1) / maxPoints;
    for (std::size_t i = 0; i < reduced->size() && bounded->size() < maxPoints; i += stride) {
        bounded->push_back((*reduced)[i]);
    }
    return bounded;
}

void writeTrajectory(const fs::path& path, const std::vector<TrajectoryRow>& rows) {
    AtomicTextFile file(path);
    auto& out = file.stream();
    out << "index,lidar_stamp_ns,x,y,z,icp_fitness,icp_rmse,projected,valid_points,accepted,reason\n";
    out << std::setprecision(9);
    for (const auto& row : rows) {
        out << row.index << ',' << row.stamp << ',' << row.position.x() << ',' << row.position.y() << ',' << row.position.z()
            << ',' << row.fitness << ',' << row.rmse << ',' << row.projected << ',' << row.validPoints << ','
            << (row.accepted ? 1 : 0) << ',' << row.reason << '\n';
    }
    file.commit();
}

void writeMetricPoseExports(const fs::path& outputDir,
                            const std::vector<AcceptedScan>& accepted,
                            const std::vector<RgbMeta>& images,
                            const RgbPoseTimeline& timeline) {
    // XYZ-only trajectory.csv is a diagnostic chart, not a reusable SLAM
    // trajectory. Preserve the scan-end SE(3) and each exposure's LiDAR pose.
    AtomicTextFile scans(outputDir / "trajectory_se3.csv");
    auto& a=scans.stream();
    a<<"scan_index,scan_end_ns,tx,ty,tz,qx,qy,qz,qw,fitness,rmse\n"<<std::setprecision(17);
    for(const auto& scan:accepted) {
        if(scan.lioMotion.empty()) continue;
        const Mat4d pose=scan.optimizedPose.cast<double>();
        const Eigen::Quaterniond q(pose.block<3,3>(0,0));
        a<<scan.scanIndex<<','<<scan.lioMotion.back().stamp_ns<<','
         <<pose(0,3)<<','<<pose(1,3)<<','<<pose(2,3)<<','
         <<q.x()<<','<<q.y()<<','<<q.z()<<','<<q.w()<<','<<scan.fitness<<','<<scan.rmse<<'\n';
    }
    scans.commit();
    AtomicTextFile photos(outputDir / "camera_poses.csv");auto& b=photos.stream();
    b<<"image_file,image_stamp_ns,aligned_stamp_ns,lidar_tx,lidar_ty,lidar_tz,lidar_qx,lidar_qy,lidar_qz,lidar_qw\n"<<std::setprecision(17);
    for(const auto& image:images) {
        Mat4d pose;if(!timeline.poseAt(image.alignedReceiveNs,pose)) continue;
        const Eigen::Quaterniond q(pose.block<3,3>(0,0));
        b<<'"'<<image.image.generic_string()<<"\","<<image.imageStampNs<<','<<image.alignedReceiveNs<<','
         <<pose(0,3)<<','<<pose(1,3)<<','<<pose(2,3)<<','
         <<q.x()<<','<<q.y()<<','<<q.z()<<','<<q.w()<<'\n';
    }
    photos.commit();
}

double niceGridStep(double target) {
    if (!std::isfinite(target) || target <= 0.0) return 1.0;
    const double exponent = std::floor(std::log10(target));
    const double scale = std::pow(10.0, exponent);
    const double normalized = target / scale;
    const double base = normalized <= 1.0 ? 1.0 : (normalized <= 2.0 ? 2.0 : (normalized <= 5.0 ? 5.0 : 10.0));
    return base * scale;
}

void writeTrajectorySvg(const fs::path& path, const std::vector<TrajectoryRow>& rows) {
    std::vector<const TrajectoryRow*> accepted;
    accepted.reserve(rows.size());
    for (const auto& row : rows) if (row.accepted) accepted.push_back(&row);
    if (accepted.empty()) return;

    double minX = accepted.front()->position.x(), maxX = minX;
    double minY = accepted.front()->position.y(), maxY = minY;
    double minZ = accepted.front()->position.z(), maxZ = minZ;
    double pathLength = 0.0;
    for (std::size_t i = 0; i < accepted.size(); ++i) {
        const auto& p = accepted[i]->position;
        minX = std::min(minX, static_cast<double>(p.x())); maxX = std::max(maxX, static_cast<double>(p.x()));
        minY = std::min(minY, static_cast<double>(p.y())); maxY = std::max(maxY, static_cast<double>(p.y()));
        minZ = std::min(minZ, static_cast<double>(p.z())); maxZ = std::max(maxZ, static_cast<double>(p.z()));
        if (i) pathLength += (p - accepted[i - 1]->position).norm();
    }
    constexpr double width = 1200.0, height = 900.0, margin = 100.0;
    const double availableWidth = width - 2.0 * margin;
    const double availableHeight = height - 2.0 * margin;
    const double span = std::max({maxX - minX, maxY - minY, 0.10});
    const double padding = std::max(0.05, span * 0.08);
    minX -= padding; maxX += padding; minY -= padding; maxY += padding;
    const double scale = std::min(availableWidth / (maxX - minX), availableHeight / (maxY - minY));
    const auto screenX = [=](double x) { return margin + (x - minX) * scale; };
    const auto screenY = [=](double y) { return height - margin - (y - minY) * scale; };
    const double grid = niceGridStep(span / 8.0);
    AtomicTextFile file(path);
    auto& out = file.stream();
    out << std::fixed << std::setprecision(3);
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1200\" height=\"900\" viewBox=\"0 0 1200 900\">\n"
        << "<rect width=\"1200\" height=\"900\" fill=\"#ffffff\"/>\n"
        << "<text x=\"100\" y=\"42\" font-family=\"Arial,sans-serif\" font-size=\"24\" font-weight=\"bold\" fill=\"#18212f\">LiDAR optimized trajectory - top view (X/Y)</text>\n"
        << "<text x=\"100\" y=\"70\" font-family=\"Arial,sans-serif\" font-size=\"15\" fill=\"#526070\">"
        << accepted.size() << " accepted scans; path " << pathLength << " m; Z range " << minZ << " to " << maxZ << " m</text>\n";
    const double firstGridX = std::ceil(minX / grid) * grid;
    for (double x = firstGridX; x <= maxX + grid * 0.01; x += grid) {
        const double sx = screenX(x);
        out << "<line x1=\"" << sx << "\" y1=\"" << margin << "\" x2=\"" << sx << "\" y2=\""
            << height - margin << "\" stroke=\"#dde4ec\" stroke-width=\"1\"/>\n"
            << "<text x=\"" << sx << "\" y=\"" << height - margin + 25.0
            << "\" text-anchor=\"middle\" font-family=\"Arial,sans-serif\" font-size=\"13\" fill=\"#526070\">"
            << x << " m</text>\n";
    }
    const double firstGridY = std::ceil(minY / grid) * grid;
    for (double y = firstGridY; y <= maxY + grid * 0.01; y += grid) {
        const double sy = screenY(y);
        out << "<line x1=\"" << margin << "\" y1=\"" << sy << "\" x2=\"" << width - margin
            << "\" y2=\"" << sy << "\" stroke=\"#dde4ec\" stroke-width=\"1\"/>\n"
            << "<text x=\"" << margin - 12.0 << "\" y=\"" << sy + 5.0
            << "\" text-anchor=\"end\" font-family=\"Arial,sans-serif\" font-size=\"13\" fill=\"#526070\">"
            << y << " m</text>\n";
    }
    out << "<rect x=\"" << margin << "\" y=\"" << margin << "\" width=\"" << availableWidth
        << "\" height=\"" << availableHeight << "\" fill=\"none\" stroke=\"#9aa8b8\" stroke-width=\"1.5\"/>\n";
    out << "<polyline fill=\"none\" stroke=\"#1769aa\" stroke-width=\"2.5\" stroke-linejoin=\"round\" stroke-linecap=\"round\" points=\"";
    for (const auto* row : accepted) out << screenX(row->position.x()) << ',' << screenY(row->position.y()) << ' ';
    out << "\"/>\n";
    const auto* start = accepted.front();
    const auto* finish = accepted.back();
    out << "<circle cx=\"" << screenX(start->position.x()) << "\" cy=\"" << screenY(start->position.y())
        << "\" r=\"7\" fill=\"#16a34a\" stroke=\"#ffffff\" stroke-width=\"2\"/>\n"
        << "<text x=\"" << screenX(start->position.x()) + 11.0 << "\" y=\"" << screenY(start->position.y()) - 10.0
        << "\" font-family=\"Arial,sans-serif\" font-size=\"15\" fill=\"#166534\">start</text>\n"
        << "<circle cx=\"" << screenX(finish->position.x()) << "\" cy=\"" << screenY(finish->position.y())
        << "\" r=\"7\" fill=\"#dc2626\" stroke=\"#ffffff\" stroke-width=\"2\"/>\n"
        << "<text x=\"" << screenX(finish->position.x()) + 11.0 << "\" y=\"" << screenY(finish->position.y()) - 10.0
        << "\" font-family=\"Arial,sans-serif\" font-size=\"15\" fill=\"#991b1b\">end</text>\n"
        << "<text x=\"" << width - margin << "\" y=\"" << height - 28.0
        << "\" text-anchor=\"end\" font-family=\"Arial,sans-serif\" font-size=\"13\" fill=\"#526070\">grid: " << grid << " m; equal X/Y scale</text>\n"
        << "</svg>\n";
    file.commit();
}

void writeRegistrationQualitySvg(const fs::path& path, const std::vector<TrajectoryRow>& rows) {
    if (rows.empty()) return;
    const double firstStamp = static_cast<double>(rows.front().stamp) * 1e-9;
    double lastTime = 0.0;
    double maxRmse = 0.05;
    double maxPoints = 1.0;
    for (const auto& row : rows) {
        lastTime = std::max(lastTime, static_cast<double>(row.stamp) * 1e-9 - firstStamp);
        if (std::isfinite(row.rmse)) maxRmse = std::max(maxRmse, row.rmse);
        maxPoints = std::max(maxPoints, static_cast<double>(std::max(row.validPoints, row.projected)));
    }
    lastTime = std::max(1.0, lastTime);
    maxRmse = std::max(0.20, std::ceil(maxRmse * 20.0) / 20.0);

    constexpr double width = 1400.0;
    constexpr double height = 980.0;
    constexpr double left = 95.0;
    constexpr double right = 35.0;
    constexpr double top = 82.0;
    constexpr double panelGap = 55.0;
    constexpr double panelHeight = 220.0;
    const double plotWidth = width - left - right;
    const auto xCoord = [&](const TrajectoryRow& row) {
        const double t = std::max(0.0, static_cast<double>(row.stamp) * 1e-9 - firstStamp);
        return left + plotWidth * std::clamp(t / lastTime, 0.0, 1.0);
    };
    const auto yCoord = [](double value, double minValue, double maxValue, double yTop) {
        const double normalized = std::clamp((value - minValue) / std::max(1e-9, maxValue - minValue), 0.0, 1.0);
        return yTop + panelHeight * (1.0 - normalized);
    };
    AtomicTextFile file(path);
    auto& out = file.stream();
    out << std::fixed << std::setprecision(3);
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1400\" height=\"980\" viewBox=\"0 0 1400 980\">\n"
        << "<rect width=\"1400\" height=\"980\" fill=\"#ffffff\"/>\n"
        << "<text x=\"95\" y=\"38\" font-family=\"Arial,sans-serif\" font-size=\"25\" font-weight=\"bold\" fill=\"#18212f\">Offline LiDAR reconstruction quality</text>\n"
        << "<text x=\"95\" y=\"62\" font-family=\"Arial,sans-serif\" font-size=\"14\" fill=\"#526070\">Registration metrics and accepted scan statistics</text>\n";

    const auto drawPanel = [&](double yTop, const std::string& title, double minValue,
                               double maxValue, const std::string& unit) {
        out << "<rect x=\"" << left << "\" y=\"" << yTop << "\" width=\"" << plotWidth
            << "\" height=\"" << panelHeight << "\" fill=\"#fbfcfe\" stroke=\"#9aa8b8\"/>\n";
        out << "<text x=\"" << left << "\" y=\"" << yTop - 14.0
            << "\" font-family=\"Arial,sans-serif\" font-size=\"17\" font-weight=\"bold\" fill=\"#263548\">"
            << title << "</text>\n";
        for (int tick = 0; tick <= 4; ++tick) {
            const double value = minValue + (maxValue - minValue) * tick / 4.0;
            const double y = yCoord(value, minValue, maxValue, yTop);
            out << "<line x1=\"" << left << "\" y1=\"" << y << "\" x2=\"" << width - right
                << "\" y2=\"" << y << "\" stroke=\"#e1e7ee\"/>\n"
                << "<text x=\"" << left - 12.0 << "\" y=\"" << y + 5.0
                << "\" text-anchor=\"end\" font-family=\"Arial,sans-serif\" font-size=\"12\" fill=\"#526070\">"
                << value << (unit.empty() ? "" : " " + unit) << "</text>\n";
        }
        for (int tick = 0; tick <= 5; ++tick) {
            const double x = left + plotWidth * tick / 5.0;
            const double value = lastTime * tick / 5.0;
            out << "<line x1=\"" << x << "\" y1=\"" << yTop << "\" x2=\"" << x
                << "\" y2=\"" << yTop + panelHeight << "\" stroke=\"#eef1f5\"/>\n"
                << "<text x=\"" << x << "\" y=\"" << yTop + panelHeight + 21.0
                << "\" text-anchor=\"middle\" font-family=\"Arial,sans-serif\" font-size=\"12\" fill=\"#526070\">"
                << value << " s</text>\n";
        }
    };
    drawPanel(top, "Point-to-map fitness", 0.0, 1.0, "");
    drawPanel(top + panelHeight + panelGap, "Point-to-plane RMSE", 0.0, maxRmse, "m");
    drawPanel(top + 2.0 * (panelHeight + panelGap), "Points per scan", 0.0, maxPoints, "");

    out << "<polyline fill=\"none\" stroke=\"#1769aa\" stroke-width=\"2\" points=\"";
    for (const auto& row : rows) {
        const double fitness = row.accepted && std::isfinite(row.fitness) ? row.fitness : 0.0;
        out << xCoord(row) << ',' << yCoord(fitness, 0.0, 1.0, top) << ' ';
    }
    out << "\"/>\n<polyline fill=\"none\" stroke=\"#c2410c\" stroke-width=\"2\" points=\"";
    for (const auto& row : rows) {
        const double rmse = std::isfinite(row.rmse) ? std::clamp(row.rmse, 0.0, maxRmse) : 0.0;
        out << xCoord(row) << ',' << yCoord(rmse, 0.0, maxRmse, top + panelHeight + panelGap) << ' ';
    }
    out << "\"/>\n<polyline fill=\"none\" stroke=\"#15803d\" stroke-width=\"2\" points=\"";
    for (const auto& row : rows) {
        const double points = std::max(0, row.validPoints);
        out << xCoord(row) << ',' << yCoord(points, 0.0, maxPoints,
                                              top + 2.0 * (panelHeight + panelGap)) << ' ';
    }
    out << "\"/>\n";
    for (const auto& row : rows) {
        if (row.accepted) continue;
        const double x = xCoord(row);
        const double y = top + panelHeight + panelGap + panelHeight + 9.0;
        out << "<line x1=\"" << x - 3.0 << "\" y1=\"" << y - 3.0 << "\" x2=\"" << x + 3.0
            << "\" y2=\"" << y + 3.0 << "\" stroke=\"#dc2626\" stroke-width=\"2\"/>\n"
            << "<line x1=\"" << x + 3.0 << "\" y1=\"" << y - 3.0 << "\" x2=\"" << x - 3.0
            << "\" y2=\"" << y + 3.0 << "\" stroke=\"#dc2626\" stroke-width=\"2\"/>\n";
    }
    out << "<text x=\"" << width - right << "\" y=\"" << height - 22.0
        << "\" text-anchor=\"end\" font-family=\"Arial,sans-serif\" font-size=\"13\" fill=\"#526070\">red X = rejected scan; time is relative to first LiDAR frame</text>\n"
        << "</svg>\n";
    file.commit();
}

struct PoseGraphEdge {
    int a{};
    int b{};
    Mat4f measurement{Mat4f::Identity()};
    bool loop{};
};

// Scan Context retrieval descriptor.  The ring key is used for cheap
// candidate retrieval; the sector descriptor is then compared over all
// circular yaw shifts. ICP remains the final geometric validator.
constexpr int kScanContextRings = 20;
constexpr int kScanContextSectors = 60;
struct ScanContext {
    std::array<float, kScanContextRings * kScanContextSectors> descriptor{};
    std::array<float, kScanContextRings> ringKey{};
};

ScanContext makeScanContext(const CloudPtr& cloud) {
    ScanContext context;
    std::array<std::array<float, kScanContextSectors>, kScanContextRings> counts{};
    if (!cloud || cloud->empty()) return context;
    constexpr float kMaxRange = 60.0f;
    constexpr float kMaxHeight = 12.0f;
    for (const auto& point : *cloud) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) continue;
        const float range = std::sqrt(point.x * point.x + point.y * point.y);
        if (range < 0.1f || range >= kMaxRange) continue;
        const int ring = std::clamp(static_cast<int>(range / kMaxRange * kScanContextRings),
                                    0, kScanContextRings - 1);
        const float angle = std::atan2(point.y, point.x);
        const int sector = std::clamp(static_cast<int>((angle + kPi) /
                                                       (2.0f * kPi) * kScanContextSectors),
                                      0, kScanContextSectors - 1);
        const float height = std::clamp(point.z, -kMaxHeight, kMaxHeight);
        const std::size_t index = static_cast<std::size_t>(ring * kScanContextSectors + sector);
        context.descriptor[index] = std::max(context.descriptor[index], height + kMaxHeight);
        counts[static_cast<std::size_t>(ring)][static_cast<std::size_t>(sector)] += 1.0f;
    }
    for (int ring = 0; ring < kScanContextRings; ++ring) {
        double ringSum = 0.0;
        for (int sector = 0; sector < kScanContextSectors; ++sector) {
            const std::size_t index = static_cast<std::size_t>(ring * kScanContextSectors + sector);
            if (counts[static_cast<std::size_t>(ring)][static_cast<std::size_t>(sector)] > 0.0f) {
                context.descriptor[index] /= static_cast<float>(kMaxHeight * 2.0);
            }
            ringSum += context.descriptor[index];
        }
        context.ringKey[static_cast<std::size_t>(ring)] =
            static_cast<float>(ringSum / kScanContextSectors);
    }
    return context;
}

double scanContextDistance(const ScanContext& source, const ScanContext& target) {
    double best = std::numeric_limits<double>::infinity();
    for (int shift = 0; shift < kScanContextSectors; ++shift) {
        double distance = 0.0;
        int valid = 0;
        for (int sector = 0; sector < kScanContextSectors; ++sector) {
            double dot = 0.0, sourceNorm = 0.0, targetNorm = 0.0;
            const int targetSector = (sector + shift) % kScanContextSectors;
            for (int ring = 0; ring < kScanContextRings; ++ring) {
                const float a = source.descriptor[static_cast<std::size_t>(ring * kScanContextSectors + sector)];
                const float b = target.descriptor[static_cast<std::size_t>(ring * kScanContextSectors + targetSector)];
                dot += static_cast<double>(a) * b;
                sourceNorm += static_cast<double>(a) * a;
                targetNorm += static_cast<double>(b) * b;
            }
            if (sourceNorm > 1e-9 && targetNorm > 1e-9) {
                distance += 1.0 - dot / std::sqrt(sourceNorm * targetNorm);
                ++valid;
            }
        }
        if (valid > 0) best = std::min(best, distance / valid);
    }
    return std::isfinite(best) ? best : 1.0;
}

Mat4f loopInitialTransform(const CloudPtr& source, const CloudPtr& target,
                           const Mat4f& sourcePose, const Mat4f& targetPose) {
    Mat4f initial = targetPose.inverse() * sourcePose;
    if (!source || !target || source->empty() || target->empty()) return initial;
    Eigen::Vector3f sourceCentroid = Eigen::Vector3f::Zero();
    Eigen::Vector3f targetCentroid = Eigen::Vector3f::Zero();
    for (const auto& point : *source) sourceCentroid += point.getVector3fMap();
    for (const auto& point : *target) targetCentroid += point.getVector3fMap();
    sourceCentroid /= static_cast<float>(source->size());
    targetCentroid /= static_cast<float>(target->size());
    // Keep the IMU/odometry rotation, but use the observed scan centroids for
    // translation.  This gives ICP a useful basin when accumulated drift is
    // larger than the normal correspondence distance.
    initial.block<3, 1>(0, 3) = targetCentroid -
                                initial.block<3, 3>(0, 0) * sourceCentroid;
    return initial;
}

using Vec6d = Eigen::Matrix<double, 6, 1>;

Vec3d so3Log(const Eigen::Matrix3d& rotation) {
    const double cosine = std::clamp((rotation.trace() - 1.0) * 0.5, -1.0, 1.0);
    const double angle = std::acos(cosine);
    if (angle < 1e-9) return Vec3d::Zero();
    const Vec3d axis(rotation(2, 1) - rotation(1, 2), rotation(0, 2) - rotation(2, 0),
                     rotation(1, 0) - rotation(0, 1));
    return angle * axis.normalized();
}

Mat4f applySe3Left(const Mat4f& pose, const Vec6d& increment) {
    Mat4f update = Mat4f::Identity();
    const double angle = increment.head<3>().norm();
    if (angle > 1e-12) {
        update.block<3, 3>(0, 0) = Eigen::AngleAxisd(angle, increment.head<3>() / angle).toRotationMatrix().cast<float>();
    }
    update.block<3, 1>(0, 3) = increment.tail<3>().cast<float>();
    return update * pose;
}

Vec6d poseGraphResidual(const Mat4f& a, const Mat4f& b, const Mat4f& measurement) {
    // measurement is T_b_from_a. A perfect edge satisfies T_b^-1 T_a = Z.
    const Mat4d error = (measurement.inverse() * b.inverse() * a).cast<double>();
    Vec6d result;
    result.head<3>() = so3Log(error.block<3, 3>(0, 0));
    result.tail<3>() = error.block<3, 1>(0, 3);
    return result;
}

void optimizeSe3PoseGraphEigen(std::vector<Mat4f>& poses, const std::vector<PoseGraphEdge>& edges,
                               const std::vector<bool>& fixed = {}) {
    if (poses.size() < 2 || edges.empty()) return;
    const std::size_t count = poses.size();
    const auto isFixed = [&](std::size_t i) { return i == 0 || (i < fixed.size() && fixed[i]); };
    // First pose and verified static keyframes are fixed. Numeric SE(3) Jacobians keep the optimizer correct
    // for both rotation and translation residuals; sparse LDLT keeps memory
    // bounded for hour-long captures.
    const int dimension = static_cast<int>((count - 1) * 6);
    constexpr double epsilon = 1e-5;
    for (int outer = 0; outer < 15; ++outer) {
        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(edges.size() * 144 + static_cast<std::size_t>(dimension));
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(dimension);
        double cost = 0.0;
        for (const auto& edge : edges) {
            if (edge.a < 0 || edge.b < 0 || edge.a >= static_cast<int>(count) || edge.b >= static_cast<int>(count)) continue;
            const Mat4f baseA = poses[static_cast<std::size_t>(edge.a)];
            const Mat4f baseB = poses[static_cast<std::size_t>(edge.b)];
            const Vec6d residual = poseGraphResidual(baseA, baseB, edge.measurement);
            const double norm = residual.norm();
            // Consecutive odometry edges define the locally verified shape of
            // the trajectory and must stay quadratic.  Robustify only loop
            // closures; down-weighting odometry while making every loop eight
            // times stronger lets one false place match tear the whole map.
            const double huber = edge.loop && norm > 0.30
                                     ? 0.30 / std::max(norm, 1e-9)
                                     : 1.0;
            const double weight = (edge.loop ? 2.0 : 1.0) * huber;
            cost += weight * residual.squaredNorm();
            Eigen::Matrix<double, 6, 6> jacA = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 6> jacB = Eigen::Matrix<double, 6, 6>::Zero();
            for (int column = 0; column < 6; ++column) {
                Vec6d delta = Vec6d::Zero();
                delta[column] = epsilon;
                jacA.col(column) = (poseGraphResidual(applySe3Left(baseA, delta), baseB, edge.measurement) - residual) / epsilon;
                jacB.col(column) = (poseGraphResidual(baseA, applySe3Left(baseB, delta), edge.measurement) - residual) / epsilon;
            }
            auto addBlock = [&](int node, const Eigen::Matrix<double, 6, 6>& block) {
                if (isFixed(node)) return;
                const int rowBase = (node - 1) * 6;
                for (int row = 0; row < 6; ++row) for (int column = 0; column < 6; ++column) {
                    triplets.emplace_back(rowBase + row, rowBase + column, weight * block(row, column));
                }
            };
            auto addCross = [&](int rowNode, int columnNode, const Eigen::Matrix<double, 6, 6>& block) {
                if (isFixed(rowNode) || isFixed(columnNode)) return;
                const int rowBase = (rowNode - 1) * 6;
                const int columnBase = (columnNode - 1) * 6;
                for (int row = 0; row < 6; ++row) for (int column = 0; column < 6; ++column) {
                    triplets.emplace_back(rowBase + row, columnBase + column, weight * block(row, column));
                }
            };
            addBlock(edge.a, jacA.transpose() * jacA);
            addBlock(edge.b, jacB.transpose() * jacB);
            addCross(edge.a, edge.b, jacA.transpose() * jacB);
            addCross(edge.b, edge.a, jacB.transpose() * jacA);
            if (!isFixed(edge.a)) rhs.segment<6>((edge.a - 1) * 6) -= weight * jacA.transpose() * residual;
            if (!isFixed(edge.b)) rhs.segment<6>((edge.b - 1) * 6) -= weight * jacB.transpose() * residual;
        }
        constexpr double damping = 1e-4;
        for (int i = 0; i < dimension; ++i) triplets.emplace_back(i, i, damping);
        Eigen::SparseMatrix<double> hessian(dimension, dimension);
        hessian.setFromTriplets(triplets.begin(), triplets.end());
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
        solver.compute(hessian);
        if (solver.info() != Eigen::Success) throw std::runtime_error("pose graph sparse factorization failed");
        const Eigen::VectorXd solution = solver.solve(rhs);
        if (solver.info() != Eigen::Success || !solution.allFinite()) throw std::runtime_error("pose graph solve failed");
        double largest = 0.0;
        for (std::size_t node = 1; node < count; ++node) {
            if (isFixed(node)) continue;
            Vec6d increment = solution.segment<6>(static_cast<int>((node - 1) * 6));
            const double scale = std::min(1.0, 0.25 / std::max(0.25, increment.norm()));
            increment *= scale;
            poses[node] = applySe3Left(poses[node], increment);
            largest = std::max(largest, increment.norm());
        }
        std::cout << "pose graph SE3 GN " << outer + 1 << " cost=" << cost << " step=" << largest << '\n';
        if (largest < 1e-5) break;
    }
}

#if defined(OFFLINE_HAVE_CERES)
// Ceres residual for one relative SE(3) constraint.  Parameter blocks use
// Ceres' Hamilton layout [w, x, y, z] and a world-frame translation.  The
// edge measurement is T_b^{-1} T_a, matching poseGraphResidual() above.
struct CeresSe3EdgeCost {
    std::array<double, 4> measurementQuaternion{};
    std::array<double, 3> measurementTranslation{};
    double sqrtWeight = 1.0;

    template <typename T>
    bool operator()(const T* const quaternionA, const T* const translationA,
                    const T* const quaternionB, const T* const translationB,
                    T* residuals) const {
        T inverseA[4] = {quaternionA[0], -quaternionA[1], -quaternionA[2], -quaternionA[3]};
        T inverseB[4] = {quaternionB[0], -quaternionB[1], -quaternionB[2], -quaternionB[3]};
        T relativeQuaternion[4];
        ceres::QuaternionProduct(inverseB, quaternionA, relativeQuaternion);
        T measurementInverse[4] = {T(measurementQuaternion[0]), -T(measurementQuaternion[1]),
                                   -T(measurementQuaternion[2]), -T(measurementQuaternion[3])};
        T errorQuaternion[4];
        ceres::QuaternionProduct(measurementInverse, relativeQuaternion, errorQuaternion);
        T rotationError[3];
        ceres::QuaternionToAngleAxis(errorQuaternion, rotationError);

        T translationDifference[3] = {
            translationA[0] - translationB[0],
            translationA[1] - translationB[1],
            translationA[2] - translationB[2]};
        T relativeTranslation[3];
        ceres::QuaternionRotatePoint(inverseB, translationDifference, relativeTranslation);
        T measuredDifference[3] = {
            relativeTranslation[0] - T(measurementTranslation[0]),
            relativeTranslation[1] - T(measurementTranslation[1]),
            relativeTranslation[2] - T(measurementTranslation[2])};
        T translationError[3];
        ceres::QuaternionRotatePoint(measurementInverse, measuredDifference, translationError);
        for (int i = 0; i < 3; ++i) {
            residuals[i] = T(sqrtWeight) * rotationError[i];
            residuals[i + 3] = T(sqrtWeight) * translationError[i];
        }
        return true;
    }
};

void optimizeSe3PoseGraphCeres(std::vector<Mat4f>& poses,
                               const std::vector<PoseGraphEdge>& edges,
                               const std::vector<bool>& fixed = {}) {
    if (poses.size() < 2 || edges.empty()) return;
    const std::size_t count = poses.size();
    std::vector<std::array<double, 4>> quaternions(count);
    std::vector<std::array<double, 3>> translations(count);
    for (std::size_t i = 0; i < count; ++i) {
        const Eigen::Quaternionf quaternion(poses[i].block<3, 3>(0, 0));
        quaternions[i] = {quaternion.w(), quaternion.x(), quaternion.y(), quaternion.z()};
        const auto translation = poses[i].block<3, 1>(0, 3).cast<double>();
        translations[i] = {translation.x(), translation.y(), translation.z()};
    }

    ceres::Problem problem;
    for (std::size_t i = 0; i < count; ++i) {
        problem.AddParameterBlock(quaternions[i].data(), 4);
        problem.AddParameterBlock(translations[i].data(), 3);
        problem.SetManifold(quaternions[i].data(), new ceres::QuaternionManifold());
    }
    for (std::size_t i = 0; i < count; ++i) if (i == 0 || (i < fixed.size() && fixed[i])) {
        problem.SetParameterBlockConstant(quaternions[i].data());
        problem.SetParameterBlockConstant(translations[i].data());
    }

    for (const auto& edge : edges) {
        if (edge.a < 0 || edge.b < 0 || edge.a >= static_cast<int>(count) ||
            edge.b >= static_cast<int>(count) || edge.a == edge.b) continue;
        const Eigen::Quaternionf measuredQuaternion(edge.measurement.block<3, 3>(0, 0));
        const auto measuredTranslation = edge.measurement.block<3, 1>(0, 3).cast<double>();
        auto* functor = new CeresSe3EdgeCost();
        functor->measurementQuaternion = {measuredQuaternion.w(), measuredQuaternion.x(),
                                           measuredQuaternion.y(), measuredQuaternion.z()};
        functor->measurementTranslation = {measuredTranslation.x(), measuredTranslation.y(),
                                           measuredTranslation.z()};
        functor->sqrtWeight = std::sqrt(edge.loop ? 2.0 : 1.0);
        auto* cost = new ceres::AutoDiffCostFunction<CeresSe3EdgeCost, 6, 4, 3, 4, 3>(functor);
        // Keep sequential LiDAR odometry fully quadratic. Only uncertain loop
        // closures receive a robust loss, matching the usual pose-graph
        // treatment of trusted odometry and potentially false place matches.
        ceres::LossFunction* loss = edge.loop ? new ceres::HuberLoss(0.30) : nullptr;
        problem.AddResidualBlock(cost, loss,
                                 quaternions[static_cast<std::size_t>(edge.a)].data(),
                                 translations[static_cast<std::size_t>(edge.a)].data(),
                                 quaternions[static_cast<std::size_t>(edge.b)].data(),
                                 translations[static_cast<std::size_t>(edge.b)].data());
    }

    ceres::Solver::Options solverOptions;
    solverOptions.max_num_iterations = 80;
    solverOptions.max_num_consecutive_invalid_steps = 3;
    solverOptions.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    solverOptions.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
    solverOptions.num_threads = 1;
    solverOptions.logging_type = ceres::SILENT;
    solverOptions.minimizer_progress_to_stdout = false;
    solverOptions.function_tolerance = 1e-7;
    solverOptions.gradient_tolerance = 1e-10;
    solverOptions.parameter_tolerance = 1e-7;
    ceres::Solver::Summary summary;
    ceres::Solve(solverOptions, &problem, &summary);
    if (!summary.IsSolutionUsable() || !std::isfinite(summary.final_cost) ||
        summary.final_cost > summary.initial_cost) {
        throw std::runtime_error("Ceres pose graph solve failed: " + summary.BriefReport());
    }
    if (summary.termination_type == ceres::NO_CONVERGENCE) {
        // Reaching the iteration limit is not by itself a reason to discard a
        // useful global correction. The caller performs an independent local
        // odometry/continuity audit before any optimized pose reaches fusion.
        std::cout << "warning: Ceres reached its iteration limit; validating the partial solution\n";
    }
    std::cout << "pose graph Ceres SE3 " << summary.BriefReport()
              << " initial_cost=" << summary.initial_cost
              << " final_cost=" << summary.final_cost << '\n';
    for (std::size_t i = 0; i < count; ++i) {
        if (i == 0 || (i < fixed.size() && fixed[i])) continue;
        Eigen::Quaternionf quaternion(static_cast<float>(quaternions[i][0]),
                                      static_cast<float>(quaternions[i][1]),
                                      static_cast<float>(quaternions[i][2]),
                                      static_cast<float>(quaternions[i][3]));
        quaternion.normalize();
        poses[i].setIdentity();
        poses[i].block<3, 3>(0, 0) = quaternion.toRotationMatrix();
        poses[i](0, 3) = static_cast<float>(translations[i][0]);
        poses[i](1, 3) = static_cast<float>(translations[i][1]);
        poses[i](2, 3) = static_cast<float>(translations[i][2]);
    }
}
#endif

bool poseGraphSolutionSane(const std::vector<Mat4f>& original,
                           const std::vector<Mat4f>& optimized,
                           std::string& reason) {
    if (original.size() != optimized.size() || original.empty()) {
        reason = "pose count changed";
        return false;
    }
    Mat4f previousCorrection = optimized.front() * original.front().inverse();
    for (std::size_t i = 0; i < optimized.size(); ++i) {
        if (!optimized[i].allFinite()) {
            reason = "non-finite optimized pose";
            return false;
        }
        const Mat4f correction = optimized[i] * original[i].inverse();
        if (i == 0) {
            previousCorrection = correction;
            continue;
        }
        const Mat4f correctionJump = correction * previousCorrection.inverse();
        const double jumpTranslation = correctionJump.block<3, 1>(0, 3).norm();
        const double jumpRotation = rotationAngleDeg(correctionJump, Mat4f::Identity());
        // Global drift correction may be metres over a long route, but it
        // must vary smoothly between adjacent keyframes. A discontinuity here
        // produces exactly the branches and duplicated rooms seen in fusion.
        if (!std::isfinite(jumpTranslation) || !std::isfinite(jumpRotation) ||
            jumpTranslation > 0.30 || jumpRotation > 6.0) {
            std::ostringstream out;
            out << "correction discontinuity at keyframe " << i << " ("
                << jumpTranslation << " m, " << jumpRotation << " deg)";
            reason = out.str();
            return false;
        }
        const Mat4f originalRelative = original[i].inverse() * original[i - 1];
        const Mat4f optimizedRelative = optimized[i].inverse() * optimized[i - 1];
        const Mat4f localChange = originalRelative.inverse() * optimizedRelative;
        const double localTranslation = localChange.block<3, 1>(0, 3).norm();
        const double localRotation = rotationAngleDeg(localChange, Mat4f::Identity());
        if (!std::isfinite(localTranslation) || !std::isfinite(localRotation) ||
            localTranslation > 0.20 || localRotation > 4.0) {
            std::ostringstream out;
            out << "local odometry deformation at keyframe " << i << " ("
                << localTranslation << " m, " << localRotation << " deg)";
            reason = out.str();
            return false;
        }
        previousCorrection = correction;
    }
    return true;
}

bool optimizeSe3PoseGraph(std::vector<Mat4f>& poses, const std::vector<PoseGraphEdge>& edges,
                          const std::vector<bool>& fixed = {}) {
    const std::vector<Mat4f> original = poses;
#if defined(OFFLINE_HAVE_CERES)
    try {
        optimizeSe3PoseGraphCeres(poses, edges, fixed);
    } catch (const std::exception& error) {
        // A malformed/ill-conditioned edge should not destroy an otherwise
        // usable reconstruction.  Keep the CPU Eigen solver as a deterministic
        // safety net and make the fallback explicit in the log.
        std::cerr << "Ceres pose graph failed (" << error.what()
                  << "); falling back to Eigen SE3 GN\n";
        poses = original;
        try {
            optimizeSe3PoseGraphEigen(poses, edges, fixed);
        } catch (const std::exception& fallbackError) {
            std::cerr << "Eigen pose graph failed (" << fallbackError.what()
                      << "); keeping front-end trajectory\n";
            poses = original;
            return false;
        }
    }
#else
    try {
        optimizeSe3PoseGraphEigen(poses, edges, fixed);
    } catch (const std::exception& error) {
        std::cerr << "Eigen pose graph failed (" << error.what()
                  << "); keeping front-end trajectory\n";
        poses = original;
        return false;
    }
#endif
    std::string reason;
    if (!poseGraphSolutionSane(original, poses, reason)) {
        std::cerr << "pose graph result rejected: " << reason
                  << "; keeping front-end trajectory\n";
        poses = original;
        return false;
    }
    return true;
}

using BtcCloud = pcl::PointCloud<pcl::PointXYZI>;
using BtcCloudPtr = BtcCloud::Ptr;

BtcCloudPtr btcInputCloud(const CloudPtr& cloud) {
    auto result = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
    if (!cloud) return result;
    result->reserve(cloud->size());
    for (const auto& point : *cloud) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) continue;
        pcl::PointXYZI converted;
        converted.x = point.x;
        converted.y = point.y;
        converted.z = point.z;
        converted.intensity = 1.0f;
        result->push_back(converted);
    }
    return result;
}

ConfigSetting makeBtcConfig(const Options& options) {
    // The values follow btc_descriptor/config/config_indoor.yaml, which is a
    // better starting point for the user's pipe/plant environment.  The
    // voxel/triangle ranges are still bounded for MID360's 60 m working range.
    // They are kept here rather than loading an OpenCV YAML file so this
    // offline executable remains ROS/OpenCV independent.
    ConfigSetting config;
    config.cloud_ds_size_ = 0.25;
    config.useful_corner_num_ = 500;
    config.plane_detection_thre_ = 0.01f;
    config.plane_merge_normal_thre_ = 0.10f;
    config.plane_merge_dis_thre_ = 0.30f;
    config.voxel_size_ = static_cast<float>(std::clamp(options.btcVoxelSize, 0.5, 3.0));
    config.voxel_init_num_ = 10;
    config.proj_plane_num_ = 2;
    config.proj_image_resolution_ = 0.2f;
    config.proj_image_high_inc_ = 0.1f;
    config.proj_dis_min_ = -1.0f;
    config.proj_dis_max_ = 4.0f;
    config.summary_min_thre_ = 6.0f;
    config.line_filter_enable_ = 0;
    config.descriptor_near_num_ = 15;
    config.descriptor_min_len_ = 1.0f;
    config.descriptor_max_len_ = 30.0f;
    config.non_max_suppression_radius_ = 1.0f;
    config.std_side_resolution_ = 0.2f;
    // A candidate only a few seconds after the current keyframe is usually
    // ordinary local overlap, not a revisit.  Do not let BTC turn adjacent
    // frames in a repeated corridor into high-weight global edges.
    config.skip_near_num_ = std::max(60, options.btcMinSeparation);
    config.candidate_num_ = std::max(1, options.btcMaxCandidates);
    config.rough_dis_threshold_ = 0.01f;
    config.similarity_threshold_ = static_cast<float>(std::clamp(options.btcSimilarityThreshold, 0.4, 0.95));
    config.icp_threshold_ = static_cast<float>(std::clamp(options.btcIcpThreshold, 0.1, 0.95));
    config.normal_threshold_ = 0.20f;
    config.dis_threshold_ = 0.50f;
    return config;
}

std::pair<std::vector<Mat4f>, int> optimizePoseGraphBtc(
    const std::vector<AcceptedScan>& accepted,
    const std::vector<CloudPtr>& keyClouds,
    const std::vector<int>& keyAcceptedIds,
    const Options& options) {
    std::vector<Mat4f> result;
    result.reserve(accepted.size());
    for (const auto& item : accepted) result.push_back(item.initialPose);
    if (!options.poseGraph || keyAcceptedIds.size() < 2 || keyClouds.size() != keyAcceptedIds.size()) {
        return {result, 0};
    }

    std::vector<Mat4f> keyPoses;
    keyPoses.reserve(keyAcceptedIds.size());
    for (int id : keyAcceptedIds) {
        if (id < 0 || id >= static_cast<int>(accepted.size())) return {result, 0};
        keyPoses.push_back(accepted[static_cast<std::size_t>(id)].initialPose);
    }

    ConfigSetting btcConfig = makeBtcConfig(options);
    BtcDescManager btcManager(btcConfig);
    btcManager.print_debug_info_ = false;
    std::vector<PoseGraphEdge> edges;
    edges.reserve(keyPoses.size() + keyPoses.size() / 5);
    for (std::size_t i = 1; i < keyPoses.size(); ++i) {
        edges.push_back({static_cast<int>(i - 1), static_cast<int>(i),
                         keyPoses[i].inverse() * keyPoses[i - 1], false});
    }

    int queries = 0;
    int candidates = 0;
    int geometricallyValidated = 0;
    int validated = 0;
    int rejected = 0;
    const int effectiveLoopSeparation = std::max({60, options.btcMinSeparation,
                                                   options.loopMinSeparation});
    struct BtcLoopProposal {
        int source{};
        int target{};
        RegistrationResult registration;
        double similarity{};
        std::size_t matchCount{};
        Mat4f worldCorrection{Mat4f::Identity()};
    };
    std::vector<BtcLoopProposal> proposals;
    proposals.reserve(keyClouds.size() / 20 + 1);
    for (std::size_t current = 0; current < keyClouds.size(); ++current) {
        const auto btcCloud = btcInputCloud(keyClouds[current]);
        std::vector<BTC> descriptors;
        if (!btcCloud || btcCloud->size() < 40) {
            ++rejected;
            std::cout << "BTC frame " << current << " skipped: too few points ("
                      << (btcCloud ? btcCloud->size() : 0) << ")\n";
            continue;
        }
        try {
            btcManager.GenerateBtcDescs(btcCloud, static_cast<int>(current), descriptors);
        } catch (const std::exception& error) {
            ++rejected;
            std::cout << "BTC frame " << current << " generation failed: " << error.what() << '\n';
            continue;
        }
        if (current >= static_cast<std::size_t>(effectiveLoopSeparation) && !descriptors.empty()) {
            ++queries;
            std::pair<int, double> loopResult{-1, 0.0};
            std::pair<Eigen::Vector3d, Eigen::Matrix3d> btcTransform{Eigen::Vector3d::Zero(),
                                                                      Eigen::Matrix3d::Identity()};
            std::vector<std::pair<BTC, BTC>> matches;
            try {
                btcManager.SearchLoop(descriptors, loopResult, btcTransform, matches);
            } catch (const std::exception& error) {
                ++rejected;
                std::cout << "BTC query " << current << " failed: " << error.what() << '\n';
                loopResult.first = -1;
            }
            if (loopResult.first >= 0 && loopResult.first < static_cast<int>(current)) {
                ++candidates;
                const int source = loopResult.first;
                // SearchLoop returns current -> candidate. Pose-graph edges
                // use candidate -> current, so invert it before the second,
                // independent PCL geometric check.
                Mat4f btcEdge = Mat4f::Identity();
                btcEdge.block<3, 3>(0, 0) = btcTransform.second.cast<float>();
                btcEdge.block<3, 1>(0, 3) = btcTransform.first.cast<float>();
                btcEdge = btcEdge.inverse();
                RegistrationResult validation;
                std::string validationReason;
                const bool valid = validateSymmetricLoop(
                    keyClouds[static_cast<std::size_t>(source)], keyClouds[current],
                    options.icpVoxel, btcEdge, options, validation, validationReason);
                if (valid) {
                    const Mat4f expectedTargetPose =
                        keyPoses[static_cast<std::size_t>(source)] * validation.transform.inverse();
                    const Mat4f correction = expectedTargetPose * keyPoses[current].inverse();
                    proposals.push_back({source, static_cast<int>(current), validation,
                                         loopResult.second, matches.size(), correction});
                    ++geometricallyValidated;
                    std::cout << "BTC geometrically valid candidate " << source << "->" << current
                              << " similarity=" << loopResult.second
                              << " matches=" << matches.size()
                              << " fitness=" << validation.fitness
                              << " rmse=" << validation.rmse << '\n';
                } else {
                    ++rejected;
                    std::cout << "BTC candidate " << source << "->" << current
                              << " rejected by symmetric validation (" << validationReason
                              << ") fitness=" << validation.fitness
                              << " rmse=" << validation.rmse << '\n';
                }
            }
        }
        // Add only after querying so the current frame cannot match itself.
        if (!descriptors.empty()) btcManager.AddBtcDescs(descriptors);
        if (current == 0 || (current + 1) % 10 == 0) {
            std::cout << "BTC frame " << current + 1 << "/" << keyClouds.size()
                      << " descriptors=" << descriptors.size() << '\n';
        }
    }
    // A repeated wall can pass bidirectional ICP once by chance. A real
    // revisit normally persists for several neighbouring keyframes and gives
    // them nearly the same world-frame correction. Require that temporal
    // evidence, except for an exceptionally strong descriptor+geometry match.
    std::vector<int> acceptedLoopTargets;
    acceptedLoopTargets.reserve(proposals.size());
    for (std::size_t i = 0; i < proposals.size(); ++i) {
        const auto& proposal = proposals[i];
        bool supported = proposal.registration.fitness >= 0.90 &&
                         proposal.registration.rmse <= 0.05 &&
                         proposal.matchCount >= 6;
        for (std::size_t j = 0; j < proposals.size() && !supported; ++j) {
            if (i == j) continue;
            const auto& neighbour = proposals[j];
            const int targetGap = std::abs(proposal.target - neighbour.target);
            const int sourceGap = std::abs(proposal.source - neighbour.source);
            if (targetGap == 0 || targetGap > 12 || sourceGap > 12) continue;
            const Mat4f correctionDifference =
                proposal.worldCorrection * neighbour.worldCorrection.inverse();
            const double translationDifference =
                correctionDifference.block<3, 1>(0, 3).norm();
            const double rotationDifference =
                rotationAngleDeg(correctionDifference, Mat4f::Identity());
            supported = std::isfinite(translationDifference) &&
                        std::isfinite(rotationDifference) &&
                        translationDifference <= 1.0 && rotationDifference <= 12.0;
        }
        if (!supported) {
            ++rejected;
            std::cout << "BTC candidate " << proposal.source << "->" << proposal.target
                      << " rejected: no temporally consistent neighbour\n";
            continue;
        }
        const bool redundant = std::any_of(
            acceptedLoopTargets.begin(), acceptedLoopTargets.end(),
            [&](int target) { return std::abs(target - proposal.target) < 5; });
        if (redundant) continue;
        edges.push_back({proposal.source, proposal.target,
                         proposal.registration.transform, true});
        acceptedLoopTargets.push_back(proposal.target);
        ++validated;
        std::cout << "BTC loop committed " << proposal.source << "->" << proposal.target
                  << " fitness=" << proposal.registration.fitness
                  << " rmse=" << proposal.registration.rmse << '\n';
    }
    std::cout << "BTC summary: queries=" << queries
              << " candidates=" << candidates
              << " geometric=" << geometricallyValidated
              << " validated=" << validated
              << " rejected=" << rejected << '\n';
    if (validated == 0) return {result, 0};

    std::vector<bool> fixed;
    for (int id : keyAcceptedIds) fixed.push_back(accepted[static_cast<std::size_t>(id)].stationaryLocked);
    if (!optimizeSe3PoseGraph(keyPoses, edges, fixed)) return {result, 0};
    std::vector<Mat4f> corrections;
    corrections.reserve(keyPoses.size());
    for (std::size_t i = 0; i < keyPoses.size(); ++i) {
        corrections.push_back(keyPoses[i] *
                             accepted[static_cast<std::size_t>(keyAcceptedIds[i])].initialPose.inverse());
    }
    int lastStatic = -1;
    for (std::size_t i = 0; i < accepted.size(); ++i)
        if (accepted[i].stationaryLocked) lastStatic = static_cast<int>(i);
    std::size_t right = 0;
    for (std::size_t i = 0; i < accepted.size(); ++i) {
        if (accepted[i].stationaryLocked) { result[i] = accepted[i].initialPose; continue; }
        while (right < keyAcceptedIds.size() && keyAcceptedIds[right] < static_cast<int>(i)) ++right;
        Mat4f correction = corrections.front();
        if (right >= corrections.size()) correction = corrections.back();
        else if (right > 0) {
            const int left = static_cast<int>(right - 1);
            const int rightId = keyAcceptedIds[right];
            const int leftId = std::max(lastStatic, keyAcceptedIds[static_cast<std::size_t>(left)]);
            const double alpha = (i - leftId) / static_cast<double>(std::max(1, rightId - leftId));
            correction = interpolatePose(corrections[static_cast<std::size_t>(left)], corrections[right], alpha);
        }
        result[i] = correction * accepted[i].initialPose;
    }
    return {result, validated};
}

std::pair<std::vector<Mat4f>, int> optimizePoseGraph(const std::vector<AcceptedScan>& accepted,
                                                       const std::vector<CloudPtr>& keyClouds,
                                                       const std::vector<int>& keyAcceptedIds,
                                                       const Options& options) {
    if (options.btcLoop) {
        // Do not silently switch place-recognition models after BTC rejected
        // all candidates. That bypassed BTC's temporal-consistency checks and
        // allowed an isolated Scan Context match to deform the map. Scan
        // Context remains explicitly available through --no-btc-loop.
        return optimizePoseGraphBtc(accepted, keyClouds, keyAcceptedIds, options);
    }
    std::vector<Mat4f> result;
    result.reserve(accepted.size());
    for (const auto& item : accepted) result.push_back(item.initialPose);
    if (!options.poseGraph || keyAcceptedIds.size() < 2) return {result, 0};
    std::vector<Mat4f> keyPoses;
    keyPoses.reserve(keyAcceptedIds.size());
    for (int id : keyAcceptedIds) keyPoses.push_back(accepted[static_cast<std::size_t>(id)].initialPose);
    std::vector<ScanContext> signatures;
    signatures.reserve(keyClouds.size());
    for (const auto& cloud : keyClouds) signatures.push_back(makeScanContext(cloud));
    std::vector<PoseGraphEdge> edges;
    for (std::size_t i = 1; i < keyPoses.size(); ++i) {
        edges.push_back({static_cast<int>(i - 1), static_cast<int>(i), keyPoses[i].inverse() * keyPoses[i - 1], false});
    }
    int loops = 0;
    const int effectiveLoopSeparation = std::max(60, options.loopMinSeparation);
    std::vector<int> acceptedLoopTargets;
    acceptedLoopTargets.reserve(keyPoses.size() / 10 + 1);
    for (std::size_t target = 0; target < keyPoses.size(); ++target) {
        if (target < static_cast<std::size_t>(effectiveLoopSeparation)) continue;
        struct Candidate { double ringScore; double score; int source; };
        std::vector<Candidate> candidates;
            for (std::size_t source = 0; source + static_cast<std::size_t>(effectiveLoopSeparation) <= target; ++source) {
            const double distance = (keyPoses[source].block<3, 1>(0, 3) - keyPoses[target].block<3, 1>(0, 3)).norm();
            const double ringDistance = (Eigen::Map<const Eigen::VectorXf>(signatures[source].ringKey.data(),
                                                                            kScanContextRings) -
                                         Eigen::Map<const Eigen::VectorXf>(signatures[target].ringKey.data(),
                                                                            kScanContextRings)).norm();
            const double positionScore = std::min(1.0, distance / std::max(0.1, options.loopSearchRadius));
            if (distance <= options.loopSearchRadius || ringDistance <= 0.45) {
                candidates.push_back({ringDistance, positionScore, static_cast<int>(source)});
            }
        }
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            return a.ringScore + 0.2 * a.score < b.ringScore + 0.2 * b.score;
        });
        const std::size_t retrievalLimit = static_cast<std::size_t>(std::max(8, options.maxLoopCandidates * 6));
        if (candidates.size() > retrievalLimit) candidates.resize(retrievalLimit);
        for (auto& candidate : candidates) {
            candidate.score = scanContextDistance(signatures[static_cast<std::size_t>(candidate.source)],
                                                  signatures[target]);
        }
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            return a.score < b.score;
        });
        if (candidates.size() > static_cast<std::size_t>(options.maxLoopCandidates)) candidates.resize(options.maxLoopCandidates);
        // Validate candidates geometrically, then keep only the single best
        // loop for this target keyframe. Adding several visually similar
        // loop edges to one target over-constrains repetitive pipes/walls and
        // can tear an otherwise consistent trajectory during global solve.
        bool acceptedLoopForTarget = false;
        double bestLoopFitness = -1.0;
        double bestLoopRmse = std::numeric_limits<double>::infinity();
        int bestLoopSource = -1;
        RegistrationResult bestLoopRegistration;
        for (const auto& candidate : candidates) {
            const int source = candidate.source;
            const Mat4f initial = loopInitialTransform(keyClouds[static_cast<std::size_t>(source)],
                                                       keyClouds[target], keyPoses[static_cast<std::size_t>(source)],
                                                       keyPoses[target]);
            RegistrationResult registration;
            std::string registrationReason;
            if (!validateSymmetricLoop(keyClouds[static_cast<std::size_t>(source)],
                                       keyClouds[target], options.icpVoxel, initial,
                                       options, registration, registrationReason)) continue;
            if (!acceptedLoopForTarget || registration.fitness > bestLoopFitness ||
                (registration.fitness == bestLoopFitness && registration.rmse < bestLoopRmse)) {
                acceptedLoopForTarget = true;
                bestLoopFitness = registration.fitness;
                bestLoopRmse = registration.rmse;
                bestLoopSource = source;
                bestLoopRegistration = registration;
            }
        }
        if (acceptedLoopForTarget && bestLoopSource >= 0) {
            const bool clusteredWithPreviousTarget = std::any_of(
                acceptedLoopTargets.begin(), acceptedLoopTargets.end(),
                [&](int previousTarget) {
                    return std::abs(previousTarget - static_cast<int>(target)) < 30;
                });
            if (clusteredWithPreviousTarget) continue;
            edges.push_back({bestLoopSource, static_cast<int>(target), bestLoopRegistration.transform, true});
            acceptedLoopTargets.push_back(static_cast<int>(target));
            ++loops;
            std::cout << "loop " << bestLoopSource << "->" << target << " fitness=" << bestLoopFitness
                      << " rmse=" << bestLoopRmse << '\n';
        }
    }
    if (loops == 0) return {result, 0};
    std::vector<bool> fixed;
    for (int id : keyAcceptedIds) fixed.push_back(accepted[static_cast<std::size_t>(id)].stationaryLocked);
    if (!optimizeSe3PoseGraph(keyPoses, edges, fixed)) return {result, 0};
    std::vector<Mat4f> corrections;
    corrections.reserve(keyPoses.size());
    for (std::size_t i = 0; i < keyPoses.size(); ++i) corrections.push_back(keyPoses[i] * accepted[static_cast<std::size_t>(keyAcceptedIds[i])].initialPose.inverse());
    const auto& acceptedStamps = accepted;
    int lastStatic = -1;
    for (std::size_t i = 0; i < accepted.size(); ++i)
        if (accepted[i].stationaryLocked) lastStatic = static_cast<int>(i);
    std::size_t right = 0;
    for (std::size_t i = 0; i < accepted.size(); ++i) {
        if (accepted[i].stationaryLocked) { result[i] = accepted[i].initialPose; continue; }
        while (right < keyAcceptedIds.size() && keyAcceptedIds[right] < static_cast<int>(i)) ++right;
        Mat4f correction = corrections.front();
        if (right >= corrections.size()) correction = corrections.back();
        else if (right > 0) {
            const int left = static_cast<int>(right - 1);
            const int rightId = keyAcceptedIds[right];
            const int leftId = std::max(lastStatic, keyAcceptedIds[static_cast<std::size_t>(left)]);
            const double alpha = (i - leftId) / static_cast<double>(rightId - leftId);
            correction = interpolatePose(corrections[static_cast<std::size_t>(left)], corrections[right], alpha);
        }
        result[i] = correction * acceptedStamps[i].initialPose;
    }
    return {result, loops};
}

Options parseOptions(int argc, char** argv) {
    if (argc < 2) throw std::runtime_error("usage: offline_reconstruct_cpp ROOT [options]");
    if (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
        std::cout << "usage: offline_reconstruct_cpp ROOT --output OUT.ply [options]\n"
                  << "  --icp-voxel M --map-voxel M --lidar-map-voxel M (output default 0.010 m)\n"
                  << "  --lio-voxel M --lio-plane-threshold M2 (FAST-LIO map)\n"
                  << "  --blind M --max-range M (LiDAR range limits)\n"
                  << "  --max-scans N --denoise-std S --isolation-radius M --isolation-min-neighbors N\n"
                  << "  --no-multiview-support --min-frame-support N --support-radius M --support-min-neighbors N\n"
                  << "  --no-edge-plane-denoise --edge-plane-k N --edge-plane-residual M\n"
                  << "  --no-surface-fusion --surface-radius M --surface-max-displacement M\n"
                  << "  --surface-mode sheets|legacy (default sheets)\n"
                  << "  --surface-multiscale (default) --surface-single-scale (previous sheets comparison)\n"
                  << "  --surface-wide-support (default) --surface-nearest-support\n"
                  << "  --surface-reconstruction-radius M --surface-reconstruction-max-displacement M\n"
                  << "  --surface-reconstruction-strength S (0 < S <= 1; default 0.90)\n"
                  << "  --surface-fine-guard (default precise local feature protection); --no-surface-fine-guard\n"
                  << "  --surface-details (default small-scale curved surfaces); --no-surface-details\n"
                  << "  --surface-layers (experimental opposing-view thin faces; default off)\n"
                  << "  --surface-audit-dir NEW_DIR (export accepted VXF4 observations for comparison)\n"
                  << "  --surface-strength S (0 < S <= 1; default 0.35)\n"
                  << "  --adaptive-planar (default) --no-adaptive-planar\n"
                  << "  --model-consensus (default) --no-model-consensus\n"
                  << "  --local-multi-scan (experimental, off by default) --no-local-multi-scan\n"
                  << "  --joint-window-scans N (5..250; experimental multi-scan window, default 15)\n"
                  << "  --surface-cleanup --no-surface-cleanup (default)\n"
                  << "  --point-to-plane (default adaptive voxel-plane front end) --gicp --eskf-prediction\n"
                  << "  --max-imu-rotation-correction DEG --no-startup-static-lock\n"
                  << "  --keyframe-stride N --max-pose-graph-keyframes N --no-pose-graph\n"
                  << "  --final-refinement (default) --no-final-refinement\n"
                  << "  --btc-loop (default) --no-btc-loop --btc-max-candidates N --btc-min-separation N\n"
                  << "  --btc-similarity S --btc-icp-threshold S --btc-voxel M\n"
                   << "  --min-image-sharpness S --image-cache-size N\n"
                   << "  --rgb-clock header|receive (default header) --image-time-offset S\n"
                   << "  --camera-extrinsics YAML | --current-camera-extrinsics | --capture-camera-extrinsics (default)\n"
                   << "  --external-imu-trajectory TUM (offline GLIM replay; world-from-IMU)\n"
                   << "  --max-rgb-pairing S (default 0.075 s)\n"
                   << "  --rgb-direct-color (default: original photo RGB, no camera/colour adjustment)\n"
                   << "  --rgb-occlusion-check | --no-rgb-occlusion-check (default off)\n"
                   << "  --rgb-ranked-color (optional legacy view-quality ranking)\n"
                   << "  --rgb-photometric-refinement --rgb-geometric-refinement (optional; default off)\n"
                   << "  --no-rgb-keyframes --rgb-keyframe-distance M --rgb-keyframe-angle DEG\n"
                   << "  --rgb-keyframe-seconds S --rgb-average-color --no-rgb-surface-fusion\n"
                   << "  --rgb-scan-candidates (diagnostic: limit RGB to initial per-scan projections)\n"
                   << "  --export-rgb-keyframes (only photos supplying final RGB points; default no photo copies)\n"
                   << "  --no-rgb-map-reprojection (diagnostic: use per-scan colour without accumulated visibility)\n"
                   << "  --no-rgb-coverage-selection (diagnostic: keep only scan-paired photo candidates)\n"
                   << "  --no-rgb-photometric-refinement (disable validated multi-view camera adjustment)\n"
                   << "  --no-rgb-geometric-refinement (disable geometric polish after photometric adjustment)\n"
                   << "  --no-rgb-exposure-correction (keep original photo brightness)\n"
                   << "  --lidar-color-mode edges|height|range|reflectivity (default reflectivity)\n"
                   << "  --intensity-palette bgyr|gray (default bgyr)\n"
                   << "  --intensity-auto (default: global P02-P98 display range)\n"
                   << "  --intensity-fixed --intensity-min LOW --intensity-max HIGH (manual display range)\n"
                   << "  --spatial-bundle (experimental global spatial BA) --lidar-only\n"
                   << "  --lidar-color-near M --lidar-color-far M (default 0..12 m)\n"
                   << "  --export-normals --normal-radius M\n"
                   << "  --preview-dir DIR --preview-interval N --preview-voxel M --no-preview\n"
                  << "  --resume-fusion (recover existing .offline_fusion_cpp chunks)\n";
        std::exit(0);
    }
    Options options;
    options.root = fs::absolute(fs::path(argv[1]));
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value after " + arg);
            return argv[++i];
        };
        // Keep the experimental surface controls outside the large legacy
        // else-if chain (MSVC has a limit on nested control statements).
        if (arg == "--surface-mode") {
            const auto mode=next();
            if(mode!="legacy" && mode!="sheets")throw std::runtime_error("surface mode must be legacy or sheets");
            options.surface.reconstructSurface=mode=="sheets";continue;
        }
        if (arg == "--surface-reconstruction-radius") {options.surface.reconstructionRadius=std::stod(next());continue;}
        if (arg == "--surface-wide-support") {options.surface.reconstructionWideSupport=true;continue;}
        if (arg == "--surface-multiscale") {options.surface.reconstructionMultiscale=true;options.surface.reconstructionWideSupport=true;continue;}
        if (arg == "--surface-single-scale") {options.surface.reconstructionMultiscale=false;continue;}
        if (arg == "--surface-nearest-support") {options.surface.reconstructionWideSupport=false;continue;}
        if (arg == "--surface-fine-guard") {options.surface.reconstructionFineGuard=true;continue;}
        if (arg == "--no-surface-fine-guard") {options.surface.reconstructionFineGuard=false;continue;}
        if (arg == "--surface-details") {options.surface.reconstructionDetails=true;continue;}
        if (arg == "--no-surface-details") {options.surface.reconstructionDetails=false;continue;}
        if (arg == "--surface-layers") {options.surface.reconstructionLayers=true;continue;}
        if (arg == "--no-surface-layers") {options.surface.reconstructionLayers=false;continue;}
        if (arg == "--surface-audit-dir") {options.surfaceAuditDir=fs::absolute(next());continue;}
        if (arg == "--surface-reconstruction-max-displacement") {options.surface.reconstructionMaxDisplacement=std::stod(next());continue;}
        if (arg == "--surface-reconstruction-strength") {options.surface.reconstructionStrength=std::stod(next());continue;}
        if (arg == "--intensity-auto") {options.intensityAuto=true;continue;}
        if (arg == "--intensity-fixed") {options.intensityAuto=false;continue;}
        if (arg == "--no-rgb-patch-consistency") {options.rgbPatchConsistency = false; continue;}
        if (arg == "--rgb-patch-consistency") {options.rgbPatchConsistency = true; options.rgbMultiViewBlend = false; continue;}
        if (arg == "--rgb-patch-size") {options.rgbPatchSize = std::stod(next()); continue;}
        if (arg == "--no-rgb-color-harmonization") {options.rgbColorHarmonization = false; continue;}
        if (arg == "--rgb-color-harmonization") {options.rgbColorHarmonization = true; continue;}
        if (arg == "--no-rgb-multiview-blend") {options.rgbMultiViewBlend = false; continue;}
        if (arg == "--rgb-multiview-blend") {options.rgbMultiViewBlend = true; options.rgbPatchConsistency = false; continue;}
        if (arg == "--no-rgb-seam-leveling") {options.rgbSeamLeveling = false; continue;}
        if (arg == "--rgb-seam-leveling") {options.rgbSeamLeveling = true; continue;}
        if (arg == "--recolor-from") {options.recolorFrom = fs::absolute(next()); continue;}
        if (arg == "--output") options.output = fs::path(next());
        else if (arg == "--camera-extrinsics") options.cameraExtrinsics = fs::absolute(next());
        else if (arg == "--current-camera-extrinsics") options.currentCameraExtrinsics = true;
        else if (arg == "--external-imu-trajectory") options.externalImuTrajectory = fs::absolute(next());
        else if (arg == "--capture-camera-extrinsics") options.captureCameraExtrinsics = true;
        else if (arg == "--icp-voxel") options.icpVoxel = std::stof(next());
        else if (arg == "--map-voxel") options.mapVoxel = std::stof(next());
        else if (arg == "--lidar-map-voxel") options.lidarMapVoxel = std::stof(next());
        else if (arg == "--surface-fusion") options.surfaceFusion = true;
        else if (arg == "--no-surface-fusion") options.surfaceFusion = false;
        else if (arg == "--surface-radius") options.surface.radius = std::stod(next());
        else if (arg == "--surface-strength") options.surface.strength = std::stod(next());
        else if (arg == "--no-adaptive-planar") options.surface.adaptivePlanar = false;
        else if (arg == "--adaptive-planar") options.surface.adaptivePlanar = true;
        else if (arg == "--no-model-consensus") options.surface.modelConsensus = false;
        else if (arg == "--model-consensus") options.surface.modelConsensus = true;
        else if (arg == "--surface-max-displacement") options.surface.maxDisplacement = std::stod(next());
        else if (arg == "--surface-cleanup") options.surface.cleanup = true;
        else if (arg == "--no-surface-cleanup") options.surface.cleanup = false;
        else if (arg == "--lio-voxel") options.lioVoxelOverride = std::stod(next());
        else if (arg == "--lio-plane-threshold") options.lioPlaneThresholdOverride = std::stod(next());
        else if (arg == "--blind") options.blind = std::stod(next());
        else if (arg == "--max-range") options.maxRange = std::stod(next());
        else if (arg == "--lidar-color-mode") options.lidarColorMode = next();
        else if (arg == "--intensity-palette") {
            const auto palette=next();
            if (palette!="bgyr" && palette!="gray") throw std::runtime_error("intensity palette must be bgyr or gray");
            options.intensityGray=palette=="gray";
        }
        else if (arg == "--intensity-min") {options.intensityLow = std::stod(next());options.intensityAuto=false;}
        else if (arg == "--intensity-max") {options.intensityHigh = std::stod(next());options.intensityAuto=false;}
        else if (arg == "--lidar-color-near") options.lidarColorNear = std::stod(next());
        else if (arg == "--lidar-color-far") options.lidarColorFar = std::stod(next());
        else if (arg == "--lidar-color-gamma") options.lidarColorGamma = std::stod(next());
        else if (arg == "--lidar-color-bands") options.lidarColorBands = std::stoi(next());
        else if (arg == "--export-normals") options.exportNormals = true;
        else if (arg == "--normal-radius") options.normalRadius = std::stof(next());
        else if (arg == "--min-image-sharpness") options.minImageSharpness = std::stod(next());
        else if (arg == "--image-cache-size") options.imageCacheSize = static_cast<std::size_t>(std::stoull(next()));
        else if (arg == "--rgb-clock") options.rgbClock = lower(next());
        else if (arg == "--image-time-offset") options.imageTimeOffsetOverride = std::stod(next());
        else if (arg == "--max-rgb-pairing") options.maxRgbPairingSec = std::stod(next());
        else if (arg == "--no-rgb-keyframes") options.rgbKeyframes = false;
        else if (arg == "--rgb-keyframes") options.rgbKeyframes = true;
        else if (arg == "--rgb-direct-color") options.rgbDirectColor = true;
        else if (arg == "--rgb-ranked-color") options.rgbDirectColor = false;
        else if (arg == "--rgb-occlusion-check") options.rgbOcclusionCheck = true;
        else if (arg == "--no-rgb-occlusion-check") options.rgbOcclusionCheck = false;
        else if (arg == "--rgb-keyframe-distance") options.rgbKeyframeTranslation = std::stod(next());
        else if (arg == "--rgb-keyframe-angle") options.rgbKeyframeRotationDeg = std::stod(next());
        else if (arg == "--rgb-keyframe-seconds") options.rgbKeyframeSeconds = std::stod(next());
        else if (arg == "--rgb-average-color") options.rgbBestColor = false;
        else if (arg == "--no-rgb-surface-fusion") options.rgbSurfaceFusion = false;
        else if (arg == "--rgb-scan-candidates") options.rgbFromLidarGeometry = false;
        else if (arg == "--export-rgb-keyframes") options.exportRgbKeyframes = true;
        else if (arg == "--no-rgb-map-reprojection") options.rgbMapReprojection = false;
        else if (arg == "--no-rgb-coverage-selection") options.rgbCoverageSelection = false;
        else if (arg == "--no-rgb-photometric-refinement") options.rgbPhotometricRefinement = false;
        else if (arg == "--rgb-photometric-refinement") {options.rgbDirectColor=false;options.rgbPhotometricRefinement=true;}
        else if (arg == "--no-rgb-geometric-refinement") options.rgbGeometricRefinement = false;
        else if (arg == "--rgb-geometric-refinement") {options.rgbDirectColor=false;options.rgbGeometricRefinement=true;}
        else if (arg == "--no-rgb-exposure-correction") options.rgbExposureCorrection = false;
        else if (arg == "--rgb-exposure-correction") options.rgbExposureCorrection = true;
        else if (arg == "--min-icp-fitness") options.minIcpFitness = std::stod(next());
        else if (arg == "--max-icp-rmse") options.maxIcpRmse = std::stod(next());
        else if (arg == "--max-scans") options.maxScans = std::stoi(next());
        else if (arg == "--denoise-std") options.denoiseStd = options.lidarDenoiseStd = std::stod(next());
        else if (arg == "--multiview-support") options.multiViewSupportFilter = true;
        else if (arg == "--no-multiview-support") options.multiViewSupportFilter = false;
        else if (arg == "--min-frame-support") options.lidarMinFrameSupport = static_cast<std::uint64_t>(std::stoull(next()));
        else if (arg == "--support-radius") options.supportRadius = std::stod(next());
        else if (arg == "--support-min-neighbors") options.supportMinNeighbors = std::stoi(next());
        else if (arg == "--no-edge-plane-denoise") options.edgePlaneDenoise = false;
        else if (arg == "--edge-plane-k") options.edgePlaneK = std::stoi(next());
        else if (arg == "--edge-plane-residual") options.edgePlaneResidual = std::stod(next());
        else if (arg == "--edge-planarity-ratio") options.edgePlanarityRatio = std::stod(next());
        else if (arg == "--max-denoise-points") options.maxDenoisePoints = static_cast<std::size_t>(std::stoull(next()));
        else if (arg == "--denoise-tile-size") options.denoiseTileSize = std::stod(next());
        else if (arg == "--denoise-halo") options.denoiseHalo = std::stod(next());
        else if (arg == "--denoise-mean-k") options.denoiseMeanK = options.lidarDenoiseMeanK = std::stoi(next());
        else if (arg == "--isolation-radius") options.isolationRadius = options.lidarIsolationRadius = std::stod(next());
        else if (arg == "--isolation-min-neighbors") options.isolationMinNeighbors = options.lidarIsolationMinNeighbors = std::stoi(next());
        else if (arg == "--max-isolation-points") options.maxIsolationPoints = static_cast<std::size_t>(std::stoull(next()));
        else if (arg == "--local-map-frames") options.localMapFrames = static_cast<std::size_t>(std::stoull(next()));
        else if (arg == "--fusion-cache-points") options.fusionCachePoints = static_cast<std::size_t>(std::stoull(next()));
        else if (arg == "--fusion-merge-fan-in") options.fusionMergeFanIn = static_cast<std::size_t>(std::stoull(next()));
        else if (arg == "--gyro-bias") {
            options.gyroBias = Vec3d(std::stod(next()), std::stod(next()), std::stod(next()));
            options.gyroBiasOverride = true;
        }
        else if (arg == "--eskf-prediction") options.useEskfPrediction = true;
        else if (arg == "--no-eskf-prediction") options.useEskfPrediction = false;
        else if (arg == "--point-to-plane") options.usePointToPlane = true;
        else if (arg == "--gicp") options.usePointToPlane = false;
        else if (arg == "--frontend") options.frontend = lower(next());
        else if (arg == "--max-imu-rotation-correction") options.maxImuRotationCorrectionDeg = std::stod(next());
        else if (arg == "--startup-static-lock") options.startupStaticLock = true;
        else if (arg == "--no-startup-static-lock") options.startupStaticLock = false;
        else if (arg == "--keyframe-stride") options.keyframeStride = std::stoi(next());
        else if (arg == "--max-pose-graph-keyframes") options.maxPoseGraphKeyframes = static_cast<std::size_t>(std::stoull(next()));
        else if (arg == "--loop-min-separation") options.loopMinSeparation = std::stoi(next());
        else if (arg == "--loop-search-radius") options.loopSearchRadius = std::stod(next());
        else if (arg == "--max-loop-candidates") options.maxLoopCandidates = std::stoi(next());
        else if (arg == "--loop-min-fitness") options.loopMinFitness = std::stod(next());
        else if (arg == "--loop-max-rmse") options.loopMaxRmse = std::stod(next());
        else if (arg == "--btc-loop") options.btcLoop = true;
        else if (arg == "--no-btc-loop") options.btcLoop = false;
        else if (arg == "--btc-max-candidates") options.btcMaxCandidates = std::stoi(next());
        else if (arg == "--btc-min-separation") options.btcMinSeparation = std::stoi(next());
        else if (arg == "--btc-similarity") options.btcSimilarityThreshold = std::stod(next());
        else if (arg == "--btc-icp-threshold") options.btcIcpThreshold = std::stod(next());
        else if (arg == "--btc-voxel") options.btcVoxelSize = std::stod(next());
        else if (arg == "--preview-dir") options.previewDir = fs::path(next());
        else if (arg == "--preview-interval") options.previewInterval = std::stoi(next());
        else if (arg == "--preview-voxel") options.previewVoxel = std::stof(next());
        else if (arg == "--preview-max-points") options.previewMaxPoints = static_cast<std::size_t>(std::stoull(next()));
        else if (arg == "--no-preview") options.preview = false;
        else if (arg == "--resume-fusion") options.resumeFusion = true;
        else if (arg == "--no-pose-graph") options.poseGraph = false;
        else if (arg == "--pose-graph") options.poseGraph = true;
        else if (arg == "--local-multi-scan") options.localMultiScan = true;
        else if (arg == "--spatial-bundle") options.spatialBundle = true;
        else if (arg == "--lidar-only") options.lidarOnly = true;
        else if (arg == "--no-local-multi-scan") options.localMultiScan = false;
        else if (arg == "--joint-window-scans") options.jointWindowScans = std::stoi(next());
        else if (arg == "--final-refinement") options.finalPoseRefinement = true;
        else if (arg == "--no-final-refinement") options.finalPoseRefinement = false;
        else if (arg == "--help" || arg == "-h") {
            std::cout << "usage: offline_reconstruct_cpp ROOT --output OUT.ply [options]\n"
                      << "  --icp-voxel M --map-voxel M --lidar-map-voxel M (output default 0.010 m)\n"
                      << "  --max-scans N --denoise-std S --isolation-radius M --isolation-min-neighbors N\n"
                      << "  --no-multiview-support --min-frame-support N --support-radius M --support-min-neighbors N\n"
                      << "  --no-edge-plane-denoise --edge-plane-k N --edge-plane-residual M --edge-planarity-ratio R\n"
                      << "  --surface-fusion (default) --no-surface-fusion --surface-radius M --surface-max-displacement M\n"
                      << "  --surface-mode sheets|legacy (default sheets)\n"
                      << "  --surface-multiscale (default) --surface-single-scale\n"
                      << "  --surface-wide-support (default) --surface-nearest-support\n"
                      << "  --surface-reconstruction-radius M --surface-reconstruction-max-displacement M\n"
                      << "  --surface-reconstruction-strength S (default 0.90)\n"
                      << "  --surface-fine-guard (default precise local feature protection); --no-surface-fine-guard\n"
                  << "  --surface-details (default small-scale curved surfaces); --no-surface-details\n"
                  << "  --surface-layers (experimental opposing-view thin faces; default off)\n"
                  << "  --surface-audit-dir NEW_DIR (export accepted VXF4 observations for comparison)\n"
                      << "  --lidar-color-mode edges|height|range|reflectivity (default reflectivity)\n"
                      << "  --intensity-palette bgyr|gray (default bgyr)\n"
                      << "  --intensity-auto (default global P02-P98); --intensity-fixed (manual bounds)\n"
                      << "  --intensity-min LOW --intensity-max HIGH (disable automatic bounds)\n"
                      << "  --surface-strength S (0 < S <= 1; default 0.35)\n"
                      << "  --adaptive-planar (default) --no-adaptive-planar\n"
                      << "  --model-consensus (default) --no-model-consensus\n"
                      << "  --local-multi-scan (experimental, off by default) --no-local-multi-scan\n"
                      << "  --joint-window-scans N (5..250; experimental multi-scan window, default 15)\n"
                      << "  --surface-cleanup --no-surface-cleanup (default)\n"
                      << "  --max-denoise-points N --denoise-tile-size M --denoise-halo M --denoise-mean-k N\n"
                      << "  --max-isolation-points N --local-map-frames N\n"
                      << "  --no-pose-graph\n"
                      << "  --frontend fast-lio|legacy (default fast-lio)\n"
                      << "  --point-to-plane --gicp --eskf-prediction (legacy front end only)\n"
                      << "  --max-imu-rotation-correction DEG --no-startup-static-lock\n"
                      << "  --keyframe-stride N --max-pose-graph-keyframes N\n"
                      << "  --final-refinement (default) --no-final-refinement\n"
                      << "  --btc-loop (default) --no-btc-loop --btc-max-candidates N --btc-min-separation N\n"
                      << "  --btc-similarity S --btc-icp-threshold S --btc-voxel M\n"
                      << "  --min-image-sharpness S --image-cache-size N\n"
                      << "  --lidar-color-mode edges|height|range|reflectivity (default reflectivity)\n"
                      << "  --lidar-color-near M --lidar-color-far M (default 0..12 m)\n"
                      << "  --export-normals --normal-radius M\n"
                      << "  --preview-dir DIR --preview-interval N --preview-voxel M\n"
                      << "  --preview-max-points N --no-preview\n";
            std::cout << "  --lio-voxel M --lio-plane-threshold M2 (FAST-LIO map)\n";
            std::cout << "  --blind M --max-range M (LiDAR range limits)\n";
            std::cout << "  --resume-fusion (recover existing .offline_fusion_cpp chunks)\n";
            std::exit(0);
        } else throw std::runtime_error("unknown option " + arg);
    }
    if (options.output.empty()) options.output = options.root / "reconstruction" / "rgb_registered.ply";
    if (!options.surfaceAuditDir.empty() && fs::exists(options.surfaceAuditDir))
        throw std::runtime_error("surface audit directory exists; choose a new directory");
    if (!options.output.is_absolute()) options.output = fs::absolute(options.output);
    if (options.jointWindowScans < 5 || options.jointWindowScans > 250)
        throw std::runtime_error("--joint-window-scans must be in [5,250]");
    if (options.previewDir.empty()) options.previewDir = options.output.parent_path() / "live_preview";
    if (!options.previewDir.is_absolute()) options.previewDir = fs::absolute(options.previewDir);
    if (options.previewInterval <= 0 || options.previewVoxel <= 0.0f || options.previewMaxPoints == 0) {
        throw std::runtime_error("preview interval, voxel and max points must be positive");
    }
    if (options.denoiseTileSize <= 0.0 || options.denoiseHalo < 0.0 ||
        options.denoiseMeanK < 2 || options.lidarDenoiseMeanK < 2) {
        throw std::runtime_error("denoise tile, halo and mean-k parameters are invalid");
    }
    if (options.edgePlaneK < 6 || options.edgePlaneResidual <= 0.0 ||
        !std::isfinite(options.edgePlaneResidual) || options.edgePlanarityRatio <= 0.0 ||
        !std::isfinite(options.edgePlanarityRatio) || options.edgePlanarityRatio >= 1.0) {
        throw std::runtime_error("edge-plane denoise parameters are invalid");
    }
    if (!std::isfinite(options.surface.radius) || options.surface.radius < 0.06 ||
        options.surface.radius > 0.30 || !std::isfinite(options.surface.maxDisplacement) ||
        options.surface.maxDisplacement <= 0.0 ||
        options.surface.maxDisplacement > options.surface.rejectionDistance) {
        throw std::runtime_error("surface radius must be in [0.06, 0.30] m and max displacement in (0, 0.045] m");
    }
    if (!std::isfinite(options.icpVoxel) || !std::isfinite(options.mapVoxel) || !std::isfinite(options.lidarMapVoxel) ||
        options.icpVoxel <= 0 || options.mapVoxel <= 0 || options.lidarMapVoxel <= 0) throw std::runtime_error("voxel sizes must be finite and positive");
    if (!std::isfinite(options.surface.strength) || options.surface.strength <= 0.0 || options.surface.strength > 1.0)
        throw std::runtime_error("--surface-strength must be in (0, 1]");
    if(!std::isfinite(options.surface.reconstructionRadius) || options.surface.reconstructionRadius<.12 ||
       options.surface.reconstructionRadius>.5 || !std::isfinite(options.surface.reconstructionMaxDisplacement) ||
       options.surface.reconstructionMaxDisplacement<=0 || options.surface.reconstructionMaxDisplacement>options.surface.rejectionDistance ||
       !std::isfinite(options.surface.reconstructionStrength) || options.surface.reconstructionStrength<=0 || options.surface.reconstructionStrength>1)
        throw std::runtime_error("invalid sheet reconstruction radius, displacement or strength");
    if (!std::isfinite(options.blind) || options.blind < 0.1 ||
        !std::isfinite(options.maxRange) || options.maxRange <= options.blind) {
        throw std::runtime_error("LiDAR range limits are invalid");
    }
    if (!std::isfinite(options.lioVoxelOverride) ||
        (options.lioVoxelOverride != 0.0 &&
         (options.lioVoxelOverride <= 0.05 || options.lioVoxelOverride > 5.0)) ||
        !std::isfinite(options.lioPlaneThresholdOverride) ||
        options.lioPlaneThresholdOverride < 0.0) {
        throw std::runtime_error("FAST-LIO map overrides are invalid");
    }
    if (options.maxImuRotationCorrectionDeg <= 0.0 || options.maxImuRotationCorrectionDeg > 45.0) {
        throw std::runtime_error("--max-imu-rotation-correction must be in (0, 45]");
    }
    if (options.lidarColorNear < 0 || options.lidarColorFar <= options.lidarColorNear) {
        throw std::runtime_error("lidar colour range requires 0 <= --lidar-color-near < --lidar-color-far");
    }
    if (!std::isfinite(options.intensityLow) || !std::isfinite(options.intensityHigh) ||
        options.intensityLow < 0 || options.intensityHigh > 255 || options.intensityLow >= options.intensityHigh)
        throw std::runtime_error("intensity range requires 0 <= min < max <= 255");
    if (options.lidarColorMode != "height" && options.lidarColorMode != "range" &&
        options.lidarColorMode != "reflectivity" && options.lidarColorMode != "segments" &&
        options.lidarColorMode != "edges") {
        throw std::runtime_error("--lidar-color-mode must be edges, segments, height, range or reflectivity");
    }
    if (!std::isfinite(options.lidarColorGamma) || options.lidarColorGamma <= 0.0 ||
        options.lidarColorGamma > 2.0) {
        throw std::runtime_error("--lidar-color-gamma must be in (0, 2]");
    }
    if (options.lidarColorBands < 2 || options.lidarColorBands > 4096) {
        throw std::runtime_error("--lidar-color-bands must be in [2, 4096]");
    }
    if (!std::isfinite(options.normalRadius) || options.normalRadius <= 0.0f) {
        throw std::runtime_error("--normal-radius must be finite and positive");
    }
    if (!std::isfinite(options.minImageSharpness) || options.minImageSharpness < 0.0 ||
        options.imageCacheSize == 0) {
        throw std::runtime_error("image sharpness threshold and cache size must be non-negative/positive");
    }
    if (options.isolationRadius < 0 || options.isolationMinNeighbors < 0 ||
        options.lidarIsolationRadius < 0 || options.lidarIsolationMinNeighbors < 0) {
        throw std::runtime_error("isolation filter radius and neighbour count must be non-negative");
    }
    if (options.supportMinNeighbors < 1 ||
        !std::isfinite(options.supportRadius) || options.supportRadius <= 0.0) {
        throw std::runtime_error("multi-view support parameters are invalid");
    }
    if (options.localMapFrames == 0) {
        throw std::runtime_error("--local-map-frames must be positive");
    }
    if (options.keyframeStride <= 0 || options.maxPoseGraphKeyframes == 0) {
        throw std::runtime_error("pose-graph keyframe limits must be positive");
    }
    if (options.btcMaxCandidates <= 0 || options.btcMinSeparation <= 0 ||
        options.btcSimilarityThreshold <= 0.0 || options.btcSimilarityThreshold >= 1.0 ||
        options.btcIcpThreshold <= 0.0 || options.btcIcpThreshold >= 1.0 ||
        options.btcVoxelSize <= 0.0) {
        throw std::runtime_error("BTC parameters are invalid");
    }
    if (options.frontend != "fast-lio" && options.frontend != "legacy") {
        throw std::runtime_error("--frontend must be fast-lio or legacy");
    }
    if ((options.rgbClock != "header" && options.rgbClock != "receive") ||
        !std::isfinite(options.maxRgbPairingSec) || options.maxRgbPairingSec <= 0.0 ||
        options.maxRgbPairingSec > 0.30 ||
        (!std::isnan(options.imageTimeOffsetOverride) &&
         (!std::isfinite(options.imageTimeOffsetOverride) || std::abs(options.imageTimeOffsetOverride) > 2.0))) {
        throw std::runtime_error("invalid RGB clock, pairing limit or image offset");
    }
    if (options.exportRgbKeyframes && !options.rgbBestColor) {
        throw std::runtime_error("--export-rgb-keyframes requires best-colour fusion; omit --rgb-average-color");
    }
    if (options.exportRgbKeyframes && options.resumeFusion) {
        throw std::runtime_error("photo export requires reconstruction from raw data; do not combine with --resume-fusion");
    }
    if (!std::isfinite(options.rgbKeyframeTranslation) || options.rgbKeyframeTranslation <= 0 ||
        !std::isfinite(options.rgbKeyframeRotationDeg) || options.rgbKeyframeRotationDeg <= 0 ||
        !std::isfinite(options.rgbKeyframeSeconds) || options.rgbKeyframeSeconds <= 0 ||
        options.rgbKeyframeSeconds > 5) {
        throw std::runtime_error("invalid RGB keyframe distance, angle or time limit");
    }
    return options;
}

class ExternalImuTrajectory {
public:
    explicit ExternalImuTrajectory(const fs::path& path) {
        std::ifstream input(path);
        if (!input) throw std::runtime_error("cannot read external IMU trajectory");
        std::string line;
        while (std::getline(input, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream row(line);
            double t, x, y, z, qx, qy, qz, qw;
            if (!(row >> t >> x >> y >> z >> qx >> qy >> qz >> qw)) {
                throw std::runtime_error("malformed external trajectory row");
            }
            Eigen::Quaterniond q(qw, qx, qy, qz);
            if (!std::isfinite(t) || !Vec3d(x,y,z).allFinite() || !q.coeffs().allFinite() ||
                std::abs(q.norm() - 1.0) > 1e-3) throw std::runtime_error("invalid trajectory pose");
            const std::int64_t stamp = static_cast<std::int64_t>(std::llround(t * 1e9));
            if (!knots_.empty() && stamp <= knots_.back().stamp_ns) {
                throw std::runtime_error("external trajectory timestamps are not increasing");
            }
            if (!knots_.empty() && stamp - knots_.back().stamp_ns > 250000000LL) {
                throw std::runtime_error("external trajectory has a gap over 250 ms");
            }
            knots_.push_back({stamp, q.normalized().toRotationMatrix(), Vec3d(x,y,z)});
        }
        if (knots_.size() < 2) throw std::runtime_error("external trajectory has fewer than two poses");
    }
    offline_lio::MotionKnot at(std::int64_t stamp) const {
        if (stamp < knots_.front().stamp_ns || stamp > knots_.back().stamp_ns) {
            throw std::runtime_error("scan outside external trajectory coverage");
        }
        const auto right = std::lower_bound(knots_.begin(), knots_.end(), stamp,
            [](const auto& knot, std::int64_t t) { return knot.stamp_ns < t; });
        if (right == knots_.begin() || right->stamp_ns == stamp) return *right;
        const auto& left = *(right - 1);
        if (right->stamp_ns - left.stamp_ns > 250000000LL) {
            throw std::runtime_error("external trajectory has a gap over 250 ms");
        }
        const double a = double(stamp - left.stamp_ns) / double(right->stamp_ns - left.stamp_ns);
        return {stamp, Eigen::Quaterniond(left.world_from_imu_rotation)
            .slerp(a, Eigen::Quaterniond(right->world_from_imu_rotation)).toRotationMatrix(),
            (1-a)*left.world_from_imu_translation+a*right->world_from_imu_translation};
    }
    std::vector<offline_lio::MotionKnot> slice(std::int64_t begin, std::int64_t end) const {
        std::vector<offline_lio::MotionKnot> result{at(begin)};
        for (auto it=std::upper_bound(knots_.begin(),knots_.end(),begin,
            [](std::int64_t t,const auto& k){return t<k.stamp_ns;});
            it!=knots_.end() && it->stamp_ns<end;++it) result.push_back(*it);
        result.push_back(at(end)); return result;
    }
private:
    std::vector<offline_lio::MotionKnot> knots_;
};

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

} // namespace

int main(int argc, char** argv) {
    fs::path activePreviewDir;
    fs::path activeScratch;
    bool activePreview = false;
    bool preserveScratchOnError = false;
    try {
        QCoreApplication qtApp(argc, argv);
        std::cout << std::unitbuf;
        // Qt expects a library root containing imageformats/qjpeg.dll.
        QCoreApplication::addLibraryPath(QCoreApplication::applicationDirPath());
        Options options = parseOptions(argc, argv);
        if (int(options.captureCameraExtrinsics) + int(options.currentCameraExtrinsics) +
            int(!options.cameraExtrinsics.empty()) > 1) {
            throw std::runtime_error("choose one camera extrinsics source");
        }
        const fs::path currentDirectory = fs::path(QCoreApplication::applicationDirPath().toStdString()) /
            "calibration/current";
        // Automatically use local workstation calibration (calibration/current/) by default
        // so captures exported from the development board do not need board-side calibration files.
        if (!options.captureCameraExtrinsics && options.cameraExtrinsics.empty() &&
            fs::is_regular_file(currentDirectory / "mid360.yaml")) {
            options.currentCameraExtrinsics = true;
        }
        if (options.currentCameraExtrinsics) {
            const fs::path current = currentDirectory / "mid360.yaml";
            if (!fs::is_regular_file(current)) throw std::runtime_error("current camera extrinsics are missing");
            options.cameraExtrinsics = current;
        }
        const fs::path fallbackCalibration = options.cameraExtrinsics.empty() ? fs::path{} : currentDirectory;
        const bool preferLocalCalibration = options.currentCameraExtrinsics;
        activePreview = options.preview;
        activePreviewDir = options.previewDir;
        if (options.preview) {
            std::error_code previewCleanupError;
            fs::create_directories(options.previewDir, previewCleanupError);
            // Never let a failed/new run display the last run's committed map
            // snapshot.  The state file is the viewer's transaction marker;
            // remove it before publishing the first snapshot for this run.
            fs::remove(options.previewDir / "preview_state.json", previewCleanupError);
            fs::remove(options.previewDir / "preview_error.json", previewCleanupError);
        }
        fs::create_directories(options.output.parent_path());
        if (options.exportRgbKeyframes &&
            (fs::exists(options.output.parent_path() / "rgb_keyframes") ||
             fs::exists(options.output.parent_path() / "rgb_keyframes.pending"))) {
            throw std::runtime_error("RGB photo export already exists; choose a new output directory");
        }
        const fs::path scratch = options.output.parent_path() / ".offline_fusion_cpp";
        activeScratch = scratch;

        if (!options.recolorFrom.empty()) {
            const Calibration calibration = loadCalibration(options.root, options.cameraExtrinsics,
                                                            fallbackCalibration, preferLocalCalibration);
            if (calibration.fx <= 0.0 || calibration.fy <= 0.0) throw std::runtime_error("--recolor-from requires camera_pinhole.yaml");
            const fs::path lidarPly = options.recolorFrom / "lidar_registered.ply";
            const fs::path refinedCsv = options.recolorFrom / "rgb_refined_camera_poses.csv";
            const fs::path rawCsv = options.recolorFrom / "camera_poses.csv";
            if (!fs::is_regular_file(lidarPly)) {
                throw std::runtime_error("--recolor-from missing lidar_registered.ply in " + options.recolorFrom.string());
            }
            const bool useRefined = fs::is_regular_file(refinedCsv);
            const fs::path posesCsv = useRefined ? refinedCsv : rawCsv;
            if (!fs::is_regular_file(posesCsv)) {
                throw std::runtime_error("--recolor-from missing rgb_refined_camera_poses.csv / camera_poses.csv in " + options.recolorFrom.string());
            }
            std::error_code ec;
            fs::remove_all(scratch, ec);
            fs::create_directories(scratch);
            // Stream binary little-endian PLY into spatial tiles.
            std::ifstream ply(lidarPly, std::ios::binary);
            if (!ply) throw std::runtime_error("cannot open " + lidarPly.string());
            std::string line;
            std::uint64_t vertexCount = 0;
            std::size_t stride = 0;
            bool inVertex = false;
            auto propSize = [](const std::string& t) -> std::size_t {
                if (t == "float" || t == "float32" || t == "int" || t == "int32" || t == "uint" || t == "uint32") return 4;
                if (t == "double" || t == "float64") return 8;
                if (t == "short" || t == "int16" || t == "ushort" || t == "uint16") return 2;
                if (t == "uchar" || t == "uint8" || t == "char" || t == "int8") return 1;
                return 0;
            };
            while (std::getline(ply, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line == "end_header") break;
                std::istringstream iss(line);
                std::string tok;
                iss >> tok;
                if (tok == "element") {
                    std::string elem;
                    iss >> elem;
                    inVertex = (elem == "vertex");
                    if (inVertex) iss >> vertexCount;
                } else if (tok == "property" && inVertex) {
                    std::string ptype;
                    iss >> ptype;
                    stride += propSize(ptype);
                }
            }
            if (vertexCount == 0 || stride < 12) {
                throw std::runtime_error("invalid PLY header in " + lidarPly.string());
            }
            std::unordered_map<VoxelKey, std::vector<WeightedPoint>, VoxelHash> buckets;
            constexpr std::uint64_t batchPts = 262144;
            std::vector<char> rawBuf(static_cast<std::size_t>(batchPts) * stride);
            std::uint64_t remaining = vertexCount;
            const double tileSize = options.denoiseTileSize;
            while (remaining > 0) {
                const std::uint64_t take = std::min(remaining, batchPts);
                ply.read(rawBuf.data(), static_cast<std::streamsize>(take * stride));
                if (!ply) throw std::runtime_error("truncated PLY data in " + lidarPly.string());
                for (std::uint64_t i = 0; i < take; ++i) {
                    float xyz[3];
                    std::memcpy(xyz, rawBuf.data() + i * stride, 12);
                    if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2])) continue;
                    const VoxelKey key{static_cast<std::int64_t>(std::floor(xyz[0] / tileSize)),
                                       static_cast<std::int64_t>(std::floor(xyz[1] / tileSize)),
                                       static_cast<std::int64_t>(std::floor(xyz[2] / tileSize))};
                    buckets[key].push_back({xyz[0], xyz[1], xyz[2], 0.f, 0.f, 0.f, 1});
                }
                remaining -= take;
            }
            std::vector<DiskVoxelFusion::SpatialChunk> lidarTiles;
            lidarTiles.reserve(buckets.size());
            std::size_t tileIdx = 0;
            for (auto& [key, pts] : buckets) {
                const fs::path p = scratch / ("recolor_tile_" + std::to_string(tileIdx++) + ".vxf");
                DiskVoxelFusion::writeStandaloneChunk(p, pts);
                lidarTiles.push_back({key, p, static_cast<std::uint64_t>(pts.size())});
                pts.clear(); pts.shrink_to_fit();
            }
            std::cout << "recolor-from: loaded " << vertexCount << " LiDAR points into "
                      << lidarTiles.size() << " tiles" << std::endl;
            // Load cameras from CSV.
            std::ifstream csv(posesCsv);
            std::string header;
            std::getline(csv, header);
            std::vector<MapRgbCamera> cameras;
            std::vector<double> camStampsSec;
            std::vector<Eigen::Matrix3d> camRots;
            ImageCache imageCache(options.imageCacheSize);
            const Vec3d centre = -calibration.lidarToCameraR.transpose() * calibration.lidarToCameraT;
            std::uint32_t seqId = 1;
            while (std::getline(csv, line)) {
                if (line.empty()) continue;
                std::vector<std::string> cols;
                std::string cur;
                bool inQuotes = false;
                for (char ch : line) {
                    if (ch == '"') inQuotes = !inQuotes;
                    else if (ch == ',' && !inQuotes) { cols.push_back(cur); cur.clear(); }
                    else cur.push_back(ch);
                }
                cols.push_back(cur);
                if (useRefined && cols.size() < 11) continue;
                if (!useRefined && cols.size() < 10) continue;
                const std::uint32_t srcId = useRefined ? static_cast<std::uint32_t>(std::stoul(cols[0])) : seqId++;
                const fs::path imgPath = useRefined ? fs::path(cols[1]) : fs::path(cols[0]);
                const int off = useRefined ? 2 : 3;
                const double tx = std::stod(cols[off]), ty = std::stod(cols[off + 1]), tz = std::stod(cols[off + 2]);
                const double qx = std::stod(cols[off + 3]), qy = std::stod(cols[off + 4]),
                             qz = std::stod(cols[off + 5]), qw = std::stod(cols[off + 6]);
                QImage decoded; double sharpness = 0; ImageQuality quality;
                if (!fs::is_regular_file(imgPath) || !imageCache.get(imgPath, decoded, sharpness, &quality) ||
                    sharpness < options.minImageSharpness ||
                    decoded.width() != calibration.imageWidth || decoded.height() != calibration.imageHeight) continue;
                Mat4d pose = Mat4d::Identity();
                const Eigen::Matrix3d rot = Eigen::Quaterniond(qw, qx, qy, qz).normalized().toRotationMatrix();
                pose.block<3, 3>(0, 0) = rot;
                pose.block<3, 1>(0, 3) = Vec3d(tx, ty, tz);
                MapRgbCamera cam;
                cam.sourceImage = srcId;
                cam.image = imgPath;
                cam.depth = scratch / ("visibility_" + std::to_string(srcId) + ".bin");
                cam.lidarFromWorld = pose.inverse().cast<float>();
                cam.position = (pose.block<3, 3>(0, 0) * centre + pose.block<3, 1>(0, 3)).cast<float>();
                cam.sharpness = sharpness;
                cam.quality = quality;
                if (useRefined) {
                    cam.gain = std::stod(cols[9]);
                    cam.bias = std::stod(cols[10]);
                }
                const double stampSec = useRefined ? (static_cast<double>(srcId) / 15.0)
                                                   : (static_cast<double>(std::stoll(cols[2])) * 1e-9);
                cameras.push_back(std::move(cam));
                camStampsSec.push_back(stampSec);
                camRots.push_back(rot);
            }
            // Compute per-camera angular-speed motionWeight (strongly downweights fast-rotating
            // rolling-shutter frames in favour of crisp stationary/slow keyframes).
            for (std::size_t i = 0; i < cameras.size(); ++i) {
                if (i == 0 || i + 1 >= cameras.size()) continue;
                const double dt = camStampsSec[i + 1] - camStampsSec[i - 1];
                if (dt > 1e-3 && dt < 0.5) {
                    const double speed = Eigen::AngleAxisd(camRots[i - 1].transpose() * camRots[i + 1]).angle() / dt;
                    cameras[i].motionWeight = 1.0 / (1.0 + 25.0 * speed * speed);
                }
            }
            std::cout << "recolor-from: loaded " << cameras.size() << " cameras from "
                      << posesCsv.filename().string() << std::endl;
            StreamingProductStats rgbStats;
            rgbStats.rgbValidCameras = cameras.size();
            rgbStats.rgbSelectedCameras = cameras.size();
            reprojectFinalRgbWithCameras(lidarTiles, {}, cameras, calibration, options,
                                         scratch, imageCache, rgbStats, !useRefined);
            for (const auto& tile : lidarTiles) fs::remove(tile.path, ec);
            fs::remove_all(scratch, ec);
            std::cout << "wrote " << options.output << std::endl;
            return 0;
        }

        // A crashed run can leave the disk-backed fusion transaction almost
        // complete.  In recovery mode do not touch the source chunks until
        // they have been validated and the replacement PLY has been safely
        // published.  The normal path remains destructive by design so stale
        // chunks from an unrelated previous output directory cannot leak into
        // a new map.
        if (options.resumeFusion) {
            if(options.rgbMapReprojection) std::cout << "recovery: no saved camera trajectory; using existing chunk colours without final-map reprojection" << std::endl;
            preserveScratchOnError = true;
            if (!fs::is_directory(scratch)) {
                throw std::runtime_error("--resume-fusion requested but fusion scratch directory is missing: " + scratch.string());
            }
            auto removeStaleFiltered = [&]() {
                std::error_code ec;
                for (const auto& entry : fs::directory_iterator(scratch)) {
                    if (!entry.is_regular_file() || entry.path().extension() != ".vxf") continue;
                    const auto filename = entry.path().filename().string();
                    if (filename.rfind("lidar_filtered_", 0) == 0 ||
                        filename.rfind("rgb_filtered_", 0) == 0 ||
                        filename.rfind("lidar_denoised_", 0) == 0 ||
                        filename.rfind("RGB_denoised_", 0) == 0) {
                        fs::remove(entry.path(), ec);
                        ec.clear();
                    }
                }
            };
            removeStaleFiltered();
            DiskVoxelFusion lidarFusion(scratch, "lidar_depth", options.lidarMapVoxel,
                                        options.fusionCachePoints, options.fusionMergeFanIn);
            DiskVoxelFusion rgbFusion(scratch, "rgb", options.mapVoxel,
                                      options.fusionCachePoints, options.fusionMergeFanIn, options.rgbBestColor);
            const std::size_t lidarChunks = lidarFusion.restoreExisting();
            const std::size_t rgbChunks = rgbFusion.restoreExisting();
            if (lidarChunks == 0) {
                throw std::runtime_error("--resume-fusion found no valid lidar_depth VXF chunks in " + scratch.string());
            }
            std::cout << "resuming fusion from " << lidarChunks << " LiDAR chunks"
                      << (rgbChunks ? (" and " + std::to_string(rgbChunks) + " RGB chunks") : "") << '\n';
            const fs::path lidarOutput = options.output.parent_path() / "lidar_registered.ply";
            const auto lidarStats = finalizeProductStreaming(lidarFusion, "lidar", lidarOutput,
                                                             scratch, options, false);
            StreamingProductStats rgbStats;
            if (rgbChunks > 0) {
                rgbStats = finalizeProductStreaming(rgbFusion, "RGB", options.output,
                                                     scratch, options, false);
            }
            writePointRetentionSvg(options.output.parent_path() / "point_retention.svg",
                                   lidarStats, rgbStats);
            writeFusionStats(options.output.parent_path() / "fusion_stats.json", lidarStats, rgbStats, options);
            std::error_code staleGeometryError;
            fs::remove(options.output.parent_path() / "geometry_registered.ply", staleGeometryError);
            std::cout << "resumed fusion completed: lidar points=" << lidarStats.afterSurface;
            if (rgbChunks > 0) std::cout << ", rgb points=" << rgbStats.afterSurface;
            std::cout << '\n';
            lidarFusion.cleanup();
            rgbFusion.cleanup();
            fs::remove_all(scratch);
            preserveScratchOnError = false;
            return 0;
        }
        fs::remove_all(scratch);

        // Resolve capture snapshots first for legacy datasets. Raw-only
        // captures use the workstation bundle selected by run_cpp.bat.
        const fs::path lidarConfig = captureConfigPath(options.root, fallbackCalibration, "mid360.yaml", preferLocalCalibration);
        const fs::path cameraConfig = captureConfigPath(options.root, fallbackCalibration, "camera_pinhole.yaml", preferLocalCalibration);
        if (!fallbackCalibration.empty() && !options.lidarOnly && !fs::is_regular_file(cameraConfig)) {
            throw std::runtime_error("camera_pinhole.yaml is missing from the capture and workstation calibration");
        }
        Calibration calibration = loadCalibration(options.root, options.cameraExtrinsics, fallbackCalibration, preferLocalCalibration);
        {
            const fs::path provenance = options.output.parent_path() / "calibration_used";
            fs::create_directories(provenance);
            fs::copy_file(lidarConfig, provenance / "capture_mid360.yaml",
                          fs::copy_options::overwrite_existing);
            if (fs::is_regular_file(cameraConfig)) {
                fs::copy_file(cameraConfig, provenance / "camera_pinhole.yaml",
                              fs::copy_options::overwrite_existing);
            }
            const fs::path active = options.cameraExtrinsics.empty()
                ? lidarConfig : options.cameraExtrinsics;
            fs::copy_file(active, provenance / "camera_extrinsics.yaml", fs::copy_options::overwrite_existing);
            if (!options.cameraExtrinsics.empty() && fs::is_regular_file(active.parent_path() / "manifest.json")) {
                fs::copy_file(active.parent_path() / "manifest.json", provenance / "source_manifest.json",
                              fs::copy_options::overwrite_existing);
            }
            std::cout << "camera extrinsics: " << active << " (p_camera = Rcl * p_lidar + Pcl)\n";
            AtomicTextFile record(provenance / "selection.json");
            record.stream() << "{\n  \"camera_extrinsics_source\": \"" << jsonEscaped(active.string())
                << "\",\n  \"capture\": \"" << jsonEscaped(options.root.string())
                << "\",\n  \"camera_intrinsics_source\": \"" << jsonEscaped(cameraConfig.string())
                << "\",\n  \"lidar_config_source\": \"" << jsonEscaped(lidarConfig.string()) << "\"\n}\n";
            record.commit();
        }
        if (!std::isnan(options.imageTimeOffsetOverride)) {
            calibration.imageTimeOffsetSec = options.imageTimeOffsetOverride;
        }
        if (options.lioVoxelOverride > 0.0) calibration.lioVoxelSize = options.lioVoxelOverride;
        if (options.lioPlaneThresholdOverride > 0.0) {
            calibration.lioPlaneThreshold = options.lioPlaneThresholdOverride;
        }
        LongDataset dataset(options.root, calibration.imageTimeOffsetSec,
                            calibration.imuTimeOffsetSec, options.rgbClock);
        if (!dataset.rgb().empty() && !QImageReader::supportedImageFormats().contains("jpeg")) {
            throw std::runtime_error("JPEG decoder unavailable: check imageformats/qjpeg.dll and libjpeg.dll beside the executable");
        }
        std::vector<ScanMeta> scans = dataset.scans();
        if (options.maxScans > 0 && scans.size() > static_cast<std::size_t>(options.maxScans)) scans.resize(static_cast<std::size_t>(options.maxScans));
        const int effectiveKeyframeStride = static_cast<int>(std::max<std::size_t>(
            static_cast<std::size_t>(options.keyframeStride),
            (scans.size() + options.maxPoseGraphKeyframes - 1) / options.maxPoseGraphKeyframes));
        if (options.poseGraph && effectiveKeyframeStride != options.keyframeStride) {
            std::cout << "long capture: pose-graph keyframe stride " << options.keyframeStride
                      << " -> " << effectiveKeyframeStride << " (max "
                      << options.maxPoseGraphKeyframes << " keyframes)\n";
        }
        std::size_t rgbPairingOutliers = 0;
        if (scans.size() >= 3) {
            std::vector<double> intervals;
            intervals.reserve(scans.size() - 1);
            for (std::size_t i = 1; i < scans.size(); ++i) {
                // Frame-rate validation must use the MID360 hardware
                // timebase.  Rosbag receive timestamps include executor and
                // SQLite write delays and can make a healthy 10 Hz stream look
                // like 3--5 Hz on a busy recorder.
                if (scans[i].timebase > scans[i - 1].timebase) {
                    intervals.push_back(static_cast<double>(scans[i].timebase -
                                                             scans[i - 1].timebase) * 1e-9);
                }
            }
            if (intervals.size() < scans.size() / 2) {
                intervals.clear();
                for (std::size_t i = 1; i < scans.size(); ++i) {
                    if (scans[i].stamp > scans[i - 1].stamp) {
                        intervals.push_back(static_cast<double>(scans[i].stamp -
                                                                 scans[i - 1].stamp) * 1e-9);
                    }
                }
            }
            if (intervals.empty()) throw std::runtime_error("LiDAR timestamps are not increasing");
            const double scanInterval = median(intervals);
            std::cout << "LiDAR hardware interval: " << scanInterval << " s (" <<
                         (scanInterval > 1e-9 ? 1.0 / scanInterval : 0.0) << " Hz)\n";
            if (scanInterval > 0.16) throw std::runtime_error("capture is below 6.25 Hz (median LiDAR hardware interval " + std::to_string(scanInterval) + " s)");
            if (!dataset.rgb().empty()) {
                std::vector<double> pairing;
                pairing.reserve(scans.size());
                double maximumPairing = 0.0;
                for (const auto& scan : scans) {
                    const double error = std::abs(scan.imageDelta) * 1e-9;
                    pairing.push_back(error);
                    maximumPairing = std::max(maximumPairing, error);
                    if (error > 0.30) ++rgbPairingOutliers;
                }
                const std::size_t toleratedOutliers = std::max<std::size_t>(20, scans.size() / 20);
                if (median(pairing) > 0.15 || rgbPairingOutliers > toleratedOutliers) {
                    throw std::runtime_error("RGB/LiDAR corrected-clock pairing error is too large (median=" +
                                             std::to_string(median(pairing)) + " s, max=" +
                                             std::to_string(maximumPairing) + " s, outliers=" +
                                             std::to_string(rgbPairingOutliers) + "/" +
                                             std::to_string(scans.size()) + ")");
                }
                if (rgbPairingOutliers > 0) {
                    std::cout << "warning: " << rgbPairingOutliers
                              << " RGB/LiDAR pairs exceed 0.30 s; those scans keep geometry but skip RGB colour\n";
                }
            }
        }
        // Prefer the capture-side initialization contract. Older captures do
        // not contain that sidecar, so run the same conservative estimator on
        // their first ten seconds. It only becomes valid when the complete
        // window passes the duration, gyro-noise and acceleration gates.
        if (calibration.imuInitialization.valid && calibration.imuInitialization.startStampNs > 0 &&
            calibration.imuInitialization.endStampNs > calibration.imuInitialization.startStampNs) {
            calibration.imuInitialization.startStampNs += dataset.imuClockOffsetNs();
            calibration.imuInitialization.endStampNs += dataset.imuClockOffsetNs();
        }
        if (!options.gyroBiasOverride && !calibration.imuInitialization.valid) {
            const auto estimated = estimateStaticInitialization(dataset.imu());
            if (estimated.valid) {
                calibration.imuInitialization = estimated;
                std::cout << "IMU initialization reconstructed from the first "
                          << estimated.durationSec << " stationary seconds ("
                          << estimated.sampleCount << " samples)\n";
            } else {
                std::cout << "warning: no valid imu_initialization.yaml and the first "
                             "ten seconds are not stationary; using configured gyro bias\n";
            }
        }
        const Vec3d appliedGyroBias = options.gyroBiasOverride
                                          ? options.gyroBias
                                          : (calibration.imuInitialization.valid
                                                 ? calibration.imuInitialization.gyroBias
                                                 : options.gyroBias);
        if (options.gyroBiasOverride && calibration.imuInitialization.valid) {
            calibration.imuInitialization.gyroBias = appliedGyroBias;
        }
        if (calibration.imuInitialization.valid) {
            std::cout << "IMU initial gyro bias [rad/s]: "
                      << appliedGyroBias.transpose()
                      << ", accel norm std [m/s^2]: "
                      << calibration.imuInitialization.accelNormStd << '\n';
        }
        std::cout << "frames=" << dataset.scans().size() << " unique_scans=" << scans.size() << '\n';
        std::cout << "RGB image time offset: " << calibration.imageTimeOffsetSec << " s\n";
        std::cout << "RGB clock: " << options.rgbClock << ", max pairing: "
                  << options.maxRgbPairingSec << " s; scan-end -> image-time motion compensation\n";
        const bool externalTrajectory = !options.externalImuTrajectory.empty();
        std::unique_ptr<ExternalImuTrajectory> importedMotion;
        if (externalTrajectory) {
            importedMotion = std::make_unique<ExternalImuTrajectory>(options.externalImuTrajectory);
            options.poseGraph = false;
            options.finalPoseRefinement = false;
            options.startupStaticLock = false;
            fs::copy_file(options.externalImuTrajectory,
                options.output.parent_path() / "calibration_used/external_imu_motion.txt",
                fs::copy_options::overwrite_existing);
        }
        const bool useFastLio = options.frontend == "fast-lio" || externalTrajectory;
        std::cout << "registration frontend: "
                  << (externalTrajectory ? "external optimized IMU trajectory (GLIM replay)" : useFastLio ? "FAST-LIO tightly coupled ESKF"
                                 : (options.usePointToPlane ? "legacy adaptive voxel-plane" : "legacy GICP"));
        if (!useFastLio) {
            std::cout << ", legacy ESKF prediction: "
                      << (options.useEskfPrediction ? "enabled" : "disabled");
        }
        std::cout << '\n';
        if (useFastLio || options.usePointToPlane) {
            std::cout << "voxel-plane map: voxel=" << calibration.lioVoxelSize
                      << " m, plane eigen threshold=" << calibration.lioPlaneThreshold << '\n';
        }
        std::cout << "loop retrieval: " << (options.btcLoop ? "BTC (upstream hku-mars, local validation)" : "Scan Context") << '\n';
        const ImuPreintegrator preintegrator(dataset.imu(), appliedGyroBias);
        LioEskf eskf(dataset.imu(), appliedGyroBias, calibration);
        std::unique_ptr<offline_lio::FastLioOffline> fastLio;
        offline_lio::Config fastLioConfig;
        const auto startupWindow = options.startupStaticLock && useFastLio && !externalTrajectory
            ? validatedStartupWindow(dataset.imu(), calibration.imuInitialization) : StartupStaticWindow{};
        if (startupWindow.enabled()) {
            fastLioConfig.stationary_begin_ns = startupWindow.begin;
            fastLioConfig.stationary_end_ns = startupWindow.end;
            std::cout << "startup stationary lock: validated IMU interval [" << startupWindow.begin
                      << "," << startupWindow.end << "] ns; no extension beyond recorded end\n";
        } else if (options.startupStaticLock) {
            std::cout << "warning: startup stationary lock disabled (requires FAST-LIO and a "
                         "stationary interval passing raw IMU validation)\n";
        }
        if (useFastLio) {
            fastLioConfig.lidar_to_imu_rotation = calibration.lidarToImuR;
            fastLioConfig.lidar_to_imu_translation = calibration.lidarToImuT;
            fastLioConfig.initial_gyro_bias = appliedGyroBias;
            fastLioConfig.accel_scale = calibration.imuInitialization.valid
                                            ? calibration.imuInitialization.accelScale
                                            : (dataset.imu().front().accel.norm() < 3.0
                                                   ? 9.80665 / std::max(1e-6, dataset.imu().front().accel.norm())
                                                   : 1.0);
            fastLioConfig.initial_accel_mean = calibration.imuInitialization.valid
                                                   ? calibration.imuInitialization.accelMean
                                                   : fastLioConfig.accel_scale * dataset.imu().front().accel;
            fastLioConfig.voxel_size = calibration.lioVoxelSize;
            fastLioConfig.plane_threshold = calibration.lioPlaneThreshold;
            // Match the MID360 surface filter used by the real-time mapper.
            // Final output remains dense; this voxel affects state estimation only.
            fastLioConfig.registration_voxel = std::max(0.05, static_cast<double>(options.icpVoxel));
            fastLioConfig.blind = options.blind;
            fastLioConfig.max_range = options.maxRange;
            std::vector<offline_lio::ImuSample> lioImu;
            lioImu.reserve(dataset.imu().size());
            for (const auto& sample : dataset.imu()) {
                lioImu.push_back({sample.stamp, sample.gyro, sample.accel});
            }
            if (!externalTrajectory) fastLio = std::make_unique<offline_lio::FastLioOffline>(std::move(lioImu),
                                                                    fastLioConfig);
        }
        std::vector<AcceptedScan> accepted;
        std::vector<TrajectoryRow> trajectory;
        std::vector<CloudPtr> localParts;
        CloudPtr mapCloud;
        AdaptiveVoxelPlaneMap voxelPlaneMap(calibration.lioVoxelSize,
                                             calibration.lioPlaneThreshold);
        Mat4f worldFromCurrent = Mat4f::Identity();
        std::int64_t lastAcceptedStamp = 0;
        Mat4f previousAcceptedPose = Mat4f::Identity();
        std::int64_t previousAcceptedStamp = 0;
        // The last accepted frame is the authoritative map state.  The short
        // baseline tracker is built only from accepted scans and is used as a
        // prediction seed; a rejected scan never advances it and can therefore
        // never cascade an unverified pose into the next map registration.
        CloudPtr trackingScanCloud;
        Mat4f trackingPose = Mat4f::Identity();
        Mat4f previousTrackingPose = Mat4f::Identity();
        std::int64_t trackingStamp = 0;
        std::int64_t previousTrackingStamp = 0;
        int rejected = 0;
        int failures = 0;
        std::size_t preInitializationSkipped = 0;
        std::size_t stationaryLockedScans = 0;
        std::size_t consecutiveRejected = 0;
        std::size_t maximumConsecutiveRejected = 0;
        std::size_t recoveredScans = 0;
        std::size_t rawFallbackScans = 0;
        std::size_t translationDeskewScans = 0;
        std::vector<CloudPtr> keyClouds;
        std::vector<int> keyAcceptedIds;
        offline_preview::Cloud previewAccum(options.previewVoxel, options.previewMaxPoints);
        std::size_t previewLastPublished = 0;
        if (options.preview) {
            std::error_code previewCleanupError;
            fs::remove(options.previewDir / "preview_pose.json", previewCleanupError);
            writePreviewArtifacts(options.previewDir, previewAccum.points(), trajectory, 0, scans.size(),
                                  "registration", options);
        }

        dataset.streamScans([&](const ScanMeta& scan, const std::vector<LidarPoint>& raw) {
            if (scan.index >= static_cast<int>(scans.size())) return;
            try {
                // Registration/IMU propagation must use the LiDAR hardware
                // clock carried by CustomMsg.timebase.  scan.stamp is the
                // rosbag receive timestamp and is retained only for RGB
                // pairing and human-readable trajectory output.
                const std::int64_t scanTime = lidarClockStamp(scan);
                if (startupWindow.enabled() && scanTime < startupWindow.begin) {
                    ++preInitializationSkipped;
                    trajectory.push_back({scan.index, scan.stamp, Vec3f::Zero(), 0., 0., 0,
                                          0, false, "before_validated_startup_window"});
                    return;
                }
                if (externalTrajectory) {
                    std::uint32_t duration = 0;
                    for (const auto& point : raw) duration = std::max(duration, point.offsetNs);
                    if (duration < 1000000 || duration > 250000000) throw std::runtime_error("invalid sweep duration");
                    auto motion = importedMotion->slice(scanTime, scanTime + duration);
                    const auto& end = motion.back();
                    Mat4d pose = Mat4d::Identity();
                    pose.block<3,3>(0,0) = end.world_from_imu_rotation * calibration.lidarToImuR;
                    pose.block<3,1>(0,3) = end.world_from_imu_rotation * calibration.lidarToImuT +
                        end.world_from_imu_translation;
                    worldFromCurrent = pose.cast<float>();
                    accepted.push_back({scan.index, worldFromCurrent, worldFromCurrent, 1., 0., 0,
                        static_cast<int>(raw.size()), false, Vec3f::Zero(), std::move(motion)});
                    trajectory.push_back({scan.index,scan.stamp,worldFromCurrent.block<3,1>(0,3),
                        1.,0.,0,static_cast<int>(raw.size()),true,"external_glim_trajectory"});
                    return;
                }
                if (useFastLio) {
                    std::vector<offline_lio::LidarPoint> lioPoints;
                    lioPoints.reserve(raw.size());
                    for (const auto& point : raw) {
                        lioPoints.push_back({Vec3d(point.x, point.y, point.z), point.offsetNs});
                    }
                    const std::size_t nextScanIndex = static_cast<std::size_t>(scan.index + 1);
                    const std::int64_t nextScanTime = nextScanIndex < scans.size()
                                                          ? lidarClockStamp(scans[nextScanIndex])
                                                          : 0;
                    auto lioResult = fastLio->process(scanTime, nextScanTime, lioPoints);
                    if (!lioResult.usable || !lioResult.world_from_lidar.allFinite()) {
                        ++rejected;
                        ++consecutiveRejected;
                        maximumConsecutiveRejected = std::max(maximumConsecutiveRejected,
                                                               consecutiveRejected);
                        const Vec3f position = lioResult.world_from_lidar
                                                   .block<3, 1>(0, 3).cast<float>();
                        trajectory.push_back({scan.index, scan.stamp, position,
                                              lioResult.fitness, lioResult.rmse, 0,
                                              static_cast<int>(lioResult.deskewed_points.size()),
                                              false, lioResult.reason});
                        std::cout << "reject scan " << scan.index << ": "
                                  << lioResult.reason << " | lio_fit=" << lioResult.fitness
                                  << " lio_rmse=" << lioResult.rmse
                                  << " effective=" << lioResult.effective_points << '\n';
                        return;
                    }

                    worldFromCurrent = lioResult.world_from_lidar.cast<float>();
                    auto local = cloudFromPoints(lioResult.deskewed_points);
                    auto worldCloud = std::make_shared<Cloud>();
                    pcl::transformPointCloud(*local, *worldCloud, worldFromCurrent);
                    localParts.push_back(worldCloud);
                    while (localParts.size() > options.localMapFrames) localParts.erase(localParts.begin());
                    consecutiveRejected = 0;
                    const int acceptedId = static_cast<int>(accepted.size());
                    accepted.push_back({scan.index, worldFromCurrent, worldFromCurrent,
                                        lioResult.fitness, lioResult.rmse, 0,
                                        static_cast<int>(lioResult.deskewed_points.size()),
                                        false, Vec3f::Zero(), std::move(lioResult.motion), lioResult.stationary_locked});
                    if (lioResult.stationary_locked) ++stationaryLockedScans;
                    trajectory.push_back({scan.index, scan.stamp,
                                          worldFromCurrent.block<3, 1>(0, 3),
                                          lioResult.fitness, lioResult.rmse, 0,
                                          static_cast<int>(lioResult.deskewed_points.size()),
                                          true, lioResult.reason});
                    if (options.preview &&
                        (acceptedId == 0 || (acceptedId + 1) % options.previewInterval == 0)) {
                        writePreviewPoseArtifact(options.previewDir, trajectory.back(), "registration");
                    }
                    if (options.poseGraph &&
                        (acceptedId % effectiveKeyframeStride == 0 || acceptedId == 0)) {
                        keyAcceptedIds.push_back(acceptedId);
                        const float loopCloudVoxel = std::max(0.06f, options.icpVoxel * 2.0f);
                        auto submapWorld = std::make_shared<Cloud>();
                        for (const auto& part : localParts) if (part) *submapWorld += *part;
                        auto submapLocal = std::make_shared<Cloud>();
                        pcl::transformPointCloud(*submapWorld, *submapLocal,
                                                 worldFromCurrent.inverse());
                        keyClouds.push_back(boundedPreviewCloud(submapLocal, loopCloudVoxel, 12000));
                    }
                    if (options.preview) {
                        std::vector<offline_preview::Point> display;
                        display.reserve(raw.size());
                        for (const auto& p : raw) {
                            const auto local = offline_lio::FastLioOffline::deskewPoint(
                                {Vec3d(p.x,p.y,p.z),p.offsetNs},accepted.back().lioMotion,fastLioConfig);
                            if (!local.allFinite() || local.norm()<options.blind || local.norm()>options.maxRange) continue;
                            const Vec3f w=(worldFromCurrent*Eigen::Vector4f(local.x(),local.y(),local.z(),1)).head<3>();
                            display.push_back({w.x(),w.y(),w.z(),float(p.reflectivity)});
                        }
                        previewAccum.addFrame(display);
                        if (acceptedId == 0 ||
                            acceptedId + 1 >= previewLastPublished +
                                                    static_cast<std::size_t>(options.previewInterval)) {
                            writePreviewArtifacts(options.previewDir, previewAccum.points(), trajectory,
                                                  static_cast<std::size_t>(scan.index + 1), scans.size(),
                                                  "registration", options);
                            previewLastPublished = static_cast<std::size_t>(acceptedId + 1);
                        }
                    }
                    if (acceptedId == 0 || (acceptedId + 1) % 10 == 0) {
                        std::cout << "scan " << scan.index
                                  << " points=" << lioResult.deskewed_points.size()
                                  << " fitness=" << lioResult.fitness
                                  << " rmse=" << lioResult.rmse
                                  << " lio=" << (lioResult.stationary_locked ? "static" : lioResult.lidar_corrected ? "corrected" : "imu_bridge")
                                  << '\n';
                    }
                    return;
                }
                // Keep the registration pass on the same gyro-only deskewed
                // cloud as the validated baseline.  Translation compensation
                // requires a jointly estimated continuous-time pose; using a
                // stale frame delta here can add motion instead of removing it
                // (especially after a provisional recovery), so it remains
                // disabled until that second pass is solved explicitly.
                auto points = processedPoints(scan, raw, preintegrator, calibration, options);
                auto local = cloudFromPoints(points);
                auto current = voxelCloud(local, options.icpVoxel);
                Vec3f scanTranslationDeskewLocal = Vec3f::Zero();
                const Mat4f poseBeforeRegistration = worldFromCurrent;
                const std::int64_t stampBeforeRegistration = lastAcceptedStamp;
                RegistrationResult registration{worldFromCurrent, 1.0, 0.0};
                RegistrationResult odometry{worldFromCurrent, 0.0, std::numeric_limits<double>::infinity()};
                bool odometryValid = false;
                std::string reason = "seed";
                const bool startupPoseLocked = false; // No unverified static lock in the legacy frontend.
                if (mapCloud && startupPoseLocked) {
                    registration = {worldFromCurrent, 1.0, 0.0};
                    reason = "startup_stationary_lock";
                    if (eskf.initialized()) {
                        eskf.synchronizeLidarPose(worldFromCurrent, scanTime);
                    }
                } else if (mapCloud) {
                    Mat4f predicted = worldFromCurrent;
                    if (options.useEskfPrediction) {
                        // The ESKF is opt-in because a stale board-side
                        // calibration must never be allowed to replace the
                        // last geometrically verified pose by default.
                        eskf.predictTo(scanTime);
                        predicted = eskf.lidarPose();
                    } else if (trackingStamp > 0) {
                        // Prefer a short-baseline geometric odometry seed over
                        // extrapolating two older map poses.  It follows the
                        // actual immediately preceding scan and therefore
                        // remains useful through a turn or a temporary map
                        // visibility change.
                        predicted = trackingPose;
                        if (previousTrackingStamp > 0 && trackingStamp > previousTrackingStamp) {
                            const double previousInterval =
                                (trackingStamp - previousTrackingStamp) * 1e-9;
                                const double futureInterval = (scanTime - trackingStamp) * 1e-9;
                            if (previousInterval > 1e-6 && futureInterval >= 0.0) {
                                predicted = constantVelocityPrediction(
                                    previousTrackingPose, trackingPose,
                                    futureInterval / previousInterval);
                            }
                        }
                    } else if (previousAcceptedStamp > 0 && lastAcceptedStamp > previousAcceptedStamp) {
                        // Extrapolate only between already accepted poses.  A
                        // rejected frame never changes either endpoint.
                        const double previousInterval =
                            (lastAcceptedStamp - previousAcceptedStamp) * 1e-9;
                        const double futureInterval = (scanTime - lastAcceptedStamp) * 1e-9;
                        if (previousInterval > 1e-6 && futureInterval >= 0.0) {
                            predicted = constantVelocityPrediction(
                                previousAcceptedPose, worldFromCurrent,
                                futureInterval / previousInterval);
                        }
                    }
                    if (!options.useEskfPrediction) {
                        // Translation keeps the conservative geometric seed,
                        // but attitude comes from the independently measured
                        // gyro increment.  Never extrapolate ICP rotation into
                        // a repeated wall/pipe branch.
                        predicted = applyGyroRotationPrediction(
                            predicted, worldFromCurrent, lastAcceptedStamp,
                            scanTime, preintegrator, calibration);
                    }

                    // Never reshape a sweep from an unverified translation
                    // prediction. Constant-velocity and free-running IMU
                    // translation are both wrong for a short interval when
                    // the operator turns around; applying either prediction
                    // to every point can move the scan out of the correct ICP
                    // basin before any LiDAR observation is evaluated. The
                    // first registration therefore stays gyro-only. Once a
                    // LiDAR pose is measured below, that measured delta is
                    // used for one bounded translation-deskew refinement.
                    Vec3f translationDeskewLocal = Vec3f::Zero();

                    // Compute a cheap, short-baseline registration for
                    // diagnostics. It is never used as an accepted pose or as
                    // the scan-to-map seed; only an independently validated
                    // map registration can advance the trajectory.
                    if (trackingScanCloud && !trackingScanCloud->empty()) {
                        const float trackerVoxel = std::max(options.icpVoxel, 0.08f);
                        const auto trackerCurrent = voxelCloud(current, trackerVoxel);
                        const auto trackerPrevious = voxelCloud(trackingScanCloud, trackerVoxel);
                        Mat4f relativeInitial = Mat4f::Identity();
                        if (trackingStamp > 0) {
                            relativeInitial = trackingPose.inverse() * predicted;
                        }
                        const auto relative = registerScan(trackerCurrent, trackerPrevious,
                                                           trackerVoxel, relativeInitial);
                        odometry.transform = trackingPose * relative.transform;
                        odometry.fitness = relative.fitness;
                        odometry.rmse = relative.rmse;
                        // The odometry gate is intentionally independent from
                        // the map gate.  A short-baseline scan pair has less
                        // accumulated drift and can be trusted at a slightly
                        // wider distance threshold, but never propagates a
                        // non-finite or grossly inconsistent solution.
                        const double odometryTranslation =
                            (odometry.transform.block<3, 1>(0, 3) - trackingPose.block<3, 1>(0, 3)).norm();
                        const double odometryAngle = rotationAngleDeg(odometry.transform, trackingPose);
                        const double odometryElapsed = std::max(0.001,
                            (scanTime - trackingStamp) * 1e-9);
                        odometryValid = odometry.transform.allFinite() &&
                                        std::isfinite(odometry.fitness) &&
                                        std::isfinite(odometry.rmse) &&
                                        // This is a diagnostic gate only; it
                                        // must never decide map acceptance.
                                        odometry.fitness >= std::max(0.45, options.minIcpFitness - 0.25) &&
                                        // A single sparse spinning scan has a
                                        // noisier nearest-neighbour RMSE than
                                        // the accumulated local map.  This is
                                        // The pairwise result is reported only
                                        // when it remains finite and bounded.
                                         odometry.rmse <= std::min(0.30, options.maxIcpRmse + 0.12) &&
                                        odometryTranslation <= options.registrationTranslationMargin +
                                            options.maxTranslationSpeed * odometryElapsed &&
                                        odometryAngle <= options.registrationRotationMarginDeg +
                                            options.maxRotationSpeedDeg * odometryElapsed;
                        // Keep the last verified pose (or the ESKF prediction)
                        // as the scan-to-map seed.  The pairwise result is
                        // diagnostic only; letting an unverified pairwise
                        // jump become the map seed was the source of the
                        // cascading loss of overlap after a single bad frame.
                    }
                    if (options.usePointToPlane) {
                        registration = registerAdaptiveVoxelPlanes(current, voxelPlaneMap,
                                                                   predicted);
                        // Rebuild the sweep once with the LiDAR-estimated
                        // inter-frame translation.  This couples translation
                        // deskew and map registration without trusting a
                        // free-running accelerometer trajectory.
                        if (registration.transform.allFinite()) {
                            const Vec3f measuredWorldDelta =
                                registration.transform.block<3, 1>(0, 3) -
                                worldFromCurrent.block<3, 1>(0, 3);
                            if (measuredWorldDelta.allFinite() && measuredWorldDelta.norm() <= 0.50f) {
                                const Vec3f measuredLocal =
                                    registration.transform.block<3, 3>(0, 0).transpose() *
                                    measuredWorldDelta;
                                if ((measuredLocal - translationDeskewLocal).norm() > 0.003f) {
                                    auto refinedPoints = processedPoints(
                                        scan, raw, preintegrator, calibration, options, measuredLocal);
                                    auto refinedLocal = cloudFromPoints(refinedPoints);
                                    auto refinedCurrent = voxelCloud(refinedLocal, options.icpVoxel);
                                    const auto refined = registerAdaptiveVoxelPlanes(
                                        refinedCurrent, voxelPlaneMap, registration.transform);
                                    const bool refinedUsable = refined.transform.allFinite() &&
                                        std::isfinite(refined.fitness) && std::isfinite(refined.rmse) &&
                                        refined.fitness + 0.03 >= registration.fitness &&
                                        refined.rmse <= registration.rmse + 0.01;
                                    if (refinedUsable) {
                                        points = std::move(refinedPoints);
                                        local = std::move(refinedLocal);
                                        current = std::move(refinedCurrent);
                                        registration = refined;
                                        scanTranslationDeskewLocal = measuredLocal;
                                        translationDeskewLocal = measuredLocal;
                                        ++translationDeskewScans;
                                    }
                                }
                            }
                        }
                        // During initial map warm-up, or in vegetation without
                        // stable planes, retain GICP as a measured fallback.
                        // A good voxel-plane result never goes through GICP.
                        const bool weakPlane = !std::isfinite(registration.fitness) ||
                                               !std::isfinite(registration.rmse) ||
                                               registration.fitness < options.minIcpFitness ||
                                               registration.rmse > options.maxIcpRmse ||
                                               registration.degenerate;
                        if (weakPlane) {
                            const auto fallback = registerScan(current, mapCloud, options.icpVoxel, predicted);
                            const bool fallbackBetter = std::isfinite(fallback.fitness) &&
                                                        std::isfinite(fallback.rmse) &&
                                                        ((registration.degenerate &&
                                                          fallback.fitness >= options.minIcpFitness &&
                                                          fallback.rmse <= options.maxIcpRmse) ||
                                                         fallback.fitness > registration.fitness ||
                                                         !std::isfinite(registration.rmse) ||
                                                         fallback.rmse < registration.rmse);
                            if (fallbackBetter) {
                                std::cout << (registration.degenerate
                                                  ? "voxel-plane degenerate at scan "
                                                  : "voxel-plane weak at scan ")
                                          << scan.index
                                          << "; using GICP fallback fitness=" << fallback.fitness
                                          << " rmse=" << fallback.rmse;
                                if (registration.degenerate) {
                                    std::cout << " translation_eigen_ratio="
                                              << registration.translationEigenRatio;
                                }
                                std::cout << '\n';
                                registration = fallback;
                            }
                        }
                    } else {
                        registration = registerScan(current, mapCloud, options.icpVoxel, predicted);
                    }
                    const double elapsed = std::max(0.001, (scanTime - lastAcceptedStamp) * 1e-9);
                    bool registrationValid = validRegistration(registration, worldFromCurrent,
                                                               elapsed, options, reason, &predicted);
                    if (registrationValid) {
                        registrationValid = rotationConsistentWithImu(
                            registration, predicted, options, reason);
                    }
                    // The short-baseline tracker is a useful prediction, but
                    // it must not become the only basin from which GICP is
                    // allowed to start.  A small odometry error can move a
                    // repetitive wall/pipe scan into a different local
                    // minimum; that is exactly the failure pattern where a
                    // previously stable run starts rejecting every frame at
                    // one scan.  Re-run the map registration from the last
                    // verified pose when the predictive result is weak (or
                    // when it is simply a different valid branch), and keep
                    // the candidate only if it passes the same strict gate.
                    if (!options.usePointToPlane && !options.useEskfPrediction && mapCloud) {
                        const auto baselineRegistration = registerScan(current, mapCloud,
                                                                        options.icpVoxel, worldFromCurrent);
                        std::string baselineReason;
                        bool baselineValid = validRegistration(baselineRegistration,
                                                               worldFromCurrent, elapsed,
                                                               options, baselineReason, &predicted);
                        if (baselineValid) {
                            baselineValid = rotationConsistentWithImu(
                                baselineRegistration, predicted, options, baselineReason);
                        }
                        auto qualityScore = [](const RegistrationResult& value) {
                            if (!std::isfinite(value.fitness) || !std::isfinite(value.rmse)) {
                                return -std::numeric_limits<double>::infinity();
                            }
                            return value.fitness - 2.0 * value.rmse;
                        };
                        if (baselineValid &&
                            (!registrationValid || qualityScore(baselineRegistration) >
                             qualityScore(registration) + 0.01)) {
                            registration = baselineRegistration;
                            registrationValid = true;
                            reason = "verified_pose_seed";
                            std::cout << "verified-pose seed selected at scan " << scan.index
                                      << " fitness=" << registration.fitness
                                      << " rmse=" << registration.rmse << '\n';
                        }
                    }
                    // A long local map is useful for coverage, but in a
                    // repetitive wall/pipe scene it can contain several
                    // geometrically similar branches.  GICP may then return
                    // a low-fitness local minimum even though the immediately
                    // recent submap still has a clean overlap.  Retry against
                    // a narrow recent submap before invoking any relaxed
                    // recovery path.  The candidate is accepted only through
                    // the normal motion/RMSE/fitness gate, so this cannot
                    // turn a bad branch into a map keyframe.
                    if (!registrationValid && !options.usePointToPlane && localParts.size() >= 2) {
                        constexpr std::size_t kNarrowMapFrames = 12;
                        const std::size_t narrowCount = std::min(kNarrowMapFrames, localParts.size());
                        auto narrowConcatenated = std::make_shared<Cloud>();
                        narrowConcatenated->reserve(current->size() * narrowCount);
                        const std::size_t first = localParts.size() - narrowCount;
                        for (std::size_t part = first; part < localParts.size(); ++part) {
                            if (localParts[part]) *narrowConcatenated += *localParts[part];
                        }
                        const auto narrowMap = voxelCloud(narrowConcatenated, options.icpVoxel);
                        if (narrowMap && narrowMap->size() >= 40) {
                            const auto narrowRegistration = registerScan(current, narrowMap,
                                                                         options.icpVoxel, predicted);
                            std::string narrowReason;
                            bool narrowValid = validRegistration(narrowRegistration, worldFromCurrent,
                                                                 elapsed, options, narrowReason, &predicted);
                            if (narrowValid) {
                                narrowValid = rotationConsistentWithImu(
                                    narrowRegistration, predicted, options, narrowReason);
                            }
                            if (narrowValid) {
                                registration = narrowRegistration;
                                registrationValid = true;
                                reason = "narrow_recent_submap";
                                std::cout << "recent-submap recovery at scan " << scan.index
                                          << " fitness=" << registration.fitness
                                          << " rmse=" << registration.rmse << '\n';
                            } else if (std::isfinite(narrowRegistration.fitness) &&
                                       (!std::isfinite(registration.fitness) ||
                                        narrowRegistration.fitness > registration.fitness + 0.03)) {
                                // Keep the better finite result for the
                                // subsequent diagnostics/recovery attempts,
                                // but do not mark it valid unless the strict
                                // gate above passed.
                                registration = narrowRegistration;
                                reason = narrowReason;
                            }
                        }
                    }
                    if (!registrationValid && !options.usePointToPlane && mapCloud) {
                        // The old stable front end effectively behaved like
                        // a raw-sweep matcher.  If the newly deskewed sweep
                        // loses lock, test the lossless raw sweep from both
                        // the predictive and verified-pose seeds.  This is a
                        // strict recovery path: it cannot accept a frame
                        // unless the ordinary quality and motion gates pass.
                        auto rawPointValues = rawPoints(raw, options);
                        auto rawLocal = cloudFromPoints(rawPointValues);
                        auto rawCurrent = voxelCloud(rawLocal, options.icpVoxel);
                        auto rawRegistration = registerScan(rawCurrent, mapCloud,
                                                             options.icpVoxel, predicted);
                        std::string rawReason;
                        bool rawValid = validRegistration(rawRegistration, worldFromCurrent,
                                                          elapsed, options, rawReason, &predicted);
                        if (rawValid) {
                            rawValid = rotationConsistentWithImu(
                                rawRegistration, predicted, options, rawReason);
                        }
                        if (!rawValid) {
                            const auto rawBaseline = registerScan(rawCurrent, mapCloud,
                                                                  options.icpVoxel,
                                                                  worldFromCurrent);
                            std::string rawBaselineReason;
                            bool rawBaselineValid = validRegistration(
                                rawBaseline, worldFromCurrent, elapsed,
                                options, rawBaselineReason, &predicted);
                            if (rawBaselineValid) {
                                rawBaselineValid = rotationConsistentWithImu(
                                    rawBaseline, predicted, options, rawBaselineReason);
                            }
                            if (rawBaselineValid) {
                                rawRegistration = rawBaseline;
                                rawReason = "raw_verified_pose_seed";
                                rawValid = true;
                            }
                        }
                        if (rawValid) {
                            points = std::move(rawPointValues);
                            local = rawLocal;
                            current = rawCurrent;
                            registration = rawRegistration;
                            scanTranslationDeskewLocal = Vec3f::Zero();
                            registrationValid = true;
                            reason = "raw_scan_fallback";
                            ++rawFallbackScans;
                            std::cout << "raw-scan recovery at scan " << scan.index
                                      << " fitness=" << registration.fitness
                                      << " rmse=" << registration.rmse << '\n';
                        }
                    }
                    // A failed frame must be recoverable without lowering the
                    // normal quality gate. Retry once at a wider voxel from
                    // the IMU-backed prediction. Multiple artificial yaw
                    // hypotheses made a false repeated-plane branch more
                    // likely than the physically measured direction.
                    if (!registrationValid && !options.usePointToPlane) {
                        const float recoveryVoxel = std::max(options.icpVoxel, 0.08f);
                        const auto recoveryCurrent = voxelCloud(current, recoveryVoxel);
                        const auto recoveryMap = voxelCloud(mapCloud, recoveryVoxel);
                        Options recoveryOptions = options;
                        // Recovery is allowed to search a wider basin, but it
                        // must be more convincing than an ordinary accepted
                        // frame.  This asymmetric rule closes the common
                        // failure mode where a repetitive wall/pipe texture
                        // produces a plausible-looking but wrong jump.
                        recoveryOptions.minIcpFitness = std::max(options.minIcpFitness, 0.75);
                        recoveryOptions.maxIcpRmse = std::min(options.maxIcpRmse, 0.10);
                        const std::array<Mat4f, 1> recoverySeeds{{predicted}};
                        RegistrationResult recoveryBest = registration;
                        for (const auto& seed : recoverySeeds) {
                            const auto candidate = registerScan(recoveryCurrent, recoveryMap,
                                                                 recoveryVoxel, seed);
                            const bool candidateFinite = candidate.transform.allFinite() &&
                                                         std::isfinite(candidate.fitness) &&
                                                         std::isfinite(candidate.rmse);
                            const bool bestFinite = recoveryBest.transform.allFinite() &&
                                                    std::isfinite(recoveryBest.fitness) &&
                                                    std::isfinite(recoveryBest.rmse);
                            if (candidateFinite &&
                                (!bestFinite || candidate.fitness > recoveryBest.fitness ||
                                 (candidate.fitness == recoveryBest.fitness &&
                                  candidate.rmse < recoveryBest.rmse))) {
                                recoveryBest = candidate;
                            }
                        }
                        std::string recoveryReason;
                        bool recoveryValid = validRegistration(
                            recoveryBest, worldFromCurrent, elapsed,
                            recoveryOptions, recoveryReason, &predicted);
                        if (recoveryValid) {
                            recoveryValid = rotationConsistentWithImu(
                                recoveryBest, predicted, options, recoveryReason);
                        }
                        if (recoveryValid) {
                            registration = recoveryBest;
                            reason = "recovered";
                            registrationValid = true;
                            ++recoveredScans;
                            std::cout << "recovered scan " << scan.index
                                      << " fitness=" << registration.fitness
                                      << " rmse=" << registration.rmse << '\n';
                        }
                    }

                    if (!registrationValid) {
                        ++rejected;
                        ++consecutiveRejected;
                        maximumConsecutiveRejected = std::max(maximumConsecutiveRejected,
                                                               consecutiveRejected);
                        const Vec3f reportedPosition = odometryValid
                            ? odometry.transform.block<3, 1>(0, 3)
                            : worldFromCurrent.block<3, 1>(0, 3);
                        trajectory.push_back({scan.index, scan.stamp, reportedPosition, registration.fitness,
                                              registration.rmse, 0, static_cast<int>(points.size()), false, reason});
                        // Keep the rejection diagnostic actionable. A map
                        // fitness drop alone does not tell us whether the
                        // short-baseline tracker also lost lock; without the
                        // latter it is impossible to distinguish a bad map
                        // branch from a genuinely underconstrained scan.
                        std::cout << "reject scan " << scan.index << ": " << reason
                                  << " | map_fit=" << registration.fitness
                                  << " map_rmse=" << registration.rmse
                                  << " odom=" << (odometryValid ? "valid" : "invalid")
                                  << " odom_fit=" << odometry.fitness
                                  << " odom_rmse=" << odometry.rmse << '\n';
                        return;
                    }
                    if (options.useEskfPrediction) {
                        // Feed the LiDAR pose measurement back into position,
                        // velocity, attitude, gravity and both IMU biases only
                        // when the user explicitly selected the ESKF path.
                        eskf.updateLidar(registration.transform, registration.fitness, registration.rmse);
                        // Do not replace the ICP measurement with the filter
                        // posterior.  That posterior can be several cm away
                        // after a weak update and would put the accepted cloud
                        // on a different trajectory than the one validated by
                        // scan-to-map registration.
                        eskf.synchronizeLidarPose(registration.transform, scanTime);
                        worldFromCurrent = registration.transform;
                    } else {
                        worldFromCurrent = registration.transform;
                    }
                } else {
                    eskf.initialize(worldFromCurrent, scanTime);
                }
                CloudPtr worldCloud = std::make_shared<Cloud>();
                pcl::transformPointCloud(*local, *worldCloud, worldFromCurrent);
                voxelPlaneMap.update(worldCloud);
                localParts.push_back(worldCloud);
                while (localParts.size() > options.localMapFrames) localParts.erase(localParts.begin());
                auto concatenated = std::make_shared<Cloud>();
                for (const auto& part : localParts) *concatenated += *part;
                mapCloud = voxelCloud(concatenated, options.icpVoxel);
                previousAcceptedPose = poseBeforeRegistration;
                previousAcceptedStamp = stampBeforeRegistration;
                lastAcceptedStamp = scanTime;
                previousTrackingPose = trackingPose;
                previousTrackingStamp = trackingStamp;
                trackingPose = worldFromCurrent;
                trackingStamp = scanTime;
                trackingScanCloud = current;
                consecutiveRejected = 0;
                const int acceptedId = static_cast<int>(accepted.size());
                const bool usedRawFallback = reason == "raw_scan_fallback" ||
                                             reason == "raw_verified_pose_seed";
                accepted.push_back({scan.index, worldFromCurrent, worldFromCurrent, registration.fitness,
                                    registration.rmse, 0, static_cast<int>(points.size()),
                                    usedRawFallback, scanTranslationDeskewLocal});
                trajectory.push_back({scan.index, scan.stamp, worldFromCurrent.block<3, 1>(0, 3), registration.fitness,
                                      registration.rmse, 0, static_cast<int>(points.size()), true, reason});
                if (options.preview &&
                    (acceptedId == 0 || (acceptedId + 1) % options.previewInterval == 0)) {
                    writePreviewPoseArtifact(options.previewDir, trajectory.back(), "registration");
                }
                if (options.poseGraph && (acceptedId % effectiveKeyframeStride == 0 || acceptedId == 0)) {
                    keyAcceptedIds.push_back(acceptedId);
                    // Loop closure only needs a coarse geometric signature.  Do
                    // not retain every 3 cm scan at full density for an hour-
                    // long capture; the final map is rebuilt from the raw bag
                    // in the second pass below.
                    const float loopCloudVoxel = std::max(0.06f, options.icpVoxel * 2.0f);
                    // Keep each loop-closure cloud bounded as well.  At 10 Hz
                    // with the default stride this is about 7,200 keyframes
                    // per hour; an unbounded per-keyframe cloud would defeat
                    // the otherwise streaming design.
                    // BTC is defined on a local *submap*, rather than a single
                    // sparse spinning scan.  Build that submap in the current
                    // keyframe coordinate frame from the bounded world-frame
                    // local-map parts already retained by the front end.  This
                    // is important for MID360: a single scan often contains
                    // only one dominant plane and consequently produces no
                    // stable binary corners/triangles.
                    auto btcSubmapWorld = std::make_shared<Cloud>();
                    for (const auto& part : localParts) {
                        if (part) *btcSubmapWorld += *part;
                    }
                    auto btcSubmap = std::make_shared<Cloud>();
                    pcl::transformPointCloud(*btcSubmapWorld, *btcSubmap, worldFromCurrent.inverse());
                    keyClouds.push_back(boundedPreviewCloud(btcSubmap, loopCloudVoxel, 12000));
                }
                if (options.preview) {
                    std::vector<offline_preview::Point> display;
                    display.reserve(raw.size());
                    std::uint32_t maxOffset=0;
                    for (const auto& r:raw) maxOffset=std::max(maxOffset,r.offsetNs);
                    for (const auto& p : raw) {
                        Vec3f q(p.x,p.y,p.z);
                        if (!usedRawFallback) {
                            q=deskewPoint(p,scan.timebase,preintegrator,calibration);
                            if (maxOffset) q+=float(p.offsetNs)/maxOffset*scanTranslationDeskewLocal;
                        }
                        if (!q.allFinite() || q.norm()<options.blind || q.norm()>options.maxRange) continue;
                        const Vec3f w=(worldFromCurrent*Eigen::Vector4f(q.x(),q.y(),q.z(),1)).head<3>();
                        display.push_back({w.x(),w.y(),w.z(),float(p.reflectivity)});
                    }
                    previewAccum.addFrame(display);
                    if (acceptedId == 0 ||
                        acceptedId + 1 >= previewLastPublished + static_cast<std::size_t>(options.previewInterval)) {
                        writePreviewArtifacts(options.previewDir, previewAccum.points(), trajectory,
                                              static_cast<std::size_t>(scan.index + 1), scans.size(),
                                              "registration", options);
                        previewLastPublished = static_cast<std::size_t>(acceptedId + 1);
                    }
                }
                if (acceptedId == 0 || (acceptedId + 1) % 10 == 0) {
                    std::cout << "scan " << scan.index << " points=" << points.size() << " fitness="
                              << registration.fitness << " rmse=" << registration.rmse << '\n';
                }
            } catch (const std::exception& error) {
                ++failures;
                trajectory.push_back({scan.index, scan.stamp, worldFromCurrent.block<3, 1>(0, 3), 0, 0, 0, 0, false, error.what()});
                std::cout << "skip scan " << scan.index << ": " << error.what() << '\n';
            }
        }, scans.size());
        if (accepted.empty()) throw std::runtime_error("no scans passed registration");
        const std::size_t registrationFailureLimit = std::max<std::size_t>(20, scans.size() / 4);
        const std::size_t unusableScans = static_cast<std::size_t>(rejected) +
                                          static_cast<std::size_t>(failures);
        if (unusableScans > registrationFailureLimit) {
            throw std::runtime_error("registration rejected or failed too many scans (" +
                                     std::to_string(unusableScans) + "/" + std::to_string(scans.size()) +
                                     "); refusing to publish an incomplete map");
        }

        std::cout << "startup stationary lock: " << stationaryLockedScans << " scans locked, "
                  << preInitializationSkipped << " pre-initialization scans skipped\n";
        const auto [optimizedPoses, loopEdges] = optimizePoseGraph(accepted, keyClouds, keyAcceptedIds, options);
        const std::size_t poseGraphKeyframeCount = keyAcceptedIds.size();
        for (std::size_t i = 0; i < accepted.size(); ++i) accepted[i].optimizedPose = optimizedPoses[i];
        std::cout << "pose graph: " << loopEdges << " validated loop closures\n";

        // Loop descriptors, local GICP clouds and the registration plane map
        // are no longer used after pose-graph optimization.  Release them
        // before constructing the refinement map, otherwise a long capture
        // temporarily keeps both full plane maps plus every keyframe cloud.
        keyClouds.clear();
        keyClouds.shrink_to_fit();
        keyAcceptedIds.clear();
        keyAcceptedIds.shrink_to_fit();
        localParts.clear();
        localParts.shrink_to_fit();
        mapCloud.reset();
        trackingScanCloud.reset();
        voxelPlaneMap.clear();

        std::unordered_map<int, std::size_t> acceptedByScan;
        acceptedByScan.reserve(accepted.size());
        for (std::size_t i = 0; i < accepted.size(); ++i) {
            acceptedByScan[accepted[i].scanIndex] = i;
        }
        std::size_t multiScanWindows = 0, multiScanAccepted = 0, multiScanCorrected = 0;
        double multiScanMaximumTranslation = 0, multiScanMaximumRotation = 0;
        if (options.localMultiScan && useFastLio && !externalTrajectory) {
            std::cout << "local multi-scan: bounded joint pose/plane refinement before voxel fusion\n";
            AtomicTextFile auditFile(options.output.parent_path() / "local_multi_scan.csv");
            auto& audit = auditFile.stream();
            audit << "first_scan,last_scan,accepted,planes,withheld_points,before_rmse,after_rmse,max_translation,max_rotation,reason,objective_before,objective_after,iterations,withheld_planes\n";
            std::deque<offline_joint::Frame> window;
            std::vector<Mat4f> originalPoses;
            for (const auto& scan : accepted) originalPoses.push_back(scan.optimizedPose);
            const std::size_t windowSize = static_cast<std::size_t>(options.jointWindowScans), stride = windowSize / 2;
            const auto refineWindow = [&]() {
                if (window.size() < 5) return;
                const bool moving = std::any_of(window.begin(), window.end(),
                    [](const auto& frame) { return !frame.fixed; });
                if (!moving) return;
                std::vector<offline_joint::Frame> frames(window.begin(), window.end());
                auto report = offline_joint::refine(frames);
                // Overlapping windows must respect the original trajectory's
                // bounds, rather than accumulating individually small updates.
                if (report.accepted) {
                    for (const auto& frame : frames) {
                        const auto id = acceptedByScan.at(frame.id);
                        const Mat4f candidate = frame.pose.cast<float>();
                        if ((candidate.block<3,1>(0,3)-originalPoses[id].block<3,1>(0,3)).norm() > .025f ||
                            rotationAngleDeg(candidate, originalPoses[id]) > .5) {
                            report.accepted = false; break;
                        }
                    }
                }
                ++multiScanWindows;
                audit << frames.front().id << ',' << frames.back().id << ',' << report.accepted
                      << ',' << report.planes << ',' << report.validation_points << ','
                      << report.validation_before << ',' << report.validation_after << ','
                      << report.max_translation << ',' << report.max_rotation << ',' << report.reason
                      << ',' << report.objective_before << ',' << report.objective_after
                      << ',' << report.iterations << ',' << report.validation_planes << '\n';
                if (!report.accepted) return;
                ++multiScanAccepted;
                multiScanMaximumTranslation = std::max(multiScanMaximumTranslation, report.max_translation);
                multiScanMaximumRotation = std::max(multiScanMaximumRotation, report.max_rotation);
                for (std::size_t i = 0; i < frames.size(); ++i) {
                    const auto found = acceptedByScan.find(frames[i].id);
                    if (found == acceptedByScan.end()) continue;
                    auto& scan = accepted[found->second];
                    if (scan.stationaryLocked) continue;
                    if ((scan.optimizedPose.cast<double>() - frames[i].pose).norm() > 1e-8) {
                        scan.optimizedPose = frames[i].pose.cast<float>();
                        ++multiScanCorrected;
                    }
                    window[i].pose = frames[i].pose;
                }
                std::cout << "local multi-scan " << frames.front().id << '-' << frames.back().id
                          << ": withheld RMSE " << report.validation_before << " -> "
                          << report.validation_after << " m" << std::endl;
            };
            dataset.streamScans([&](const ScanMeta& scan, const std::vector<LidarPoint>& raw) {
                const auto found = acceptedByScan.find(scan.index);
                if (found == acceptedByScan.end()) return;
                const auto& saved = accepted[found->second];
                if (!window.empty() && scan.index != window.back().id + 1) {
                    refineWindow();
                    window.clear();
                }
                offline_joint::Frame frame;
                frame.id = scan.index;
                frame.pose = saved.optimizedPose.cast<double>();
                frame.fixed = saved.stationaryLocked;
                frame.points.reserve(raw.size());
                for (const auto& p : raw) {
                    const offline_lio::LidarPoint point{Vec3d(p.x,p.y,p.z),p.offsetNs};
                    const Vec3f corrected = offline_lio::FastLioOffline::deskewPoint(
                        point, saved.lioMotion, fastLioConfig);
                    if (corrected.allFinite() && corrected.norm() >= options.blind &&
                        corrected.norm() <= options.maxRange) frame.points.push_back(corrected);
                }
                window.push_back(std::move(frame));
                if (window.size() == windowSize) {
                    refineWindow();
                    for (std::size_t i = 0; i < stride; ++i) window.pop_front();
                }
            }, scans.size());
            refineWindow();
            auditFile.commit();
            std::cout << "local multi-scan: " << multiScanAccepted << '/' << multiScanWindows
                      << " windows accepted, " << multiScanCorrected << " pose updates\n";
        }
        offline_bundle::Report spatialReport;
        if (options.spatialBundle && useFastLio && !externalTrajectory) {
            std::vector<offline_joint::Frame> frames;
            frames.reserve(accepted.size());
            dataset.streamScans([&](const ScanMeta& scan,const std::vector<LidarPoint>& raw) {
                const auto found=acceptedByScan.find(scan.index);
                if(found==acceptedByScan.end())return;
                const auto& saved=accepted[found->second];
                offline_joint::Frame f;f.id=scan.index;f.fixed=saved.stationaryLocked;
                f.pose=saved.optimizedPose.cast<double>();
                const std::size_t stride=std::max<std::size_t>(1,(raw.size()+2399)/2400);
                for(std::size_t i=0;i<raw.size();i+=stride) {
                    const auto& p=raw[i];
                    const Vec3f q=offline_lio::FastLioOffline::deskewPoint(
                        {Vec3d(p.x,p.y,p.z),p.offsetNs},saved.lioMotion,fastLioConfig);
                    if(q.allFinite() && q.norm()>=options.blind && q.norm()<=options.maxRange)f.points.push_back(q);
                }
                frames.push_back(std::move(f));
            },scans.size());
            std::cout<<"global spatial bundle: "<<frames.size()<<" scans, independent withheld cells"<<std::endl;
            spatialReport=offline_bundle::refine(frames);
            if(spatialReport.accepted)for(const auto& f:frames) {
                auto& saved=accepted[acceptedByScan.at(f.id)];
                if(!saved.stationaryLocked)saved.optimizedPose=f.pose.cast<float>();
            }
            AtomicTextFile reportFile(options.output.parent_path()/"spatial_bundle.json");
            reportFile.stream()<<"{\n  \"accepted\": "<<(spatialReport.accepted?"true":"false")
                <<",\n  \"reason\": \""<<spatialReport.reason<<"\",\n  \"planes\": "<<spatialReport.planes
                <<",\n  \"validation_planes\": "<<spatialReport.validationPlanes
                <<",\n  \"validation_points\": "<<spatialReport.validationPoints
                <<",\n  \"heldout_before_m\": "<<spatialReport.before
                <<",\n  \"heldout_after_m\": "<<spatialReport.after
                <<",\n  \"maximum_translation_m\": "<<spatialReport.maxTranslation
                <<",\n  \"maximum_rotation_rad\": "<<spatialReport.maxRotation<<"\n}\n";
            reportFile.commit();
            std::cout<<"global spatial bundle: "<<spatialReport.reason<<" heldout "
                <<spatialReport.before<<" -> "<<spatialReport.after<<" m"<<std::endl;
        }
        std::size_t finalRefinedScans = 0;
        std::size_t finalRefinementRejected = 0;
        if (options.finalPoseRefinement && !useFastLio) {
            std::cout << "final surface refinement: rebuilding voxel-plane map from optimized trajectory\n";
            AdaptiveVoxelPlaneMap refinementMap(calibration.lioVoxelSize,
                                                 calibration.lioPlaneThreshold);
            dataset.streamScans([&](const ScanMeta& scan, const std::vector<LidarPoint>& raw) {
                const auto found = acceptedByScan.find(scan.index);
                if (found == acceptedByScan.end()) return;
                const std::size_t id = found->second;
                try {
                    Mat4f pose = accepted[id].optimizedPose;
                    const bool startupPoseLocked = accepted[id].stationaryLocked;
                    auto pointValues = processedPoints(scan, raw, preintegrator, calibration,
                                                       options,
                                                       accepted[id].translationDeskewLocal);
                    auto localCloud = cloudFromPoints(pointValues);
                    auto registrationCloud = voxelCloud(localCloud, options.icpVoxel);
                    if (!startupPoseLocked && refinementMap.size() >= 20) {
                        const auto refined = registerAdaptiveVoxelPlanes(
                            registrationCloud, refinementMap, pose);
                        const Mat4f correction = refined.transform * pose.inverse();
                        const double correctionTranslation =
                            correction.block<3, 1>(0, 3).norm();
                        const double correctionRotation =
                            rotationAngleDeg(correction, Mat4f::Identity());
                        const bool valid = refined.transform.allFinite() &&
                            std::isfinite(refined.fitness) && std::isfinite(refined.rmse) &&
                            refined.fitness >= options.minIcpFitness &&
                            refined.rmse <= std::min(0.06, options.maxIcpRmse) &&
                            correctionTranslation <= options.refinementMaxTranslation &&
                            correctionRotation <= options.refinementMaxRotationDeg;
                        if (valid) {
                            pose = refined.transform;
                            accepted[id].optimizedPose = pose;
                            accepted[id].fitness = refined.fitness;
                            accepted[id].rmse = refined.rmse;
                            ++finalRefinedScans;
                        } else {
                            ++finalRefinementRejected;
                        }
                    }
                    auto worldCloud = std::make_shared<Cloud>();
                    pcl::transformPointCloud(*localCloud, *worldCloud, pose);
                    refinementMap.update(worldCloud);
                } catch (const std::exception&) {
                    ++finalRefinementRejected;
                }
            }, scans.size());
            std::cout << "final surface refinement: corrected " << finalRefinedScans
                      << " scans, kept pose-graph pose for " << finalRefinementRejected
                      << " scans\n";
        } else if (options.finalPoseRefinement && useFastLio) {
            std::cout << "final surface refinement: skipped for FAST-LIO; "
                         "the tightly coupled trajectory is kept internally consistent\n";
        }
        if (options.preview) {
            // Registration snapshots and trajectory rows use pre-graph poses.
            // Switch the whole trajectory atomically before fusion rather
            // than mixing an optimized prefix with an unoptimized suffix.
            for (auto& row : trajectory) {
                const auto found = acceptedByScan.find(row.index);
                if (found != acceptedByScan.end()) {
                    row.position = accepted[found->second].optimizedPose.block<3, 1>(0, 3);
                }
            }
            previewAccum.clear();
            writePreviewArtifacts(options.previewDir, previewAccum.points(), trajectory,
                                  0, accepted.size(), "fusion", options);
        }

        DiskVoxelFusion lidarFusion(scratch, "lidar_depth", options.lidarMapVoxel,
                                    options.fusionCachePoints, options.fusionMergeFanIn);
        DiskVoxelFusion rgbFusion(scratch, "rgb", options.mapVoxel,
                                  options.fusionCachePoints, options.fusionMergeFanIn, options.rgbBestColor);
        std::unordered_map<int, std::size_t> trajectoryByScan;
        trajectoryByScan.reserve(trajectory.size());
        for (std::size_t i = 0; i < trajectory.size(); ++i) trajectoryByScan[trajectory[i].index] = i;
        std::uint64_t totalColored = 0;
        std::uint64_t blurredImagesSkipped = 0;
        int fusionFailures = 0;
        ImageCache imageCache(options.imageCacheSize);
        const RgbPoseTimeline rgbTimeline(accepted, calibration);
        if(useFastLio) writeMetricPoseExports(options.output.parent_path(),accepted,dataset.rgb(),rgbTimeline);
        const auto rgbScans = !options.lidarOnly && useFastLio ? selectRgbKeyframes(accepted, scans, dataset.rgb(),
            rgbTimeline, options, imageCache) : scans;
        const bool finalRgbUsesLidar = options.rgbMapReprojection && useFastLio && options.rgbFromLidarGeometry;
        std::unordered_map<std::string, std::pair<std::uint64_t, std::uint64_t>> rgbUsage;
        std::unordered_map<std::string, std::uint32_t> rgbSourceIds;
        for (std::size_t i = 0; i < dataset.rgb().size(); ++i) {
            rgbSourceIds.emplace(dataset.rgb()[i].image.generic_string(), static_cast<std::uint32_t>(i + 1));
        }
        offline_preview::Cloud fusionPreviewAccum(options.previewVoxel, options.previewMaxPoints);
        std::size_t fusionLastPublished = 0;
        dataset.streamScans([&](const ScanMeta& scan, const std::vector<LidarPoint>& raw) {
            try {
                const auto found = acceptedByScan.find(scan.index);
                if (found == acceptedByScan.end()) return;
                const std::size_t acceptedId = found->second;
                const Mat4f startPose = accepted[acceptedId].optimizedPose;
                std::uint64_t scanDurationNs = 0;
                for (const auto& point : raw) {
                    scanDurationNs = std::max(scanDurationNs,
                                              static_cast<std::uint64_t>(point.offsetNs));
                }
                // offset_time is the authoritative sweep clock. Reject
                // corrupt spans and use the next raw LiDAR timebase only as a
                // bounded fallback.
                if (scanDurationNs < 1000000ULL || scanDurationNs > 250000000ULL) {
                    scanDurationNs = 100000000ULL;
                    const std::size_t nextRawId = static_cast<std::size_t>(scan.index + 1);
                    if (nextRawId < scans.size() && scans[nextRawId].timebase > scan.timebase) {
                        const std::uint64_t rawGap = scans[nextRawId].timebase - scan.timebase;
                        if (rawGap >= 10000000ULL && rawGap <= 250000000ULL) {
                            scanDurationNs = rawGap;
                        }
                    }
                }
                std::vector<WeightedPoint> rgbOnly;
                std::vector<WeightedPoint> lidarOnly;
                int projected = 0;
                bool imageRejectedForBlur = false;
                const auto& rgbScan = rgbScans[static_cast<std::size_t>(scan.index)];
                const auto source = rgbSourceIds.find(rgbScan.image.generic_string());
                const auto sourceImage = source == rgbSourceIds.end() ? 0u : source->second;
                auto geometry = motionCompensatedGeometry(raw, startPose, scanDurationNs,
                                                           rgbScan, preintegrator, calibration, options,
                                                           imageCache,
                                                           projected, &rgbOnly, &lidarOnly,
                                                           &imageRejectedForBlur,
                                                           !accepted[acceptedId].usedRawFallback,
                                                           accepted[acceptedId].translationDeskewLocal,
                                                           useFastLio ? &accepted[acceptedId].lioMotion : nullptr,
                                                           useFastLio ? &fastLioConfig : nullptr,
                                                           useFastLio ? &rgbTimeline : nullptr,
                                                           options.rgbDirectColor ? sourceImage : 0u);
                if (imageRejectedForBlur) ++blurredImagesSkipped;
                if (options.preview) {
                    fusionPreviewAccum.addFrame(lidarOnly);
                }
                lidarFusion.addFrame(lidarOnly);
                if (!rgbOnly.empty()) {
                    for (auto& point : rgbOnly) point.sourceImage = sourceImage;
                    totalColored += static_cast<std::uint64_t>(rgbOnly.size());
                    if (!finalRgbUsesLidar) rgbFusion.addFrame(rgbOnly);
                    auto& usage = rgbUsage[rgbScan.image.generic_string()];
                    ++usage.first; usage.second += rgbOnly.size();
                }
                accepted[acceptedId].projected = projected;
                const auto trajectoryFound = trajectoryByScan.find(scan.index);
                if (trajectoryFound != trajectoryByScan.end()) {
                    auto& row = trajectory[trajectoryFound->second];
                    row.position = accepted[acceptedId].optimizedPose.block<3, 1>(0, 3);
                    row.projected = projected;
                    if (options.preview &&
                        (acceptedId == 0 || (acceptedId + 1) % options.previewInterval == 0)) {
                        writePreviewPoseArtifact(options.previewDir, row, "fusion");
                    }
                }
                if (acceptedId == 0 || (acceptedId + 1) % 25 == 0) std::cout << "fuse " << acceptedId + 1
                                                                              << "/" << accepted.size() << " projected=" << projected << '\n';
                if (options.preview &&
                    (acceptedId == 0 || acceptedId + 1 >= fusionLastPublished +
                                                   static_cast<std::size_t>(options.previewInterval))) {
                    writePreviewArtifacts(options.previewDir, fusionPreviewAccum.points(), trajectory,
                                          acceptedId + 1, accepted.size(), "fusion", options);
                    fusionLastPublished = acceptedId + 1;
                }
            } catch (const std::exception& error) {
                ++fusionFailures;
                std::cout << "skip fusion scan " << scan.index << ": " << error.what() << '\n';
            }
        }, scans.size());
        const std::size_t fusionFailureLimit = std::max<std::size_t>(3, accepted.size() / 100);
        if (static_cast<std::size_t>(fusionFailures) > fusionFailureLimit) {
            throw std::runtime_error("fusion failed for too many scans (" +
                                     std::to_string(fusionFailures) + "/" +
                                     std::to_string(accepted.size()) +
                                     "); refusing to publish an incomplete map");
        }
        // Finalize directly from disk tiles.  Neither product is materialized
        // as one process-wide vector, so peak memory depends on local scene
        // density rather than capture duration or total map size.
            const fs::path lidarOutput = options.output.parent_path() / "lidar_registered.ply";
        const bool reprojectRgb=!options.lidarOnly && options.rgbMapReprojection && useFastLio && !dataset.rgb().empty();
        std::vector<DiskVoxelFusion::SpatialChunk> lidarTiles,rgbTiles;
        const auto lidarStats = finalizeProductStreaming(lidarFusion, "lidar", lidarOutput,
                                                         scratch, options,true,reprojectRgb?&lidarTiles:nullptr);
        // Final RGB uses finalized LiDAR coordinates. Filtering/smoothing a
        // second intermediate geometry would be discarded by that pass.
        const bool skipIntermediateRgbGeometry = reprojectRgb && options.rgbFromLidarGeometry;
        StreamingProductStats rgbStats;
        if (!options.lidarOnly && !skipIntermediateRgbGeometry) {
            rgbStats = finalizeProductStreaming(rgbFusion, "RGB", options.output,
                                                scratch, options,true,reprojectRgb?&rgbTiles:nullptr);
        }
        if(reprojectRgb) {
            reprojectFinalRgb(lidarTiles,rgbTiles,dataset.rgb(),rgbUsage,rgbTimeline,
                              calibration,options,scratch,imageCache,rgbStats);
            for(const auto& tile:lidarTiles) fs::remove(tile.path);
            for(const auto& tile:rgbTiles) fs::remove(tile.path);
        }
        writePointRetentionSvg(options.output.parent_path() / "point_retention.svg",
                               lidarStats, rgbStats);
        writeFusionStats(options.output.parent_path() / "fusion_stats.json", lidarStats, rgbStats, options);
        {
            AtomicTextFile usageFile(options.output.parent_path() / "rgb_frame_usage.csv");
            auto& out = usageFile.stream();
            out << "image_file,used_scan_count,projected_point_count,final_rgb_point_count,disposition\n";
            for (std::size_t i = 0; i < dataset.rgb().size(); ++i) {
                const auto& image = dataset.rgb()[i];
                const auto found = rgbUsage.find(image.image.generic_string());
                const auto counts = found == rgbUsage.end() ? std::pair<std::uint64_t, std::uint64_t>{0, 0} : found->second;
                const auto final = rgbStats.sourceImagePoints.find(static_cast<std::uint32_t>(i + 1));
                const auto finalCount = final == rgbStats.sourceImagePoints.end() ? 0ULL : final->second;
                out << '"' << image.image.generic_string() << "\"," << counts.first << ',' << counts.second
                    << ',' << finalCount << ',' << (!options.rgbBestColor ? "mixed_colour_no_single_source" :
                        (finalCount ? "used_in_final_map" : (counts.first ? "not_retained" : "not_selected"))) << '\n';
            }
            usageFile.commit();
        }
        // Older builds produced a third mixed-colour geometry product.  It is
        // redundant with the two explicit products and can be mistaken for a
        // current result when reusing an output directory.
        std::error_code staleGeometryError;
        fs::remove(options.output.parent_path() / "geometry_registered.ply", staleGeometryError);
        writeTrajectory(options.output.parent_path() / "trajectory.csv", trajectory);
        writeTrajectorySvg(options.output.parent_path() / "trajectory.svg", trajectory);
        writeRegistrationQualitySvg(options.output.parent_path() / "registration_quality.svg", trajectory);
        if (options.preview) {
            writePreviewArtifacts(options.previewDir, fusionPreviewAccum.points(), trajectory, accepted.size(), accepted.size(),
                                  "complete", options);
            if (!accepted.empty()) {
                const int lastScan = accepted.back().scanIndex;
                for (auto it = trajectory.rbegin(); it != trajectory.rend(); ++it) {
                    if (it->index == lastScan) {
                        writePreviewPoseArtifact(options.previewDir, *it, "complete");
                        break;
                    }
                }
            }
        }
        AtomicTextFile statsFile(options.output.parent_path() / "stats.json");
        auto& stats = statsFile.stream();
        stats << "{\n  \"frames\": " << dataset.scans().size() << ",\n"
              << "  \"unique_scans\": " << scans.size() << ",\n"
              << "  \"accepted_scans\": " << accepted.size() << ",\n"
              << "  \"rejected_scans\": " << rejected << ",\n"
              << "  \"startup_static_locked_scans\": " << stationaryLockedScans << ",\n"
              << "  \"pre_initialization_skipped_scans\": " << preInitializationSkipped << ",\n"
              << "  \"startup_static_begin_ns\": " << startupWindow.begin << ",\n"
              << "  \"startup_static_end_ns\": " << startupWindow.end << ",\n"
              << "  \"recovered_scans\": " << recoveredScans << ",\n"
              << "  \"raw_fallback_scans\": " << rawFallbackScans << ",\n"
              << "  \"translation_deskew_scans\": " << translationDeskewScans << ",\n"
              << "  \"max_consecutive_rejected\": " << maximumConsecutiveRejected << ",\n"
              << "  \"failed_scans\": " << failures << ",\n"
              << "  \"geometry_backend\": \"" << (externalTrajectory ? "GLIM external optimized trajectory" : options.frontend) << "\",\n"
              << "  \"fusion_failures\": " << fusionFailures << ",\n"
              << "  \"pose_graph_loop_edges\": " << loopEdges << ",\n"
              << "  \"local_multi_scan_enabled\": " << (options.localMultiScan && useFastLio && !externalTrajectory ? "true" : "false") << ",\n"
              << "  \"local_multi_scan_windows\": " << multiScanWindows << ",\n"
              << "  \"local_multi_scan_window_scans\": " << options.jointWindowScans << ",\n"
              << "  \"local_multi_scan_accepted_windows\": " << multiScanAccepted << ",\n"
              << "  \"local_multi_scan_pose_updates\": " << multiScanCorrected << ",\n"
              << "  \"local_multi_scan_max_translation_m\": " << multiScanMaximumTranslation << ",\n"
              << "  \"local_multi_scan_max_rotation_rad\": " << multiScanMaximumRotation << ",\n"
              << "  \"final_pose_refinement_enabled\": "
              << (options.finalPoseRefinement && !useFastLio ? "true" : "false") << ",\n"
              << "  \"final_pose_refined_scans\": " << finalRefinedScans << ",\n"
              << "  \"final_pose_refinement_rejected\": " << finalRefinementRejected << ",\n"
              << "  \"loop_retrieval\": \"" << (options.btcLoop ? "btc" : "scan_context") << "\",\n"
              << "  \"btc_validation_mode\": " << (options.btcLoop ? "true" : "false") << ",\n"
#if defined(OFFLINE_HAVE_CERES)
              << "  \"pose_graph_backend\": \"ceres_cpu\",\n"
#else
              << "  \"pose_graph_backend\": \"eigen_fallback\",\n"
#endif
              << "  \"lidar_points_before_isolation\": " << lidarStats.beforeIsolation << ",\n"
              << "  \"rgb_points_before_isolation\": " << rgbStats.beforeIsolation << ",\n"
              << "  \"multiview_support_applied\": "
              << (lidarStats.supportApplied ? "true" : "false") << ",\n"
              << "  \"lidar_min_frame_support\": " << options.lidarMinFrameSupport << ",\n"
              << "  \"support_radius_m\": " << options.supportRadius << ",\n"
              << "  \"support_min_neighbors\": " << options.supportMinNeighbors << ",\n"
              << "  \"lidar_support_removed\": " << lidarStats.supportRemoved << ",\n"
              << "  \"lidar_points_after_support\": " << lidarStats.afterSupport << ",\n"
              << "  \"lidar_isolation_removed\": "
              << (lidarStats.beforeIsolation - lidarStats.afterIsolation) << ",\n"
              << "  \"lidar_edge_plane_removed\": "
              << lidarStats.edgePlaneRemoved << ",\n"
              << "  \"rgb_isolation_removed\": "
              << (rgbStats.beforeIsolation - rgbStats.afterIsolation) << ",\n"
              << "  \"lidar_points_after_isolation\": " << lidarStats.afterIsolation << ",\n"
              << "  \"rgb_points_after_isolation\": " << rgbStats.afterIsolation << ",\n"
              << "  \"lidar_statistical_removed\": "
              << (lidarStats.afterEdgePlane - lidarStats.afterDenoise) << ",\n"
              << "  \"rgb_statistical_removed\": "
              << (rgbStats.afterEdgePlane - rgbStats.afterDenoise) << ",\n"
              << "  \"lidar_points_after_denoise\": " << lidarStats.afterDenoise << ",\n"
              << "  \"lidar_points_after_surface\": " << lidarStats.afterSurface << ",\n"
              << "  \"lidar_surface_fusion_enabled\": " << (options.surfaceFusion ? "true" : "false") << ",\n"
              << "  \"surface_mode\": \"" << (options.surface.reconstructSurface ? "sheets" : "legacy") << "\",\n"
              << "  \"surface_reconstruction_radius_m\": " << options.surface.reconstructionRadius << ",\n"
              << "  \"surface_reconstruction_strength\": " << options.surface.reconstructionStrength << ",\n"
              << "  \"surface_reconstruction_models\": " << lidarStats.surface.reconstructionModels << ",\n"
              << "  \"surface_reconstruction_ambiguous_points\": " << lidarStats.surface.reconstructionAmbiguous << ",\n"
              << "  \"surface_wide_support\": " << (options.surface.reconstructionWideSupport ? "true" : "false") << ",\n"
              << "  \"surface_multiscale\": " << (options.surface.reconstructionMultiscale ? "true" : "false") << ",\n"
              << "  \"surface_fine_guard\": " << (options.surface.reconstructionFineGuard ? "true" : "false") << ",\n"
              << "  \"surface_details\": " << (options.surface.reconstructionDetails ? "true" : "false") << ",\n"
              << "  \"surface_layers_experimental\": " << (options.surface.reconstructionLayers ? "true" : "false") << ",\n"
              << "  \"surface_layer_models\": " << lidarStats.surface.layerModels << ",\n"
              << "  \"surface_layer_corrected\": " << lidarStats.surface.layerCorrected << ",\n"
              << "  \"surface_layer_ambiguous\": " << lidarStats.surface.layerAmbiguous << ",\n"
              << "  \"surface_detail_models\": " << lidarStats.surface.detailModels << ",\n"
              << "  \"surface_detail_corrected\": " << lidarStats.surface.detailCorrected << ",\n"
              << "  \"surface_corners_experimental\": " << (options.surface.reconstructionCorners ? "true" : "false") << ",\n"
              << "  \"surface_corner_models\": " << lidarStats.surface.cornerModels << ",\n"
              << "  \"surface_corner_corrected\": " << lidarStats.surface.cornerCorrected << ",\n"
              << "  \"surface_no_support\": " << lidarStats.surface.reconstructionNoSupport << ",\n"
              << "  \"surface_normal_conflict\": " << lidarStats.surface.reconstructionNormalConflict << ",\n"
              << "  \"surface_depth_conflict\": " << lidarStats.surface.reconstructionDepthConflict << ",\n"
              << "  \"surface_structure_protected\": " << lidarStats.surface.reconstructionProtected << ",\n"
              << "  \"surface_displacement_limited\": " << lidarStats.surface.reconstructionLimited << ",\n"
              << "  \"lidar_surface_corrected\": " << lidarStats.surface.corrected << ",\n"
              << "  \"adaptive_planar_enabled\": " << (options.surface.adaptivePlanar ? "true" : "false") << ",\n"
              << "  \"lidar_planar_models\": " << lidarStats.surface.planarModels << ",\n"
              << "  \"lidar_adaptive_corrected\": " << lidarStats.surface.adaptiveCorrected << ",\n"
              << "  \"surface_accepted_support_only\": true,\n"
              << "  \"surface_model_consensus_enabled\": " << (options.surface.modelConsensus ? "true" : "false") << ",\n"
              << "  \"lidar_consensus_corrected\": " << lidarStats.surface.consensusCorrected << ",\n"
              << "  \"lidar_surface_rejected\": " << lidarStats.surface.rejected << ",\n"
              << "  \"lidar_surface_unchanged\": " << lidarStats.surface.unchanged << ",\n"
              << "  \"lidar_surface_mean_displacement_m\": "
              << (lidarStats.surface.corrected ? lidarStats.surface.displacementSum /
                  static_cast<double>(lidarStats.surface.corrected) : 0.0) << ",\n"
              << "  \"lidar_surface_max_displacement_m\": " << lidarStats.surface.maxDisplacement << ",\n"
              << "  \"surface_radius_m\": " << options.surface.radius << ",\n"
              << "  \"surface_strength\": " << options.surface.strength << ",\n"
              << "  \"rgb_points_after_denoise\": " << rgbStats.afterDenoise << ",\n"
              << "  \"lidar_filter_tiles\": " << lidarStats.tileCount << ",\n"
              << "  \"rgb_filter_tiles\": " << rgbStats.tileCount << ",\n"
              << "  \"icp_voxel_m\": " << options.icpVoxel << ",\n"
              << "  \"lio_map_voxel_m\": " << calibration.lioVoxelSize << ",\n"
              << "  \"lio_plane_threshold_m2\": " << calibration.lioPlaneThreshold << ",\n"
              << "  \"blind_m\": " << options.blind << ",\n"
              << "  \"max_range_m\": " << options.maxRange << ",\n"
              << "  \"edge_plane_residual_m\": " << options.edgePlaneResidual << ",\n"
              << "  \"map_voxel_m\": " << options.mapVoxel << ",\n"
              << "  \"lidar_map_voxel_m\": " << options.lidarMapVoxel << ",\n"
              << "  \"registration_frontend\": \""
              << (externalTrajectory ? "glim_external_optimized" : useFastLio ? "fast_lio_tightly_coupled"
                             : (options.usePointToPlane ? "legacy_adaptive_voxel_plane" : "legacy_gicp"))
              << "\",\n"
              << "  \"eskf_prediction_enabled\": "
              << (useFastLio || options.useEskfPrediction ? "true" : "false") << ",\n"
              << "  \"image_time_offset_s\": " << calibration.imageTimeOffsetSec << ",\n"
              << "  \"rgb_clock\": \"" << options.rgbClock << "\",\n"
              << "  \"rgb_motion_compensation\": " << (useFastLio ? "true" : "false") << ",\n"
              << "  \"rgb_map_reprojection\": " << (reprojectRgb ? "true" : "false") << ",\n"
              << "  \"rgb_direct_color\": " << (options.rgbDirectColor ? "true" : "false") << ",\n"
              << "  \"rgb_occlusion_check\": " << (options.rgbOcclusionCheck ? "true" : "false") << ",\n"
              << "  \"rgb_photometric_refinement_enabled\": " << (options.rgbPhotometricRefinement ? "true" : "false") << ",\n"
              << "  \"rgb_geometric_refinement_enabled\": " << (options.rgbGeometricRefinement ? "true" : "false") << ",\n"
              << "  \"rgb_geometric_windows\": " << rgbStats.rgbGeometryWindows << ",\n"
              << "  \"rgb_geometric_accepted_windows\": " << rgbStats.rgbGeometryAccepted << ",\n"
              << "  \"rgb_geometric_changed_cameras\": " << rgbStats.rgbGeometryCameras << ",\n"
              << "  \"rgb_photometric_windows\": " << rgbStats.rgbRefinementWindows << ",\n"
              << "  \"rgb_photometric_accepted_windows\": " << rgbStats.rgbRefinementAccepted << ",\n"
              << "  \"rgb_photometric_changed_cameras\": " << rgbStats.rgbRefinedCameras << ",\n"
              << "  \"rgb_intermediate_geometry_skipped\": " << (skipIntermediateRgbGeometry ? "true" : "false") << ",\n"
              << "  \"rgb_map_reprojection_candidates\": " << rgbStats.mapReprojectionCandidates << ",\n"
              << "  \"rgb_map_reprojection_unseen\": " << rgbStats.mapReprojectionUnseen << ",\n"
              << "  \"rgb_map_occluded_projections\": " << rgbStats.mapReprojectionOccludedTests << ",\n"
              << "  \"rgb_coverage_selection_enabled\": " << (!options.rgbDirectColor && options.rgbCoverageSelection ? "true" : "false") << ",\n"
              << "  \"rgb_valid_camera_candidates\": " << rgbStats.rgbValidCameras << ",\n"
              << "  \"rgb_selected_camera_candidates\": " << rgbStats.rgbSelectedCameras << ",\n"
              << "  \"rgb_additional_camera_candidates\": " << rgbStats.rgbAddedCameras << ",\n"
              << "  \"rgb_images_available\": " << dataset.rgb().size() << ",\n"
              << "  \"rgb_images_used\": " << rgbUsage.size() << ",\n"
              << "  \"rgb_images_contributing_final_map\": " << rgbStats.sourceImagePoints.size() << ",\n"
              << "  \"rgb_photo_copies_enabled\": " << (options.exportRgbKeyframes ? "true" : "false") << ",\n"
              << "  \"rgb_keyframes_enabled\": " << (options.rgbKeyframes && useFastLio ? "true" : "false") << ",\n"
              << "  \"rgb_best_color_enabled\": " << (options.rgbBestColor ? "true" : "false") << ",\n"
              << "  \"rgb_surface_fusion_enabled\": " << (rgbStats.surfaceApplied ? "true" : "false") << ",\n"
              << "  \"rgb_geometry_source\": \"" << (skipIntermediateRgbGeometry ? "finalized_lidar" : "per_scan_rgb") << "\",\n"
              << "  \"rgb_geometry_surface_fusion_enabled\": "
              << ((skipIntermediateRgbGeometry ? lidarStats.surfaceApplied : rgbStats.surfaceApplied) ? "true" : "false") << ",\n"
              << "  \"rgb_surface_corrected\": " << rgbStats.surface.corrected << ",\n"
              << "  \"rgb_surface_rejected\": " << rgbStats.surface.rejected << ",\n"
              << "  \"rgb_surface_unchanged\": " << rgbStats.surface.unchanged << ",\n"
              << "  \"rgb_surface_mean_displacement_m\": "
              << (rgbStats.surface.corrected ? rgbStats.surface.displacementSum /
                  static_cast<double>(rgbStats.surface.corrected) : 0.0) << ",\n"
              << "  \"rgb_surface_max_displacement_m\": " << rgbStats.surface.maxDisplacement << ",\n"
              << "  \"rgb_points_after_surface\": " << rgbStats.afterSurface << ",\n"
              << "  \"max_rgb_pairing_s\": " << options.maxRgbPairingSec << ",\n"
              << "  \"imu_time_offset_s\": " << calibration.imuTimeOffsetSec << ",\n"
              << "  \"imu_applied_timestamp_correction_s\": "
              << static_cast<double>(dataset.imuClockOffsetNs()) * 1e-9 << ",\n"
              << "  \"rgb_pairing_outliers_over_0_30s\": " << rgbPairingOutliers << ",\n"
              << "  \"blurred_rgb_scans_skipped\": " << blurredImagesSkipped << ",\n"
              << "  \"min_image_sharpness\": " << options.minImageSharpness << ",\n"
              << "  \"local_map_frames\": " << options.localMapFrames << ",\n"
              << "  \"pose_graph_keyframe_stride\": " << effectiveKeyframeStride << ",\n"
              << "  \"pose_graph_keyframes\": " << poseGraphKeyframeCount << ",\n"
              << "  \"imu_static_initialization_valid\": "
              << (calibration.imuInitialization.valid ? "true" : "false") << ",\n"
              << "  \"imu_static_initialization_duration_s\": "
              << calibration.imuInitialization.durationSec << ",\n"
              << "  \"imu_static_initialization_samples\": "
              << calibration.imuInitialization.sampleCount << ",\n"
              << "  \"imu_applied_gyro_bias_rad_s\": [" << appliedGyroBias.x() << ", "
              << appliedGyroBias.y() << ", " << appliedGyroBias.z() << "],\n"
              << "  \"imu_static_gyro_std_norm_rad_s\": "
              << calibration.imuInitialization.gyroStdNorm << ",\n"
              << "  \"imu_static_accel_norm_std_m_s2\": "
              << calibration.imuInitialization.accelNormStd << ",\n"
              << "  \"eskf_gyro_bias_rad_s\": [" << eskf.gyroBias().x() << ", "
              << eskf.gyroBias().y() << ", " << eskf.gyroBias().z() << "],\n"
              << "  \"eskf_accel_bias_m_s2\": [" << eskf.accelBias().x() << ", "
              << eskf.accelBias().y() << ", " << eskf.accelBias().z() << "],\n"
              << "  \"eskf_accel_scale_to_m_s2\": " << eskf.accelScale() << ",\n"
              << "  \"eskf_gravity_m_s2\": [" << eskf.gravity().x() << ", "
              << eskf.gravity().y() << ", " << eskf.gravity().z() << "],\n"
              << "  \"preview_enabled\": " << (options.preview ? "true" : "false") << ",\n"
              << "  \"preview_dir\": \"" << options.previewDir.generic_string() << "\",\n"
              << "  \"preview_interval\": " << options.previewInterval << ",\n"
              << "  \"preview_voxel_m\": " << options.previewVoxel << ",\n"
              << "  \"preview_max_points\": " << options.previewMaxPoints << ",\n"
              << "  \"quality_graph\": \"registration_quality.svg\",\n"
              << "  \"point_retention_graph\": \"point_retention.svg\",\n"
              << "  \"isolation_radius_m\": " << options.isolationRadius << ",\n"
              << "  \"isolation_min_neighbors\": " << options.isolationMinNeighbors << ",\n"
              << "  \"lidar_isolation_radius_m\": " << options.lidarIsolationRadius << ",\n"
              << "  \"lidar_isolation_min_neighbors\": " << options.lidarIsolationMinNeighbors << ",\n"
              << "  \"lidar_color_mode\": \"" << options.lidarColorMode << "\",\n"
              << "  \"intensity_palette\": \"" << (options.intensityGray?"gray":"bgyr") << "\",\n"
              << "  \"intensity_auto_range\": " << (options.intensityAuto?"true":"false") << ",\n"
              << "  \"intensity_display_min\": " << lidarStats.intensityRange.low << ",\n"
              << "  \"intensity_display_max\": " << lidarStats.intensityRange.high << ",\n"
              << "  \"intensity_valid_points\": " << lidarStats.intensityRange.valid << ",\n"
              << "  \"spatial_bundle_enabled\": " << (options.spatialBundle?"true":"false") << ",\n"
              << "  \"spatial_bundle_accepted\": " << (spatialReport.accepted?"true":"false") << ",\n"
              << "  \"lidar_color_near\": " << options.lidarColorNear << ",\n"
              << "  \"lidar_color_far\": " << options.lidarColorFar << ",\n"
              << "  \"export_normals\": " << (options.exportNormals ? "true" : "false") << ",\n"
              << "  \"normal_radius_m\": " << options.normalRadius << ",\n"
              << "  \"isolation_applied\": "
              << ((lidarStats.isolationApplied || rgbStats.isolationApplied) ? "true" : "false") << ",\n"
              << "  \"denoise_applied\": "
              << ((lidarStats.denoiseApplied || rgbStats.denoiseApplied) ? "true" : "false") << ",\n"
              << "  \"denoise_tile_size_m\": " << options.denoiseTileSize << ",\n"
              << "  \"denoise_halo_m\": " << options.denoiseHalo << ",\n"
              << "  \"denoise_mean_k\": " << options.denoiseMeanK << ",\n"
              << "  \"denoise_std\": " << options.denoiseStd << ",\n"
              << "  \"lidar_denoise_mean_k\": " << options.lidarDenoiseMeanK << ",\n"
              << "  \"lidar_denoise_std\": " << options.lidarDenoiseStd << ",\n"
              << "  \"denoise_mode\": \"bounded_memory_spatial_streaming\"\n}\n";
        statsFile.commit();
        if (options.exportRgbKeyframes) {
            exportContributingRgbImages(options.output.parent_path(), dataset.rgb(), rgbStats);
        }
        lidarFusion.cleanup();
        rgbFusion.cleanup();
        fs::remove_all(scratch);
        if (!options.lidarOnly) std::cout << "wrote " << options.output << "\n";
        std::cout << "wrote " << lidarOutput << "\n"
                  << "colored points=" << totalColored << '\n';
        return 0;
    } catch (const std::exception& error) {
        if (activePreview) writePreviewErrorArtifact(activePreviewDir, error.what());
        if (!activeScratch.empty() && !preserveScratchOnError) {
            std::error_code cleanupError;
            fs::remove_all(activeScratch, cleanupError);
            if (cleanupError) {
                std::cerr << "warning: failed to clean fusion scratch: "
                          << cleanupError.message() << '\n';
            }
        } else if (preserveScratchOnError && !activeScratch.empty()) {
            std::cerr << "fusion scratch preserved for retry: " << activeScratch << '\n';
        }
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
