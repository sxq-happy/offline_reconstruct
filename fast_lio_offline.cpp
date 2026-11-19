#include "fast_lio_offline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include "_deps/gtsam_points/thirdparty/nanoflann/include/nanoflann.hpp"

namespace offline_lio {
namespace {

using Matrix18 = Eigen::Matrix<double, 18, 18>;
using Vector18 = Eigen::Matrix<double, 18, 1>;

Eigen::Matrix3d skew(const Eigen::Vector3d& value) {
    Eigen::Matrix3d result;
    result << 0.0, -value.z(), value.y(), value.z(), 0.0, -value.x(),
              -value.y(), value.x(), 0.0;
    return result;
}

Eigen::Matrix3d expSo3(const Eigen::Vector3d& value) {
    const double angle = value.norm();
    if (angle < 1e-10) return Eigen::Matrix3d::Identity() + skew(value);
    return Eigen::AngleAxisd(angle, value / angle).toRotationMatrix();
}

Eigen::Vector3d logSo3(const Eigen::Matrix3d& rotation) {
    Eigen::AngleAxisd angle_axis(rotation);
    if (!std::isfinite(angle_axis.angle()) || !angle_axis.axis().allFinite()) {
        return Eigen::Vector3d::Zero();
    }
    return angle_axis.angle() * angle_axis.axis();
}

Eigen::Matrix3d inverseRightJacobian(const Eigen::Vector3d& value) {
    const double theta2 = value.squaredNorm();
    const Eigen::Matrix3d omega = skew(value);
    const double coefficient = theta2 < 1e-8
        ? 1.0/12.0 + theta2/720.0
        : (1.0 - .5*std::sqrt(theta2)/std::tan(.5*std::sqrt(theta2)))/theta2;
    return Eigen::Matrix3d::Identity() + .5*omega + coefficient*omega*omega;
}

struct VoxelKey {
    std::int64_t x{};
    std::int64_t y{};
    std::int64_t z{};
    bool operator==(const VoxelKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct VoxelHash {
    std::size_t operator()(const VoxelKey& value) const noexcept {
        std::uint64_t h = static_cast<std::uint64_t>(value.x) * 0x9e3779b185ebca87ULL;
        h ^= static_cast<std::uint64_t>(value.y) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<std::uint64_t>(value.z) + 0xc2b2ae3d27d4eb4fULL + (h << 6) + (h >> 2);
        return static_cast<std::size_t>(h);
    }
};

VoxelKey voxelKey(const Eigen::Vector3d& point, double size) {
    return {static_cast<std::int64_t>(std::floor(point.x() / size)),
            static_cast<std::int64_t>(std::floor(point.y() / size)),
            static_cast<std::int64_t>(std::floor(point.z() / size))};
}

struct State {
    Eigen::Matrix3d rotation{Eigen::Matrix3d::Identity()};
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    Eigen::Vector3d velocity{Eigen::Vector3d::Zero()};
    Eigen::Vector3d gyro_bias{Eigen::Vector3d::Zero()};
    Eigen::Vector3d accel_bias{Eigen::Vector3d::Zero()};
    Eigen::Vector3d gravity{0.0, 0.0, -9.80665};
    Matrix18 covariance{Matrix18::Identity()};
};

Vector18 stateDifference(const State& value, const State& reference) {
    Vector18 result = Vector18::Zero();
    result.segment<3>(0) = logSo3(reference.rotation.transpose() * value.rotation);
    result.segment<3>(3) = value.position - reference.position;
    result.segment<3>(6) = value.velocity - reference.velocity;
    result.segment<3>(9) = value.gyro_bias - reference.gyro_bias;
    result.segment<3>(12) = value.accel_bias - reference.accel_bias;
    result.segment<3>(15) = value.gravity - reference.gravity;
    return result;
}

void applyError(State& state, const Vector18& delta) {
    Eigen::Vector3d rotation = delta.segment<3>(0);
    const double angle = rotation.norm();
    if (angle > 0.15) rotation *= 0.15 / angle;
    state.rotation = state.rotation * expSo3(rotation);
    state.position += delta.segment<3>(3);
    state.velocity += delta.segment<3>(6);
    state.gyro_bias += delta.segment<3>(9);
    state.accel_bias += delta.segment<3>(12);
    state.gravity += delta.segment<3>(15);
    if (state.gyro_bias.norm() > 0.5) state.gyro_bias *= 0.5 / state.gyro_bias.norm();
    if (state.accel_bias.norm() > 3.0) state.accel_bias *= 3.0 / state.accel_bias.norm();
    const double gravity_norm = state.gravity.norm();
    if (gravity_norm > 7.0 && gravity_norm < 13.0) state.gravity *= 9.80665 / gravity_norm;
}

Eigen::Matrix4d lidarPose(const State& state, const Config& config) {
    Eigen::Matrix4d result = Eigen::Matrix4d::Identity();
    result.block<3, 3>(0, 0) = state.rotation * config.lidar_to_imu_rotation;
    result.block<3, 1>(0, 3) = state.position +
        state.rotation * config.lidar_to_imu_translation;
    return result;
}

struct Plane {
    Eigen::Vector3d center{Eigen::Vector3d::Zero()};
    Eigen::Vector3d normal{Eigen::Vector3d::UnitZ()};
    double variance{};
    double radius{};
    Eigen::Vector3d tangent_u{Eigen::Vector3d::UnitX()};
    Eigen::Vector3d tangent_v{Eigen::Vector3d::UnitY()};
    double variance_u{}, variance_v{};
    std::uint32_t samples{};
};

class PlaneMap {
    struct SampleCloud {
        std::vector<Eigen::Vector3d> points;
        std::size_t kdtree_get_point_count() const { return points.size(); }
        double kdtree_get_pt(std::size_t i, std::size_t d) const { return points[i][d]; }
        template<class BBOX> bool kdtree_get_bbox(BBOX&) const { return false; }
    };
    using SampleTree = nanoflann::KDTreeSingleIndexAdaptor<
        nanoflann::L2_Simple_Adaptor<double, SampleCloud>, SampleCloud, 3>;
public:
    PlaneMap(double voxel_size, double threshold, double half_extent, double slide_distance,
             bool bounded_association = false, int nearest_samples = 0)
        : voxel_size_(voxel_size), threshold_(threshold), half_extent_(half_extent),
          slide_distance_(slide_distance), bounded_association_(bounded_association),
          nearest_samples_(nearest_samples) {}

    std::size_t size() const { return cells_.size(); }

    std::size_t validPlaneCount() {
        // The trial map validates actual local planes at query time. This is
        // only a bootstrap support check, never a reported plane count.
        if (nearest_samples_ > 0) return sample_cloud_.points.size()/20;
        std::size_t count = 0;
        Plane plane;
        for (auto& item : cells_) {
            count += countPlanes(item.second);
        }
        return count;
    }

    void clear() {
        sample_tree_.reset();sample_cloud_.points.clear();sample_cells_.clear();
        cells_.clear();
        cells_.rehash(0);
        slide_center_.setZero();
    }

    void update(const std::vector<Eigen::Vector3d>& points) {
        if (nearest_samples_ > 0) {
            for(const auto& p:points) {
                if(!p.allFinite())continue;
                const auto key=voxelKey(p,.05);
                const Eigen::Vector3d center((key.x+.5)*.05,(key.y+.5)*.05,(key.z+.5)*.05);
                auto found=sample_cells_.find(key);
                if(found==sample_cells_.end())sample_cells_.emplace(key,p);
                else if((p-center).squaredNorm()<(found->second-center).squaredNorm())found->second=p;
            }
            rebuildSamples();return;
        }
        for (const auto& point : points) {
            if (!point.allFinite()) continue;
            const auto key = voxelKey(point, voxel_size_);
            auto& cell = cells_[key];
            const Eigen::Vector3d origin(key.x * voxel_size_, key.y * voxel_size_, key.z * voxel_size_);
            insert(cell, point, origin, voxel_size_, 0);
        }
    }

    bool nearestPlane(const Eigen::Vector3d& point, Plane& output, double& residual,
                      double maximum_distance = 0.0) {
        if(nearest_samples_>0) return samplePlane(point,output,residual,maximum_distance);
        const VoxelKey base = voxelKey(point, voxel_size_);
        bool found = false;
        double best = std::numeric_limits<double>::infinity();
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    const VoxelKey key{base.x + dx, base.y + dy, base.z + dz};
                    auto it = cells_.find(key);
                    if (it == cells_.end()) continue;
                    const double gate = maximum_distance > 0.0
                                            ? maximum_distance
                                            : std::max(0.12, voxel_size_ * 0.35);
                    if (search(it->second, point, voxel_size_, gate, best, output, residual)) found = true;
                }
            }
        }
        return found;
    }

    void slide(const Eigen::Vector3d& position) {
        if ((position - slide_center_).norm() < slide_distance_) return;
        slide_center_ = position;
        if(nearest_samples_>0) {
            bool changed=false;
            for(auto it=sample_cells_.begin();it!=sample_cells_.end();) {
                if((it->second-position).cwiseAbs().maxCoeff()>half_extent_) {
                    it=sample_cells_.erase(it);changed=true;
                } else ++it;
            }
            if(changed)rebuildSamples();return;
        }
        for (auto it = cells_.begin(); it != cells_.end();) {
            const Eigen::Vector3d center((static_cast<double>(it->first.x) + 0.5) * voxel_size_,
                                         (static_cast<double>(it->first.y) + 0.5) * voxel_size_,
                                         (static_cast<double>(it->first.z) + 0.5) * voxel_size_);
            if ((center.array() - position.array()).abs().maxCoeff() > half_extent_) {
                it = cells_.erase(it);
            } else {
                ++it;
            }
        }
    }

private:
    void rebuildSamples() {
        sample_tree_.reset();sample_cloud_.points.clear();sample_cloud_.points.reserve(sample_cells_.size());
        for(const auto& item:sample_cells_)sample_cloud_.points.push_back(item.second);
        sample_tree_=std::make_unique<SampleTree>(3,sample_cloud_,nanoflann::KDTreeSingleIndexAdaptorParams(16));
        sample_tree_->buildIndex();
    }
    bool samplePlane(const Eigen::Vector3d& point,Plane& output,double& residual,double gate) const {
        const auto count=std::size_t(std::clamp(nearest_samples_,5,20));
        if(!sample_tree_ || sample_cloud_.points.size()<count)return false;
        std::array<std::size_t,20> indices{};std::array<double,20> distance{};
        if(sample_tree_->knnSearch(point.data(),count,indices.data(),distance.data())!=count || distance[count-1]>.35*.35)return false;
        Eigen::Vector3d mean=Eigen::Vector3d::Zero();
        for(std::size_t i=0;i<count;++i)mean+=sample_cloud_.points[indices[i]];
        mean/=double(count);Eigen::Matrix3d covariance=Eigen::Matrix3d::Zero();
        for(std::size_t i=0;i<count;++i) {
            const auto d=(sample_cloud_.points[indices[i]]-mean).eval();covariance.noalias()+=d*d.transpose();
        }
        covariance/=double(count);Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(covariance);
        if(eig.info()!=Eigen::Success || !eig.eigenvalues().allFinite())return false;
        const auto ev=eig.eigenvalues();
        if(ev[1]<.000025 || ev[1]<.02*ev[2] || ev[0]>.06*ev[1])return false;
        const Eigen::Vector3d normal=eig.eigenvectors().col(0);
        for(std::size_t i=0;i<count;++i)
            if(std::abs(normal.dot(sample_cloud_.points[indices[i]]-mean))>.03)return false;
        residual=normal.dot(point-mean);
        if(std::abs(residual)>(gate>0?gate:.12))return false;
        output.center=mean;output.normal=normal;output.variance=std::max(ev[0],1e-6);
        output.samples=std::uint32_t(count);return true;
    }
    struct Cell {
        std::uint32_t count{};
        Eigen::Vector3d mean{Eigen::Vector3d::Zero()};
        Eigen::Matrix3d m2{Eigen::Matrix3d::Zero()};
        bool dirty{true};
        bool valid{};
        Plane plane;
        std::vector<Eigen::Vector3d> samples;
        std::array<std::unique_ptr<Cell>, 8> children;
        bool divided{};
    };

    // Split unresolved geometry instead of replacing two faces by one diagonal
    // plane. Keep only bounded leaf samples, and freeze mature planar leaves.
    void insert(Cell& cell, const Eigen::Vector3d& point,
                const Eigen::Vector3d& origin, double size, int depth) {
        if (cell.divided) {
            const double half = size * .5;
            const Eigen::Vector3d middle = origin + Eigen::Vector3d::Constant(half);
            const int index = (point.x() >= middle.x() ? 1 : 0) |
                              (point.y() >= middle.y() ? 2 : 0) |
                              (point.z() >= middle.z() ? 4 : 0);
            if (!cell.children[index]) cell.children[index] = std::make_unique<Cell>();
            const Eigen::Vector3d offset(index & 1 ? half : 0, index & 2 ? half : 0,
                                         index & 4 ? half : 0);
            insert(*cell.children[index], point, origin + offset, half, depth + 1);
            return;
        }
        if (cell.count >= 200) return;
        ++cell.count;
        const Eigen::Vector3d delta = point - cell.mean;
        cell.mean += delta / static_cast<double>(cell.count);
        cell.m2.noalias() += delta * (point - cell.mean).transpose();
        cell.dirty = true;
        cell.samples.push_back(point);
        Plane plane;
        if (depth < 2 && cell.count >= 32 && !makePlane(cell, plane)) {
            auto samples = std::move(cell.samples);
            cell.divided = true;
            for (const auto& sample : samples) insert(cell, sample, origin, size, depth);
        } else if (cell.count == 200) {
            cell.samples.clear();cell.samples.shrink_to_fit();
        }
    }

    std::size_t countPlanes(Cell& cell) {
        if (cell.divided) {
            std::size_t count = 0;
            for (auto& child : cell.children) if (child) count += countPlanes(*child);
            return count;
        }
        Plane plane;
        return makePlane(cell, plane) ? 1 : 0;
    }

    bool search(Cell& cell, const Eigen::Vector3d& point, double size, double gate,
                double& best, Plane& output, double& residual) {
        if (cell.divided) {
            bool found = false;
            for (auto& child : cell.children)
                if (child && search(*child, point, size * .5, gate, best, output, residual)) found = true;
            return found;
        }
        Plane candidate;
        if (!makePlane(cell, candidate)) return false;
        const Eigen::Vector3d difference = point - candidate.center;
        const double distance = candidate.normal.dot(difference);
        const double tangent2 = std::max(0.0, difference.squaredNorm() - distance * distance);
        const double support = std::max(size * .75, 2.5 * candidate.radius);
        if (tangent2 > support * support || std::abs(distance) > gate) return false;
        double score = std::abs(distance);
        if (bounded_association_) {
            const double u=candidate.tangent_u.dot(difference);
            const double v=candidate.tangent_v.dot(difference);
            // A plane is a finite observed patch, not an infinite sheet.
            // Reject extrapolation past its poorly observed narrow axis.
            const double extent_u=2.5*std::sqrt(candidate.variance_u)+.025;
            const double extent_v=2.5*std::sqrt(candidate.variance_v)+.025;
            if(std::abs(u)>extent_u || std::abs(v)>extent_v)return false;
            score=distance*distance+.02*tangent2;
        }
        if(score>=best)return false;
        best = score;output = candidate;residual = distance;
        return true;
    }

    bool makePlane(Cell& cell, Plane& output) {
        if (!cell.dirty) {
            if (cell.valid) output = cell.plane;
            return cell.valid;
        }
        cell.dirty = false;
        cell.valid = false;
        if (cell.count < 8) return false;
        Eigen::Matrix3d covariance = cell.m2 / static_cast<double>(cell.count - 1);
        covariance = 0.5 * (covariance + covariance.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
        if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite()) return false;
        const auto values = solver.eigenvalues();
        const double largest = std::max(values.z(), 1e-9);
        // The middle eigenvalue distinguishes a sheet from a line and from
        // a long crease; smallest/largest alone accepts both degeneracies.
        if (values.y() < 1e-6 || values.y() < .01 * largest ||
            values.x() > threshold_ || values.x() > .08 * values.y()) return false;
        cell.plane.center = cell.mean;
        cell.plane.normal = solver.eigenvectors().col(0).normalized();
        cell.plane.variance = std::max(values.x(), 1e-6);
        cell.plane.radius = std::sqrt(largest);
        cell.plane.tangent_u=solver.eigenvectors().col(1);
        cell.plane.tangent_v=solver.eigenvectors().col(2);
        cell.plane.variance_u=values.y();cell.plane.variance_v=values.z();
        cell.plane.samples = cell.count;
        cell.valid = cell.plane.normal.allFinite();
        if (cell.valid) output = cell.plane;
        return cell.valid;
    }

    double voxel_size_;
    double threshold_;
    double half_extent_;
    double slide_distance_;
    bool bounded_association_{};
    int nearest_samples_{};
    SampleCloud sample_cloud_;
    std::unique_ptr<SampleTree> sample_tree_;
    std::unordered_map<VoxelKey,Eigen::Vector3d,VoxelHash> sample_cells_;
    Eigen::Vector3d slide_center_{Eigen::Vector3d::Zero()};
    std::unordered_map<VoxelKey, Cell, VoxelHash> cells_;
};

std::vector<Eigen::Vector3d> voxelDownsample(const std::vector<Eigen::Vector3f>& points,
                                              double voxel) {
    struct Sum { Eigen::Vector3d value{Eigen::Vector3d::Zero()}; double distance{std::numeric_limits<double>::infinity()}; };
    std::unordered_map<VoxelKey, Sum, VoxelHash> cells;
    cells.reserve(points.size() / 2 + 1);
    for (const auto& value : points) {
        const Eigen::Vector3d point = value.cast<double>();
        if (!point.allFinite()) continue;
        const auto key = voxelKey(point, voxel);
        auto& cell = cells[key];
        const Eigen::Vector3d center((key.x + .5) * voxel, (key.y + .5) * voxel, (key.z + .5) * voxel);
        const double distance = (point - center).squaredNorm();
        // A real return nearest the grid centre preserves corners. Averaging
        // samples on different faces invents a point between the faces.
        if (distance < cell.distance) {cell.value = point;cell.distance = distance;}
    }
    std::vector<Eigen::Vector3d> result;
    result.reserve(cells.size());
    for (const auto& item : cells) {
        result.push_back(item.second.value);
    }
    return result;
}

MotionKnot interpolateKnot(const std::vector<MotionKnot>& knots, std::int64_t stamp) {
    if (knots.empty()) return {};
    if (stamp <= knots.front().stamp_ns) return knots.front();
    if (stamp >= knots.back().stamp_ns) return knots.back();
    const auto it = std::lower_bound(knots.begin(), knots.end(), stamp,
        [](const MotionKnot& knot, std::int64_t value) { return knot.stamp_ns < value; });
    const auto& right = *it;
    const auto& left = *(it - 1);
    const double alpha = static_cast<double>(stamp - left.stamp_ns) /
                         static_cast<double>(right.stamp_ns - left.stamp_ns);
    MotionKnot result;
    result.stamp_ns = stamp;
    Eigen::Quaterniond qa(left.world_from_imu_rotation);
    Eigen::Quaterniond qb(right.world_from_imu_rotation);
    result.world_from_imu_rotation = qa.slerp(alpha, qb).normalized().toRotationMatrix();
    result.world_from_imu_translation = (1.0 - alpha) * left.world_from_imu_translation +
                                         alpha * right.world_from_imu_translation;
    return result;
}


// Trial corrections are transactional: neither the state nor its uncertainty
// is published until associations are checked at the final corrected pose.
bool updateStateFromPlanes(State& state, const std::vector<Eigen::Vector3d>& points,
                           PlaneMap& target_map, const Config& config,
                           double correspondence_gate, double minimum_fitness,
                           double maximum_rmse, double& fitness, double& rmse,
                           std::size_t& effective) {
    fitness = 0.0; rmse = std::numeric_limits<double>::infinity(); effective = 0;
    const State propagated = state;
    State candidate = propagated;
    const Eigen::LDLT<Matrix18> prior_solver(propagated.covariance);
    if (prior_solver.info() != Eigen::Success || !prior_solver.isPositive()) return false;
    const Matrix18 prior_inverse = prior_solver.solve(Matrix18::Identity());
    if (!prior_inverse.allFinite() || config.max_iterations <= 0) return false;
    const std::size_t required = std::max<std::size_t>(50, points.size() / 20);
    const auto gateAt = [&](int iteration) {
        return correspondence_gate > 0.0 ? correspondence_gate
            : (iteration < 2 ? std::max(0.12, config.voxel_size * 0.35)
                             : std::max(0.07, config.voxel_size * 0.20));
    };
    const auto evaluate = [&](double gate, Matrix18& information, Vector18& gradient) {
        const Vector18 difference = stateDifference(candidate, propagated);
        Matrix18 prior_jacobian = Matrix18::Identity();
        if (config.manifold_prior)
            prior_jacobian.block<3,3>(0,0) = inverseRightJacobian(difference.segment<3>(0));
        information = prior_jacobian.transpose() * prior_inverse * prior_jacobian;
        gradient = prior_jacobian.transpose() * prior_inverse * difference;
        effective = 0; double squared_error = 0.0;
        for (const auto& lidar_point : points) {
            if (!lidar_point.allFinite()) continue;
            const Eigen::Vector3d imu_point = config.lidar_to_imu_rotation * lidar_point +
                                               config.lidar_to_imu_translation;
            const Eigen::Vector3d world = candidate.rotation * imu_point + candidate.position;
            Plane plane; double residual = 0.0;
            if (!target_map.nearestPlane(world, plane, residual, gate)) continue;
            Eigen::Matrix<double, 1, 18> J = Eigen::Matrix<double, 1, 18>::Zero();
            J.block<1, 3>(0, 0) = -plane.normal.transpose() * candidate.rotation * skew(imu_point);
            J.block<1, 3>(0, 3) = plane.normal.transpose();
            const double absolute = std::abs(residual);
            const double robust = absolute <= 0.03 ? 1.0 : 0.03 / std::max(absolute, 1e-9);
            double variance = std::max(0.0025, plane.variance + 0.001);
            if(config.probabilistic_measurements) {
                const double range2=lidar_point.squaredNorm();
                const Eigen::Vector3d ray=candidate.rotation*config.lidar_to_imu_rotation*
                    lidar_point/std::sqrt(std::max(range2,1e-12));
                const double incidence2=std::pow(plane.normal.dot(ray),2);
                const double radial=config.range_sigma*config.range_sigma;
                const double angular=config.angle_sigma_rad*config.angle_sigma_rad*range2;
                // Do not treat a well-sampled map's surface thickness as an
                // independent 5 cm sensor error for every new observation.
                // Bound plane confidence because neighbouring returns share
                // pose error and therefore are not independent samples.
                const double planeVariance=plane.variance/std::min(20.0,double(plane.samples));
                variance=std::max(.000025,radial*incidence2+angular*(1-incidence2)+planeVariance);
            }
            const double weight = robust / variance;
            information.noalias() += weight * J.transpose() * J;
            gradient.noalias() += weight * J.transpose() * residual;
            squared_error += residual * residual; ++effective;
        }
        fitness = static_cast<double>(effective) / std::max<std::size_t>(1, points.size());
        rmse = effective ? std::sqrt(squared_error / effective)
                         : std::numeric_limits<double>::infinity();
    };
    Matrix18 information; Vector18 gradient;
    int last_iteration = 0;
    for (int iteration = 0; iteration < config.max_iterations; ++iteration) {
        last_iteration = iteration;
        evaluate(gateAt(iteration), information, gradient);
        if (effective < required || !information.allFinite() || !gradient.allFinite()) return false;
        const Eigen::LDLT<Matrix18> solver(information);
        if (solver.info() != Eigen::Success || !solver.isPositive()) return false;
        Vector18 step = solver.solve(-gradient);
        if (!step.allFinite()) return false;
        const double translation_norm = step.segment<3>(3).norm();
        if (translation_norm > 0.35) step.segment<3>(3) *= 0.35 / translation_norm;
        applyError(candidate, step);
        if (!candidate.position.allFinite() || !candidate.rotation.allFinite() ||
            !candidate.velocity.allFinite() || !candidate.gyro_bias.allFinite() ||
            !candidate.accel_bias.allFinite() || !candidate.gravity.allFinite()) return false;
        if (step.segment<3>(0).norm() < 2e-5 && step.segment<3>(3).norm() < 5e-5) break;
    }
    evaluate(gateAt(last_iteration), information, gradient);
    if (effective < required || !std::isfinite(fitness) || !std::isfinite(rmse) ||
        fitness < minimum_fitness || rmse > maximum_rmse || !information.allFinite()) return false;
    const Eigen::LDLT<Matrix18> final_solver(information);
    if (final_solver.info() != Eigen::Success || !final_solver.isPositive()) return false;
    candidate.covariance = final_solver.solve(Matrix18::Identity());
    candidate.covariance = 0.5 * (candidate.covariance + candidate.covariance.transpose()).eval();
    if (!candidate.covariance.allFinite()) return false;
    state = candidate;
    return true;
}

}  // namespace

class FastLioOffline::Impl {
public:
    Impl(std::vector<ImuSample> imu, Config config)
        : imu_(std::move(imu)), config_(std::move(config)),
          map_(config_.voxel_size, config_.plane_threshold,
               config_.map_half_extent, config_.map_slide_distance, config_.bounded_plane_association,
               config_.nearest_plane_samples),
          global_map_(std::max(0.8, config_.voxel_size * 2.0),
                      std::max(0.01, config_.plane_threshold * 4.0),
                      1.0e9, 1.0e9, config_.bounded_plane_association,config_.nearest_plane_samples) {
        if (imu_.size() < 2) throw std::runtime_error("FAST-LIO requires at least two IMU samples");
        std::sort(imu_.begin(), imu_.end(),
                  [](const ImuSample& a, const ImuSample& b) { return a.stamp_ns < b.stamp_ns; });
        if (config_.stationary_begin_ns <= 0 || config_.stationary_end_ns <= config_.stationary_begin_ns) {
            config_.stationary_begin_ns = config_.stationary_end_ns = 0;
        }
        state_.gyro_bias = config_.initial_gyro_bias;
        // initial_accel_mean is already normalized to m/s^2 by the capture
        // initialization. accel_scale is applied only to subsequent raw IMU
        // samples during propagation.
        const Eigen::Vector3d acceleration = config_.initial_accel_mean;
        if (acceleration.norm() > 1.0) state_.gravity = -acceleration.normalized() * 9.80665;
        state_.covariance.setIdentity();
        state_.covariance.block<3, 3>(0, 0) *= 1e-3;
        state_.covariance.block<3, 3>(3, 3) *= 1e-2;
        state_.covariance.block<3, 3>(6, 6) *= 1e-1;
        state_.covariance.block<3, 3>(9, 9) *= 1e-5;
        state_.covariance.block<3, 3>(12, 12) *= 1e-3;
        state_.covariance.block<3, 3>(15, 15) *= 1e-4;
    }

    const Config& config() const { return config_; }

    ImuSample sampleAt(std::int64_t stamp) const {
        if (stamp <= imu_.front().stamp_ns) return imu_.front();
        if (stamp >= imu_.back().stamp_ns) return imu_.back();
        const auto it = std::lower_bound(imu_.begin(), imu_.end(), stamp,
            [](const ImuSample& sample, std::int64_t value) { return sample.stamp_ns < value; });
        const auto& right = *it;
        const auto& left = *(it - 1);
        const double alpha = static_cast<double>(stamp - left.stamp_ns) /
                             static_cast<double>(right.stamp_ns - left.stamp_ns);
        ImuSample result;
        result.stamp_ns = stamp;
        result.gyro = (1.0 - alpha) * left.gyro + alpha * right.gyro;
        result.accel = (1.0 - alpha) * left.accel + alpha * right.accel;
        return result;
    }

    void propagate(const ImuSample& a, const ImuSample& b) {
        const double dt = static_cast<double>(b.stamp_ns - a.stamp_ns) * 1e-9;
        if (!(dt > 0.0) || dt > 0.1) return;
        const Eigen::Vector3d omega = 0.5 * (a.gyro + b.gyro) - state_.gyro_bias;
        const Eigen::Vector3d specific_force =
            config_.accel_scale * 0.5 * (a.accel + b.accel) - state_.accel_bias;
        const Eigen::Matrix3d rotation_mid = state_.rotation * expSo3(0.5 * omega * dt);
        const Eigen::Vector3d acceleration = rotation_mid * specific_force + state_.gravity;
        state_.position += state_.velocity * dt + 0.5 * acceleration * dt * dt;
        state_.velocity += acceleration * dt;
        state_.rotation = state_.rotation * expSo3(omega * dt);

        Matrix18 F = Matrix18::Identity();
        F.block<3, 3>(0, 0) = config_.sample_noise_covariance
            ? expSo3(-omega * dt) : (Eigen::Matrix3d::Identity() - skew(omega) * dt).eval();
        F.block<3, 3>(0, 9) = -Eigen::Matrix3d::Identity() * dt;
        F.block<3, 3>(3, 6) = Eigen::Matrix3d::Identity() * dt;
        F.block<3, 3>(3, 0) = -0.5 * rotation_mid * skew(specific_force) * dt * dt;
        F.block<3, 3>(3, 12) = -0.5 * rotation_mid * dt * dt;
        F.block<3, 3>(3, 15) = 0.5 * Eigen::Matrix3d::Identity() * dt * dt;
        F.block<3, 3>(6, 0) = -rotation_mid * skew(specific_force) * dt;
        F.block<3, 3>(6, 12) = -rotation_mid * dt;
        F.block<3, 3>(6, 15) = Eigen::Matrix3d::Identity() * dt;
        Matrix18 Q = Matrix18::Zero();
        Q.block<3, 3>(0, 0).diagonal().setConstant(config_.gyro_noise * dt * dt);
        Q.block<3, 3>(6, 6).diagonal().setConstant(config_.accel_noise * dt * dt);
        // FAST-LIVO2's configured covariances are per IMU sample, including
        // bias covariance. Keep the legacy convention in the default path.
        const double bias_dt = config_.sample_noise_covariance ? dt*dt : dt;
        Q.block<3, 3>(9, 9).diagonal().setConstant(config_.gyro_bias_noise * bias_dt);
        Q.block<3, 3>(12, 12).diagonal().setConstant(config_.accel_bias_noise * bias_dt);
        state_.covariance = F * state_.covariance * F.transpose() + Q;
        state_.covariance = 0.5 * (state_.covariance + state_.covariance.transpose());
    }

    void propagateTo(std::int64_t stamp, std::vector<MotionKnot>* motion) {
        if (!initialized_) {
            last_stamp_ = stamp;
            initialized_ = true;
        }
        if (stamp < last_stamp_) throw std::runtime_error("FAST-LIO received a backwards timestamp");
        if (motion) motion->push_back({last_stamp_, state_.rotation, state_.position});
        if (config_.stationary_begin_ns > 0 &&
            config_.stationary_end_ns > config_.stationary_begin_ns &&
            last_stamp_ >= config_.stationary_begin_ns && last_stamp_ < config_.stationary_end_ns) {
            // These measurements were independently validated as stationary.
            // Keep the entire motion history, not just the exported pose,
            // fixed so registration, replay and RGB use the same deskew.
            state_.rotation.setIdentity();
            state_.position.setZero();
            state_.velocity.setZero();
            last_stamp_ = std::min(stamp, config_.stationary_end_ns);
            if (motion && motion->back().stamp_ns != last_stamp_)
                motion->push_back({last_stamp_, state_.rotation, state_.position});
            if (stamp <= config_.stationary_end_ns) return;
        }
        ImuSample previous = sampleAt(last_stamp_);
        auto it = std::upper_bound(imu_.begin(), imu_.end(), last_stamp_,
            [](std::int64_t value, const ImuSample& sample) { return value < sample.stamp_ns; });
        for (; it != imu_.end() && it->stamp_ns < stamp; ++it) {
            propagate(previous, *it);
            previous = *it;
            if (motion) motion->push_back({previous.stamp_ns, state_.rotation, state_.position});
        }
        const ImuSample end = sampleAt(stamp);
        if (end.stamp_ns > previous.stamp_ns) propagate(previous, end);
        last_stamp_ = stamp;
        if (motion && (motion->empty() || motion->back().stamp_ns != stamp)) {
            motion->push_back({stamp, state_.rotation, state_.position});
        }
    }

    bool iteratedUpdate(const std::vector<Eigen::Vector3d>& points, PlaneMap& target_map,
                        double correspondence_gate, double minimum_fitness,
                        double maximum_rmse, double& fitness, double& rmse,
                        std::size_t& effective) {
        return updateStateFromPlanes(state_, points, target_map, config_, correspondence_gate,
                                     minimum_fitness, maximum_rmse, fitness, rmse, effective);
    }

    std::vector<Eigen::Vector3d> transformToWorld(
        const std::vector<Eigen::Vector3d>& points) const {
        std::vector<Eigen::Vector3d> world;
        world.reserve(points.size());
        const Eigen::Matrix4d pose = lidarPose(state_, config_);
        for (const auto& point : points) {
            world.push_back(pose.block<3, 3>(0, 0) * point +
                            pose.block<3, 1>(0, 3));
        }
        return world;
    }

    void updateMaps(const std::vector<Eigen::Vector3d>& points) {
        const auto world = transformToWorld(points);
        map_.update(world);
        global_map_.update(world);
        map_.slide(state_.position);
        last_corrected_position_ = state_.position;
        have_corrected_position_ = true;
    }

    std::vector<MotionKnot> backwardMotion(const State& end,
                                         const std::vector<MotionKnot>& predicted) const {
        if (predicted.empty()) return {};
        std::vector<MotionKnot> result(predicted.size());
        State s = end;
        result.back() = {predicted.back().stamp_ns, s.rotation, s.position};
        for (std::size_t i = predicted.size()-1; i > 0; --i) {
            const auto a = sampleAt(predicted[i-1].stamp_ns);
            const auto b = sampleAt(predicted[i].stamp_ns);
            const double dt = double(b.stamp_ns-a.stamp_ns)*1e-9;
            const Eigen::Vector3d omega = .5*(a.gyro+b.gyro)-s.gyro_bias;
            const Eigen::Vector3d force = config_.accel_scale*.5*(a.accel+b.accel)-s.accel_bias;
            const Eigen::Matrix3d mid = s.rotation*expSo3(-.5*dt*omega);
            const Eigen::Vector3d acceleration = mid*force+s.gravity;
            s.position -= s.velocity*dt-.5*acceleration*dt*dt;
            s.velocity -= acceleration*dt;
            s.rotation = s.rotation*expSo3(-dt*omega);
            result[i-1] = {a.stamp_ns, s.rotation, s.position};
        }
        return result;
    }

    Result process(std::int64_t scan_begin_ns, std::int64_t next_scan_begin_ns,
                   const std::vector<LidarPoint>& raw) {
        if (raw.empty()) throw std::runtime_error("FAST-LIO received an empty scan");
        if (config_.stationary_begin_ns > 0 && scan_begin_ns < config_.stationary_begin_ns) {
            Result skipped;
            skipped.reason = "before_validated_startup_window";
            return skipped;
        }
        std::uint32_t maximum_offset = 0;
        for (const auto& point : raw) maximum_offset = std::max(maximum_offset, point.offset_ns);
        if (maximum_offset < 1000000U || maximum_offset > 250000000U) maximum_offset = 100000000U;
        std::int64_t scan_end_ns = scan_begin_ns + maximum_offset;
        // Livox packets overlap slightly: offset_time can extend 0.1--0.8 ms
        // past the next CustomMsg timebase. Propagating to that raw maximum
        // makes the next frame appear to run backwards. The next hardware
        // timebase is the authoritative non-overlapping frame boundary; only
        // the tiny overlapping tail is clamped to the boundary during deskew.
        if (next_scan_begin_ns > scan_begin_ns && next_scan_begin_ns < scan_end_ns) {
            scan_end_ns = next_scan_begin_ns;
        }
        propagateTo(scan_begin_ns, nullptr);
        std::vector<MotionKnot> motion;
        propagateTo(scan_end_ns, &motion);

        Result result;
        result.motion = motion;
        result.deskewed_points.reserve(raw.size());
        for (const auto& point : raw) {
            const Eigen::Vector3f corrected = FastLioOffline::deskewPoint(point, motion, config_);
            if (!corrected.allFinite()) continue;
            const double range = corrected.norm();
            if (range >= config_.blind && range <= config_.max_range) {
                result.deskewed_points.push_back(corrected);
            }
        }
        if (result.deskewed_points.size() < 100) {
            result.reason = "too few valid points after FAST-LIO deskew";
            return result;
        }
        auto registration_points = voxelDownsample(result.deskewed_points,
                                                           config_.registration_voxel);
        if (config_.stationary_begin_ns > 0 && scan_begin_ns >= config_.stationary_begin_ns &&
            scan_end_ns <= config_.stationary_end_ns) {
            // Build a map from known stationary observations without letting
            // changing MID360 sampling patterns create a fictitious pose.
            updateMaps(registration_points);
            ++bootstrap_frames_;
            result.usable = true;
            result.stationary_locked = true;
            result.reason = "validated_startup_static";
            result.world_from_lidar = lidarPose(state_, config_);
            return result;
        }
        constexpr int kBootstrapFrames = 5;
        constexpr std::size_t kMinimumPlanes = 20;
        const std::size_t local_planes = map_.validPlaneCount();
        if (bootstrap_frames_ < kBootstrapFrames || local_planes < kMinimumPlanes) {
            updateMaps(registration_points);
            ++bootstrap_frames_;
            result.usable = true;
            result.lidar_corrected = true;
            result.fitness = 1.0;
            result.rmse = 0.0;
            result.effective_points = registration_points.size();
            result.reason = "fast_lio_map_bootstrap";
        } else {
            const State propagated = state_;
            result.lidar_corrected = iteratedUpdate(
                registration_points, map_, 0.0, 0.15, 0.12,
                result.fitness, result.rmse, result.effective_points);
            bool global_recovery = false;
            if (!result.lidar_corrected && global_map_.validPlaneCount() >= kMinimumPlanes) {
                state_ = propagated;
                const Eigen::Vector3d predicted_position = state_.position;
                const Eigen::Matrix3d predicted_rotation = state_.rotation;
                const bool recovered = iteratedUpdate(
                    registration_points, global_map_, 0.75, 0.12, 0.20,
                    result.fitness, result.rmse, result.effective_points);
                const double translation_correction =
                    (state_.position - predicted_position).norm();
                const double rotation_correction =
                    logSo3(predicted_rotation.transpose() * state_.rotation).norm();
                global_recovery = recovered && translation_correction <= 2.0 &&
                                  rotation_correction <= 20.0 * 3.14159265358979323846 / 180.0;
                if (!global_recovery) state_ = propagated;
                result.lidar_corrected = global_recovery;
            }
            if (result.lidar_corrected) {
                // Each outer solve reuses the SAME propagated prior. Counting
                // the same laser residual as a fresh filter update would
                // incorrectly shrink covariance at every re-deskew pass.
                if (!global_recovery && scan_begin_ns >= config_.stationary_end_ns) {
                    for (int pass=0;pass<config_.redeskew_iterations;++pass) {
                        const State accepted = state_;
                        auto revised = backwardMotion(accepted, motion);
                        std::vector<Eigen::Vector3f> dense;
                        dense.reserve(raw.size());
                        for (const auto& p:raw) {
                            const auto q=FastLioOffline::deskewPoint(p,revised,config_);
                            if(q.allFinite() && q.norm()>=config_.blind && q.norm()<=config_.max_range)
                                dense.push_back(q);
                        }
                        auto sampled=voxelDownsample(dense,config_.registration_voxel);
                        state_=propagated;
                        double fit=0,error=0;std::size_t count=0;
                        if(!iteratedUpdate(sampled,map_,0,.15,.12,fit,error,count)) {
                            state_=accepted;break;
                        }
                        result.fitness=fit;result.rmse=error;result.effective_points=count;
                        result.motion=std::move(revised);
                        result.deskewed_points=std::move(dense);
                        registration_points=std::move(sampled);
                    }
                }
                weak_frames_ = 0;
                if (global_recovery) {
                    // The local map may have been emptied by a bad predicted
                    // slide. Rebuild it at the recovered global location.
                    map_.clear();
                    bootstrap_frames_ = 1;
                }
                updateMaps(registration_points);
                result.usable = true;
                result.reason = global_recovery ? "fast_lio_global_relocalized"
                                                : "fast_lio_corrected";
            } else {
                ++weak_frames_;
                // A short foliage/doorway gap is bridged by the propagated
                // inertial state. A prolonged gap is rejected so an invalid
                // free-running trajectory never contaminates the map.
                result.usable = weak_frames_ <= 3;
                result.reason = result.usable ? "fast_lio_imu_bridge" : "fast_lio_insufficient_planes";
                if (!result.usable && have_corrected_position_) {
                    // Do not let unconstrained accelerometer integration move
                    // the plane lookup farther away on every rejected frame.
                    // Gyro attitude, biases, gravity and time still advance;
                    // translation waits for a geometrically verified recovery.
                    state_.position = last_corrected_position_;
                    state_.velocity.setZero();
                }
            }
        }
        result.world_from_lidar = lidarPose(state_, config_);
        return result;
    }

private:
    std::vector<ImuSample> imu_;
    Config config_;
    PlaneMap map_;
    PlaneMap global_map_;
    State state_;
    std::int64_t last_stamp_{};
    bool initialized_{};
    int weak_frames_{};
    int bootstrap_frames_{};
    bool have_corrected_position_{};
    Eigen::Vector3d last_corrected_position_{Eigen::Vector3d::Zero()};
};

FastLioOffline::FastLioOffline(std::vector<ImuSample> imu, Config config)
    : impl_(std::make_unique<Impl>(std::move(imu), std::move(config))) {}
FastLioOffline::~FastLioOffline() = default;
FastLioOffline::FastLioOffline(FastLioOffline&&) noexcept = default;
FastLioOffline& FastLioOffline::operator=(FastLioOffline&&) noexcept = default;

Result FastLioOffline::process(std::int64_t scan_begin_ns,
                               std::int64_t next_scan_begin_ns,
                               const std::vector<LidarPoint>& points) {
    return impl_->process(scan_begin_ns, next_scan_begin_ns, points);
}

Eigen::Vector3f FastLioOffline::deskewPoint(const LidarPoint& point,
                                            const std::vector<MotionKnot>& motion,
                                            const Config& config) {
    if (motion.empty()) return point.position.cast<float>();
    const std::int64_t stamp = motion.front().stamp_ns + point.offset_ns;
    const MotionKnot at_point = interpolateKnot(motion, stamp);
    const MotionKnot& at_end = motion.back();
    const Eigen::Vector3d point_imu = config.lidar_to_imu_rotation * point.position +
                                      config.lidar_to_imu_translation;
    const Eigen::Vector3d point_world = at_point.world_from_imu_rotation * point_imu +
                                        at_point.world_from_imu_translation;
    const Eigen::Vector3d point_end_imu = at_end.world_from_imu_rotation.transpose() *
                                          (point_world - at_end.world_from_imu_translation);
    return (config.lidar_to_imu_rotation.transpose() *
            (point_end_imu - config.lidar_to_imu_translation)).cast<float>();
}

const Config& FastLioOffline::config() const { return impl_->config(); }

}  // namespace offline_lio
