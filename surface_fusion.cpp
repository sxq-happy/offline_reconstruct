#include "surface_fusion.h"

#include <Eigen/Dense>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <numeric>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace offline_surface {
namespace {
using V = Eigen::Vector3d;
using B = Eigen::Matrix<double, 6, 1>;
using M = Eigen::Matrix<double, 6, 6>;
using Cloud = pcl::PointCloud<pcl::PointXYZ>;

struct Key {
    std::int64_t x, y, z;
    bool operator==(const Key& b) const { return x == b.x && y == b.y && z == b.z; }
};
struct Hash {
    std::size_t operator()(const Key& k) const noexcept {
        auto h = static_cast<std::uint64_t>(k.x) * 0x9e3779b185ebca87ULL;
        h ^= static_cast<std::uint64_t>(k.y) + (h << 6) + (h >> 2);
        h ^= static_cast<std::uint64_t>(k.z) + (h << 6) + (h >> 2);
        return static_cast<std::size_t>(h);
    }
};
struct Seed {
    V p{V::Zero()}, view{V::Zero()};
    V normal{V::Zero()};
    V firstView{V::Zero()};
    bool ambiguous{};
    double weight{};
};
struct Model {
    V center{V::Zero()}, normal{V::Zero()}, u{V::Zero()}, v{V::Zero()};
    B coefficients{B::Zero()};
    V view{V::Zero()};
    double minU{}, maxU{}, minV{}, maxV{}, sigma{};
    int support{};
    bool planar{};
};

V position(const Point& p) { return V(p.x, p.y, p.z); }
V viewing(const Point& p) { return V(p.vx, p.vy, p.vz); }
B basis(double x, double y) {
    B b;
    b << 1.0, x, y, x * x, x * y, y * y;
    return b;
}

// Unmodelled points are not all noise: sparse lines, small tubes and creases
// need a separate, query-anchored support test before strict cleanup.
double median(std::vector<double> a);
bool coherentStructure(const V& query, const std::vector<Point>& points,
                        const pcl::KdTreeFLANN<pcl::PointXYZ>& tree) {
    std::vector<int> ids; std::vector<float> distances;
    const pcl::PointXYZ search(static_cast<float>(query.x()), static_cast<float>(query.y()), static_cast<float>(query.z()));
    tree.radiusSearch(search, 0.035, ids, distances, 40);
    if (ids.size() >= 8) {
        std::vector<V> offsets;
        for (int id : ids) offsets.push_back(position(points[static_cast<std::size_t>(id)]) - query);
        const std::size_t needed = std::max<std::size_t>(8, (offsets.size() * 45 + 99) / 100);
        for (std::size_t trial = 0; trial < 20; ++trial) {
            const V a = offsets[(trial * 7 + 1) % offsets.size()];
            const V b = offsets[(trial * 13 + 5) % offsets.size()];
            V n = a.cross(b);
            if (n.norm() < 1e-7) continue;
            n.normalize();
            std::size_t supported = 0;
            for (const V& d : offsets) if (std::abs(n.dot(d)) < 0.0025) ++supported;
            if (supported >= needed) return true;
        }
    }
    ids.clear(); distances.clear();
    tree.radiusSearch(search, 0.12, ids, distances, 512);
    if (ids.size() < 5) return true;  // No evidence for deleting a sparse feature.
    V center = V::Zero();
    for (int id : ids) center += position(points[static_cast<std::size_t>(id)]);
    center /= static_cast<double>(ids.size());
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (int id : ids) {
        const V d = position(points[static_cast<std::size_t>(id)]) - center;
        covariance.noalias() += d * d.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(covariance / static_cast<double>(ids.size()));
    if (eigen.info() != Eigen::Success) return false;
    const V values = eigen.eigenvalues();
    const V axis = eigen.eigenvectors().col(2), offset = query - center;
    if (values[1] < 0.04 * values[2] && (offset - axis * axis.dot(offset)).norm() < 0.004) return true;
    if (values[0] < 0.30 * values[1] || values[1] > 0.65 * values[2]) return false;
    const V u = eigen.eigenvectors().col(0), v = eigen.eigenvectors().col(1);
    Eigen::Matrix3d lhs = Eigen::Matrix3d::Zero(); V rhs = V::Zero();
    for (int id : ids) {
        const V d = position(points[static_cast<std::size_t>(id)]) - center;
        const double x = d.dot(u), y = d.dot(v); const V row(2 * x, 2 * y, 1);
        lhs.noalias() += row * row.transpose(); rhs.noalias() += (x * x + y * y) * row;
    }
    const V circle = lhs.ldlt().solve(rhs);
    const double radius2 = circle[2] + circle[0] * circle[0] + circle[1] * circle[1];
    if (!circle.allFinite() || radius2 < 0.000025 || radius2 > 0.0036) return false;
    const double radius = std::sqrt(radius2);
    std::vector<double> errors;
    for (int id : ids) {
        const V d = position(points[static_cast<std::size_t>(id)]) - center;
        errors.push_back(std::abs(std::hypot(d.dot(u) - circle[0], d.dot(v) - circle[1]) - radius));
    }
    const double sigma = 1.4826 * median(errors);
    const double error = std::abs(std::hypot(offset.dot(u) - circle[0], offset.dot(v) - circle[1]) - radius);
    return sigma < 0.004 && error < std::max(0.004, 3.0 * sigma);
}
double median(std::vector<double> a) {
    if (a.empty()) return 0.0;
    const auto middle = a.begin() + static_cast<std::ptrdiff_t>(a.size() / 2);
    std::nth_element(a.begin(), middle, a.end());
    return *middle;
}

template<class Function> void parallelChunks(std::size_t size, Function function) {
    const unsigned int workers = size < 2048 ? 1U :
        std::min(4U, std::max(1U, std::thread::hardware_concurrency()));
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(workers);
    const auto work = [&](unsigned int worker) {
        try { function(size * worker / workers, size * (worker + 1) / workers); }
        catch (...) { errors[worker] = std::current_exception(); }
    };
    for (unsigned int i = 1; i < workers; ++i) threads.emplace_back(work, i);
    work(0);
    for (auto& thread : threads) thread.join();
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
}

bool fit(const Seed& seed, const std::vector<Seed>& seeds,
          const std::vector<int>& neighbours, const Config& c, Model& model) {
    std::vector<V> p, views, localNormals;
    std::vector<double> base, weights;
    p.reserve(neighbours.size()); views.reserve(neighbours.size());
    const double seedViewNorm = seed.view.norm();
    if (seed.ambiguous || seedViewNorm < 0.2) return false;
    V seedView = V::Zero();
    if (seedViewNorm > 0.2) seedView = seed.view / seedViewNorm;
    for (const int id : neighbours) {
        const auto& s = seeds[static_cast<std::size_t>(id)];
        if (s.ambiguous || s.view.norm() < 0.2) continue;
        const double norm = s.view.norm();
        V view = V::Zero();
        if (norm > 0.2) view = s.view / norm;
        // Opposing observations can be different sides of a thin object.
        if (seedViewNorm > 0.2 && norm > 0.2 && seedView.dot(view) < -0.25) continue;
        p.push_back(s.p); views.push_back(view); localNormals.push_back(s.normal);
        const double spatial = std::exp(-2.0 * (s.p - seed.p).squaredNorm() / (c.radius * c.radius));
        base.push_back(spatial * std::clamp(std::sqrt(s.weight), 1.0, 6.0));
    }
    if (p.size() < static_cast<std::size_t>(c.minNeighbors)) return false;
    weights = base;
    V mean = V::Zero(), n = V::Zero(), values = V::Zero();
    Eigen::Matrix3d axes = Eigen::Matrix3d::Identity();
    for (int iteration = 0; iteration < 3; ++iteration) {
        double sum = 0.0; mean.setZero();
        for (std::size_t j = 0; j < p.size(); ++j) { sum += weights[j]; mean += weights[j] * p[j]; }
        if (sum < 1e-6) return false;
        mean /= sum;
        Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
        for (std::size_t j = 0; j < p.size(); ++j) {
            const V d = p[j] - mean;
            covariance.noalias() += weights[j] * d * d.transpose();
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(covariance / sum);
        if (eigen.info() != Eigen::Success) return false;
        values = eigen.eigenvalues(); axes = eigen.eigenvectors(); n = axes.col(0);
        if (values[1] < 0.000025 || values[0] > 0.30 * values[1] ||
            values[1] < 0.18 * values[2]) return false;
        if (seedViewNorm > 0.2 && n.dot(seedView) < 0) n = -n;
        std::vector<double> residual;
        for (const V& q : p) residual.push_back(std::abs(n.dot(q - mean)));
        const double scale = std::clamp(1.4826 * median(residual), 0.006, 0.018);
        for (std::size_t j = 0; j < p.size(); ++j) {
            const double cosine = views[j].norm() > 0.2 ? n.dot(views[j]) : 1.0;
            const double incidence = seedViewNorm > 0.2 && cosine < -0.15 ? 0.0
                : std::max(0.04, cosine * cosine);
            weights[j] = base[j] * incidence * std::min(1.0, 1.5 * scale / std::max(1e-9, residual[j]));
        }
    }
    int knownNormals = 0, incompatibleNormals = 0;
    for (const V& localNormal : localNormals) {
        if (localNormal.squaredNorm() < 0.5) continue;
        ++knownNormals;
        if (std::abs(localNormal.dot(n)) < 0.90) ++incompatibleNormals;
    }
    if (incompatibleNormals >= 2 && incompatibleNormals > 0.05 * knownNormals) return false;
    // Samples right on a crease often have no well-defined small-scale
    // normal. They must not bend an otherwise planar neighbouring surfel.
    std::vector<V> trustedPoints, trustedViews;
    std::vector<double> trustedBase;
    for (std::size_t j = 0; j < p.size(); ++j) {
        if (localNormals[j].squaredNorm() < 0.5 || std::abs(localNormals[j].dot(n)) < 0.90) continue;
        trustedPoints.push_back(p[j]); trustedViews.push_back(views[j]); trustedBase.push_back(base[j]);
    }
    if (trustedPoints.size() >= static_cast<std::size_t>(c.minNeighbors)) {
        p.swap(trustedPoints); views.swap(trustedViews); base.swap(trustedBase);
    } else if (knownNormals >= c.minNeighbors / 2) {
        return false;
    }
    model.center = mean; model.normal = n;
    model.u = axes.col(2); model.v = n.cross(model.u).normalized();
    model.view = seedView; model.support = static_cast<int>(p.size());
    std::vector<B> design;
    std::vector<double> height, robust(p.size(), 1.0);
    model.minU = model.minV = std::numeric_limits<double>::infinity();
    model.maxU = model.maxV = -std::numeric_limits<double>::infinity();
    for (const V& q : p) {
        const V d = q - mean;
        const double x = d.dot(model.u) / c.radius, y = d.dot(model.v) / c.radius;
        design.push_back(basis(x, y)); height.push_back(d.dot(n));
        model.minU = std::min(model.minU, x); model.maxU = std::max(model.maxU, x);
        model.minV = std::min(model.minV, y); model.maxV = std::max(model.maxV, y);
    }
    for (int iteration = 0; iteration < 3; ++iteration) {
        M lhs = M::Zero(); B rhs = B::Zero();
        for (std::size_t j = 0; j < p.size(); ++j) {
            // Retain incidence/spatial weighting, but let the curved model
            // decide residual weights rather than the preliminary plane.
            const double cosine = views[j].norm() > 0.2 ? n.dot(views[j]) : 1.0;
            const double incidence = seedViewNorm > 0.2 && cosine < -0.15 ? 0.0
                : std::max(0.04, cosine * cosine);
            const double w = base[j] * incidence * robust[j];
            lhs.noalias() += w * design[j] * design[j].transpose();
            rhs.noalias() += w * height[j] * design[j];
        }
        Eigen::SelfAdjointEigenSolver<M> information(lhs, Eigen::EigenvaluesOnly);
        if (information.info() != Eigen::Success ||
            information.eigenvalues()[0] < 1e-5 * information.eigenvalues()[5]) return false;
        const Eigen::LDLT<M> solver(lhs);
        if (solver.info() != Eigen::Success) return false;
        model.coefficients = solver.solve(rhs);
        if (!model.coefficients.allFinite()) return false;
        std::vector<double> residual;
        for (std::size_t j = 0; j < p.size(); ++j) residual.push_back(std::abs(height[j] - design[j].dot(model.coefficients)));
        model.sigma = 1.4826 * median(residual);
        const double scale = std::clamp(model.sigma, 0.004, 0.012);
        for (std::size_t j = 0; j < p.size(); ++j) robust[j] = std::min(1.0, 1.5 * scale / std::max(1e-9, residual[j]));
    }
    if (c.adaptivePlanar) {
        // Compare nested models using identical robust weights. A quadratic
        // always fits training noise better; charge it for three extra terms.
        Eigen::Matrix3d lhs = Eigen::Matrix3d::Zero();
        V rhs = V::Zero();
        std::vector<double> comparisonWeights;
        double sum = 0, sum2 = 0;
        for (std::size_t j = 0; j < p.size(); ++j) {
            const double cosine = views[j].norm() > .2 ? n.dot(views[j]) : 1.;
            const double incidence = seedViewNorm > .2 && cosine < -.15 ? 0. : std::max(.04, cosine * cosine);
            const double w = base[j] * incidence * robust[j];
            comparisonWeights.push_back(w); sum += w; sum2 += w * w;
            const V row = design[j].head<3>();
            lhs.noalias() += w * row * row.transpose();
            rhs.noalias() += w * height[j] * row;
        }
        const V affine = lhs.ldlt().solve(rhs);
        double planeError = 0, curveError = 0;
        for (std::size_t j = 0; j < p.size(); ++j) {
            const double a = height[j] - design[j].head<3>().dot(affine);
            const double b = height[j] - design[j].dot(model.coefficients);
            planeError += comparisonWeights[j] * a * a;
            curveError += comparisonWeights[j] * b * b;
        }
        const double effectiveCount = sum * sum / std::max(1e-12, sum2);
        const double evidence = effectiveCount * std::log(
            std::max(1e-12, planeError / std::max(1e-12, sum)) /
            std::max(1e-12, curveError / std::max(1e-12, sum)));
        if (affine.allFinite() && effectiveCount >= 16 &&
            evidence <= 3 * std::log(effectiveCount)) {
            model.planar = true;
            model.coefficients.setZero(); model.coefficients.head<3>() = affine;
            std::vector<double> residual;
            for (std::size_t j = 0; j < p.size(); ++j)
                residual.push_back(std::abs(height[j] - design[j].dot(model.coefficients)));
            model.sigma = 1.4826 * median(residual);
        }
    }
    // Strong curvature/corners or a broad unresolved band do not justify
    // inventing a surface. Quadratic terms retain gently curved pipe walls.
    if (model.sigma > 0.018 || model.coefficients.tail<3>().norm() > 0.6 * c.radius) return false;
    std::vector<double> signedResidual;
    for (std::size_t j = 0; j < p.size(); ++j) signedResidual.push_back(height[j] - design[j].dot(model.coefficients));
    std::sort(signedResidual.begin(), signedResidual.end());
    // Two populated layers separated by a gap must never be averaged into
    // a fictitious middle sheet, even when old chunks lack view directions.
    const std::size_t quarter = signedResidual.size() / 4;
    for (std::size_t j = std::max<std::size_t>(1, quarter); j + quarter < signedResidual.size(); ++j) {
        if (signedResidual[j] - signedResidual[j - 1] > 0.014) return false;
    }
    return true;
}

// A surface representation, rather than a partial average of adjacent XYZ.
// Each model is fitted once to the immutable measurements; all output points
// see the same model set. Never repeatedly smooth the previously moved cloud.
struct Sheet {
    V origin{V::Zero()}, normal{V::Zero()}, u{V::Zero()}, v{V::Zero()};
    B coefficients{B::Zero()};
    double sigma{}, tangentRadius{}, supportRadius{};
    bool valid{};
};

bool fitSheet(const std::vector<Point>& points, const std::vector<int>& ids,
              const V& query, double radius, Sheet& model, bool multiscale=false,bool detail=false) {
    if (ids.size() < (detail?24:32)) return false;
    std::vector<double> base, w;
    base.reserve(ids.size());
    for (int id:ids) {
        const auto& p=points[static_cast<std::size_t>(id)];
        // Accumulated frame support must beat a lightly supported tail, but
        // stationary oversampling must not give one viewpoint unbounded votes.
        base.push_back(std::clamp(std::sqrt(std::max(.01,double(p.weight))),.1,12.) *
            std::exp(-2*(position(p)-query).squaredNorm()/(radius*radius)));
    }
    w=base;
    Eigen::Matrix3d axes;
    V center=V::Zero(), normal=V::Zero(), values=V::Zero();
    for(int iteration=0;iteration<5;++iteration) {
        double sum=0;center.setZero();
        for(std::size_t j=0;j<ids.size();++j) {sum+=w[j];center+=w[j]*position(points[ids[j]]);}
        if(sum<1e-6)return false;
        center/=sum;
        Eigen::Matrix3d covariance=Eigen::Matrix3d::Zero();
        for(std::size_t j=0;j<ids.size();++j) {
            const V d=position(points[ids[j]])-center;
            covariance.noalias()+=w[j]*d*d.transpose();
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(covariance/sum);
        if(eigen.info()!=Eigen::Success)return false;
        axes=eigen.eigenvectors();values=eigen.eigenvalues();normal=axes.col(0);
        if(values[1]<(detail?radius*radius*.035:.0003) || values[1]<.15*values[2] || values[0]>(detail?.30:.16)*values[1])return false;
        std::vector<double> residual;residual.reserve(ids.size());
        for(int id:ids)residual.push_back(std::abs(normal.dot(position(points[id])-center)));
        const double scale=std::clamp(1.4826*median(residual),.004,.020);
        for(std::size_t j=0;j<ids.size();++j) {
            const V view=viewing(points[ids[j]]);
            const double cosine=view.norm()>.2?std::abs(normal.dot(view.normalized())):1.;
            // Grazing returns have poor normal precision. They are retained
            // as output; they cannot pull a well observed surface sideways.
            const double incidence=std::max(.01,cosine*cosine*cosine*cosine);
            w[j]=base[j]*incidence*std::min(1.,1.5*scale/std::max(1e-9,residual[j]));
        }
    }
    model.origin=center;model.normal=normal;model.u=axes.col(2);model.v=normal.cross(model.u).normalized();
    std::vector<B> rows;std::vector<double> heights;
    rows.reserve(ids.size());heights.reserve(ids.size());
    for(int id:ids) {
        const V d=position(points[id])-center;
        rows.push_back(basis(d.dot(model.u)/radius,d.dot(model.v)/radius));
        heights.push_back(d.dot(normal));
    }
    B coefficients=B::Zero();
    for(int iteration=0;iteration<4;++iteration) {
        M lhs=M::Zero();B rhs=B::Zero();
        for(std::size_t j=0;j<ids.size();++j) {
            lhs.noalias()+=w[j]*rows[j]*rows[j].transpose();rhs.noalias()+=w[j]*heights[j]*rows[j];
        }
        Eigen::SelfAdjointEigenSolver<M> eigen(lhs,Eigen::EigenvaluesOnly);
        if(eigen.info()!=Eigen::Success || eigen.eigenvalues()[0]<1e-5*eigen.eigenvalues()[5])return false;
        coefficients=lhs.ldlt().solve(rhs);
        if(!coefficients.allFinite())return false;
        std::vector<double> residual;
        for(std::size_t j=0;j<ids.size();++j)residual.push_back(std::abs(heights[j]-rows[j].dot(coefficients)));
        model.sigma=1.4826*median(residual);
        const double scale=std::clamp(model.sigma,.003,.012);
        for(std::size_t j=0;j<ids.size();++j) {
            const V view=viewing(points[ids[j]]);
            const double cosine=view.norm()>.2?std::abs(normal.dot(view.normalized())):1.;
            w[j]=base[j]*std::max(.01,std::pow(cosine,4))*
                std::min(1.,1.5*scale/std::max(1e-9,residual[j]));
        }
    }
    // Broad noisy walls need enough tangential baseline to estimate a plane.
    // The noise gate grows with physical support, never with point count.
    const double sigmaLimit=detail?std::min(.004,radius*.10):(multiscale?std::min(.025,radius*.075):.016);
    if(model.sigma>sigmaLimit || coefficients.tail<3>().norm()>(detail?.7:.16)*radius)return false;
    // Nested model selection prevents fitting random range noise as curvature.
    Eigen::Matrix3d lhs=Eigen::Matrix3d::Zero();V rhs=V::Zero();double sum=0,sum2=0;
    for(std::size_t j=0;j<ids.size();++j) {
        const V row=rows[j].head<3>();lhs.noalias()+=w[j]*row*row.transpose();rhs.noalias()+=w[j]*heights[j]*row;
        sum+=w[j];sum2+=w[j]*w[j];
    }
    const V affine=lhs.ldlt().solve(rhs);double planeError=0,curveError=0;
    for(std::size_t j=0;j<ids.size();++j) {
        planeError+=w[j]*std::pow(heights[j]-rows[j].head<3>().dot(affine),2);
        curveError+=w[j]*std::pow(heights[j]-rows[j].dot(coefficients),2);
    }
    const double effective=sum*sum/std::max(1e-12,sum2);
    if(affine.allFinite() && effective*std::log(std::max(1e-12,planeError)/std::max(1e-12,curveError))<3*std::log(std::max(2.,effective))) {
        coefficients.setZero();coefficients.head<3>()=affine;
    }
    // A populated depth discontinuity is evidence of two physical sheets.
    // Preserve both instead of inventing a surface between them.
    std::vector<double> residual;
    for(std::size_t j=0;j<ids.size();++j)residual.push_back(heights[j]-rows[j].dot(coefficients));
    std::sort(residual.begin(),residual.end());
    if(multiscale && residual.size()>=48) {
        // Reject a single sheet spanning two tightly resolved parallel faces.
        // A continuous thick noisy wall can also be split in two; requiring
        // a separation much greater than both within-group scales avoids
        // mistaking that split for a physical thin plate.
        double lo=residual[residual.size()/4],hi=residual[residual.size()*3/4];
        std::array<std::vector<double>,2> groups;
        for(int iteration=0;iteration<6;++iteration) {
            groups[0].clear();groups[1].clear();
            for(double r:residual)groups[std::abs(r-lo)<std::abs(r-hi)?0:1].push_back(r);
            if(groups[0].empty()||groups[1].empty())break;
            lo=median(groups[0]);hi=median(groups[1]);
        }
        if(groups[0].size()>=residual.size()/5 && groups[1].size()>=residual.size()/5) {
            for(auto& r:groups[0])r=std::abs(r-lo);
            for(auto& r:groups[1])r=std::abs(r-hi);
            const double within=std::max(1.4826*median(groups[0]),1.4826*median(groups[1]));
            if(hi-lo>std::max(.005,5.*within))return false;
        }
    }
    const std::size_t tail=std::max<std::size_t>(4,residual.size()/8);
    for(std::size_t j=tail;j+tail<residual.size();++j)
        if(residual[j]-residual[j-1]>.010)return false;
    model.coefficients=coefficients;model.tangentRadius=radius*.65;model.supportRadius=radius;model.valid=true;
    return true;
}

// Deterministic two-plane mixture, with independently fitted face normals.
// No right-angle prior, random plane sampling, or smoothing across the crease.
struct Corner {
    V center{V::Zero()};
    std::array<V,2> n{V::Zero(),V::Zero()}, origin{V::Zero(),V::Zero()};
    std::array<double,2> sigma{}, side{};
    double radius{}, score{};bool valid{};
};

bool fitCorner(const std::vector<Point>& points,const std::vector<int>& ids,
               const V& query,double radius,Corner& result) {
    if(ids.size()<96)return false;
    V mean=V::Zero();for(int id:ids)mean+=position(points[id]);mean/=double(ids.size());
    Eigen::Matrix3d covariance=Eigen::Matrix3d::Zero();
    for(int id:ids){const V d=position(points[id])-mean;covariance.noalias()+=d*d.transpose();}
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> axes(covariance/double(ids.size()));
    if(axes.info()!=Eigen::Success || axes.eigenvalues()[0]<.05*axes.eigenvalues()[1])return false;
    auto plane=[&](const std::vector<int>& group,V& origin,V& normal,double& sigma,bool final) {
        if(group.size()<24)return false;
        std::vector<double> weights(group.size(),1.);
        V eigenvalues=V::Zero();
        for(int iteration=0;iteration<4;++iteration) {
            double sum=0;origin.setZero();
            for(std::size_t j=0;j<group.size();++j){sum+=weights[j];origin+=weights[j]*position(points[group[j]]);}
            if(sum<1)return false;origin/=sum;
            Eigen::Matrix3d c=Eigen::Matrix3d::Zero();
            for(std::size_t j=0;j<group.size();++j){const V d=position(points[group[j]])-origin;c.noalias()+=weights[j]*d*d.transpose();}
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> e(c/sum);
            if(e.info()!=Eigen::Success)return false;
            normal=e.eigenvectors().col(0);eigenvalues=e.eigenvalues();
            std::vector<double> residual;
            for(int id:group)residual.push_back(std::abs(normal.dot(position(points[id])-origin)));
            sigma=1.4826*median(residual);
            for(std::size_t j=0;j<group.size();++j)weights[j]=std::min(1.,1.5*std::max(.003,sigma)/std::max(1e-9,residual[j]));
        }
        return eigenvalues[1]>radius*radius*.018 &&
               eigenvalues[0]<(final?.045:.4)*eigenvalues[1] &&
               sigma<(final?std::min(.008,radius*.065):radius*.15);
    };
    double best=1e9;
    // PCA-axis partitions can initially mix the two faces of a crease.
    // Include diagonal partitions and allow EM to separate them before
    // applying strict per-face planarity. No orthogonality assumption.
    const V axis0=axes.eigenvectors().col(0),axis1=axes.eigenvectors().col(1),axis2=axes.eigenvectors().col(2);
    const std::array<V,7> splits{axis0,axis1,axis2,(axis0+axis1).normalized(),(axis0-axis1).normalized(),(axis0+axis2).normalized(),(axis0-axis2).normalized()};
    for(const V& split:splits) {
        std::array<std::vector<int>,2> groups;
        for(int id:ids)groups[split.dot(position(points[id])-mean)>0?1:0].push_back(id);
        Corner candidate;candidate.center=query;candidate.radius=radius;bool ok=true;
        for(int iteration=0;iteration<7;++iteration) {
            for(int side=0;side<2;++side)
                if(!plane(groups[side],candidate.origin[side],candidate.n[side],candidate.sigma[side],iteration==6)){ok=false;break;}
            if(!ok)break;
            if(iteration<6) {
                groups[0].clear();groups[1].clear();
                for(int id:ids) {
                    const V p=position(points[id]);
                    const double a=std::abs(candidate.n[0].dot(p-candidate.origin[0]));
                    const double b=std::abs(candidate.n[1].dot(p-candidate.origin[1]));
                    groups[a<b?0:1].push_back(id);
                }
            }
        }
        if(!ok || std::abs(candidate.n[0].dot(candidate.n[1]))>.75)continue;
        std::vector<double> residual;int covered=0;
        for(int side=0;side<2;++side) {
            if(groups[side].size()<ids.size()/5){ok=false;break;}
            std::vector<double> opposite;
            for(int id:groups[side]) {
                const V p=position(points[id]);
                const double d=std::abs(candidate.n[side].dot(p-candidate.origin[side]));
                residual.push_back(d);if(d<std::min(.016,radius*.12))++covered;
                opposite.push_back(candidate.n[1-side].dot(p-candidate.origin[1-side]));
            }
            candidate.side[side]=median(opposite);
            // Each face must be a supported half-sheet, not a tube or a
            // pair of crossing planes that extends on both sides of a seam.
            int oppositeSide=0;
            for(double d:opposite)if(d*candidate.side[side]<-.005*std::abs(candidate.side[side]))++oppositeSide;
            if(std::abs(candidate.side[side])<radius*.12 || oppositeSide>int(opposite.size()/12))ok=false;
        }
        if(!ok || covered<.94*ids.size())continue;
        const double score=median(residual);
        if(score<best){best=score;candidate.score=score;candidate.valid=true;result=candidate;}
    }
    return result.valid;
}

bool cornerPrediction(const Corner& m,const V& p,V& normal,double& displacement) {
    if((p-m.center).norm()>m.radius*.55)return false;
    const double a=m.n[0].dot(p-m.origin[0]),b=m.n[1].dot(p-m.origin[1]);
    const int side=std::abs(a)<std::abs(b)?0:1;
    // Measurements close to the seam cannot be assigned confidently to one
    // face. Retain them instead of snapping them onto the wrong side.
    if(std::abs(std::abs(a)-std::abs(b))<.0015)return false;
    const double other=side?a:b;
    if(other*m.side[side]<-.015*std::abs(m.side[side]))return false;
    displacement=side?b:a;normal=m.n[side];
    return std::abs(displacement)<std::min(.012,m.radius*.09);
}

bool sheetPrediction(const Sheet& m,const V& p,double radius,V& normal,double& displacement) {
    radius=m.supportRadius;
    const V d=p-m.origin;
    const double x=d.dot(m.u)/radius,y=d.dot(m.v)/radius;
    if(x*x+y*y>.65*.65)return false;
    const double dx=(m.coefficients[1]+2*x*m.coefficients[3]+y*m.coefficients[4])/radius;
    const double dy=(m.coefficients[2]+x*m.coefficients[4]+2*y*m.coefficients[5])/radius;
    normal=m.normal-dx*m.u-dy*m.v;
    displacement=(d.dot(m.normal)-basis(x,y).dot(m.coefficients))/normal.norm();normal.normalize();
    return std::isfinite(displacement);
}

struct LayerPair {
    V center{V::Zero()};
    std::array<Sheet,2> face;
    double radius{}, gap{};
    bool valid{};
};

bool fitLayers(const std::vector<Point>& points,const std::vector<int>& ids,
               const V& query,double radius,LayerPair& result) {
    if(ids.size()<64)return false;
    V mean=V::Zero();for(int id:ids)mean+=position(points[id]);mean/=double(ids.size());
    Eigen::Matrix3d covariance=Eigen::Matrix3d::Zero();
    for(int id:ids){const V d=position(points[id])-mean;covariance.noalias()+=d*d.transpose();}
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(covariance/double(ids.size()));
    if(eigen.info()!=Eigen::Success || eigen.eigenvalues()[1]<radius*radius*.04 ||
       eigen.eigenvalues()[1]<.15*eigen.eigenvalues()[2] ||
       eigen.eigenvalues()[0]>.25*eigen.eigenvalues()[1])return false;
    const V normal=eigen.eigenvectors().col(0);
    std::vector<double> depth;for(int id:ids)depth.push_back(normal.dot(position(points[id])-mean));
    auto ordered=depth;std::sort(ordered.begin(),ordered.end());
    double centers[2]={ordered[ordered.size()/4],ordered[ordered.size()*3/4]};
    std::array<std::vector<int>,2> groups;
    std::array<std::vector<double>,2> values;
    for(int iteration=0;iteration<8;++iteration) {
        for(int side=0;side<2;++side){groups[side].clear();values[side].clear();}
        for(std::size_t j=0;j<ids.size();++j) {
            const int side=std::abs(depth[j]-centers[0])<std::abs(depth[j]-centers[1])?0:1;
            groups[side].push_back(ids[j]);values[side].push_back(depth[j]);
        }
        if(groups[0].size()<24||groups[1].size()<24)return false;
        centers[0]=median(values[0]);centers[1]=median(values[1]);
    }
    if(groups[0].size()<ids.size()/5||groups[1].size()<ids.size()/5)return false;
    double sigma=0;
    for(int side=0;side<2;++side) {
        for(auto& value:values[side])value=std::abs(value-centers[side]);
        sigma=std::max(sigma,1.4826*median(values[side]));
    }
    const double gap=std::abs(centers[1]-centers[0]);
    // A split of a continuous thick distribution is not two physical faces.
    if(gap<std::max(.005,5.*sigma)||gap>.04)return false;
    int bridge=0;
    const double middle=(centers[0]+centers[1])*.5;
    for(double d:depth)if(std::abs(d-middle)<gap*.12)++bridge;
    if(bridge>int(ids.size()/32))return false;
    // Two modes alone are not evidence of two physical faces: a biased
    // revisit from the same side can have exactly this geometry. Require
    // observed rays to approach each layer from its own outward side.
    // Missing/cancelled view directions cannot justify splitting a surface.
    for(int side=0;side<2;++side) {
        int known=0,outward=0;double signedSum=0;
        const double sign=centers[side]<middle?-1.:1.;
        for(int id:groups[side]) {
            const V view=viewing(points[id]);
            if(!view.allFinite()||view.norm()<.5)continue;
            ++known;
            const double cosine=sign*normal.dot(view.normalized());
            signedSum+=cosine;
            if(cosine>.25)++outward;
        }
        if(known<int(groups[side].size()*.70)||!known||
           outward<known*.80||signedSum/known<.35)return false;
    }
    LayerPair pair;pair.center=query;pair.radius=radius;pair.gap=gap;
    for(int side=0;side<2;++side)
        if(!fitSheet(points,groups[side],query,radius,pair.face[side],true,true))return false;
    if(std::abs(pair.face[0].normal.dot(pair.face[1].normal))<.985)return false;
    // Both fitted faces must span the seed, so disconnected foreground and
    // background patches cannot extrapolate a replacement surface here.
    for(int side=0;side<2;++side) {
        V n;double d;
        if(!sheetPrediction(pair.face[side],query,radius,n,d))return false;
    }
    pair.valid=true;result=pair;return true;
}

bool layerPrediction(const LayerPair& pair,const V& p,V& normal,double& displacement,
                     double& limit) {
    if((p-pair.center).squaredNorm()>pair.radius*pair.radius*.36)return false;
    std::array<V,2> normals;double depths[2];
    for(int side=0;side<2;++side)
        if(!sheetPrediction(pair.face[side],p,pair.radius,normals[side],depths[side]))return false;
    const int side=std::abs(depths[0])<std::abs(depths[1])?0:1;
    // Preserve uncertain assignments near the mid-layer; never cross it.
    if(std::abs(depths[1-side])-std::abs(depths[side])<std::max(.0015,pair.gap*.20))return false;
    limit=std::min(.006,pair.gap*.25);
    if(std::abs(depths[side])>std::min(.008,pair.gap*.35))return false;
    normal=normals[side];displacement=depths[side];return true;
}

// A broad wall is not allowed to swallow a small feature merely because it
// has more votes. Search around the measurement itself for a separate depth
// component. Both a narrow ledge and the opposite side of a thin sheet count
// as structure; isolated range noise does not. All evidence is immutable.
bool separateDepthComponent(const V& p,const V& normal,
                            const std::vector<Point>& points,
                            const pcl::KdTreeFLANN<pcl::PointXYZ>& tree,
                            bool multiscale=false) {
    std::vector<int> ids;std::vector<float> distances;
    // A nearest-neighbour cap around an extreme noisy return truncates the
    // wall distribution and creates artificial isolated depth components.
    // Look through the physical neighbourhood before claiming a real feature.
    tree.radiusSearch(pcl::PointXYZ(float(p.x()),float(p.y()),float(p.z())),
                      multiscale?.10:.055,ids,distances,multiscale?0:256);
    if(ids.size()<6)return true; // Insufficient evidence for changing geometry.
    std::vector<std::pair<double,int>> depth;depth.reserve(ids.size());
    for(int id:ids)depth.emplace_back(normal.dot(position(points[id])-p),id);
    std::sort(depth.begin(),depth.end());
    std::size_t query=0;
    for(std::size_t j=1;j<depth.size();++j)
        if(std::abs(depth[j].first)<std::abs(depth[query].first))query=j;
    std::size_t lo=query,hi=query+1;
    while(lo && depth[lo].first-depth[lo-1].first<.008)--lo;
    while(hi<depth.size() && depth[hi].first-depth[hi-1].first<.008)++hi;
    if(lo==0 && hi==depth.size())return false;
    if(hi-lo<4)return false;
    if(multiscale) {
        // A chance gap in the tail of a continuous noisy wall is not a
        // separate object. Require separation relative to the noise of the
        // remaining surface, as well as tangential support below.
        std::vector<double> remaining;
        for(std::size_t j=0;j<depth.size();++j)
            if(j<lo||j>=hi)remaining.push_back(depth[j].first);
        // A dominant continuous surface plus a handful of tail outliers is
        // not a separate component to preserve.
        if(remaining.size()<8)return false;
        const double centerDepth=median(remaining);
        for(auto& value:remaining)value=std::abs(value-centerDepth);
        const double gapNeeded=std::max(.008,2.5*1.4826*median(remaining));
        const double leftGap=lo?depth[lo].first-depth[lo-1].first:1.;
        const double rightGap=hi<depth.size()?depth[hi].first-depth[hi-1].first:1.;
        if(std::min(leftGap,rightGap)<gapNeeded)return false;
    }
    V center=V::Zero();
    for(std::size_t j=lo;j<hi;++j)center+=position(points[depth[j].second]);
    center/=double(hi-lo);
    Eigen::Matrix3d covariance=Eigen::Matrix3d::Zero();
    for(std::size_t j=lo;j<hi;++j) {
        const V d=position(points[depth[j].second])-center;
        const V tangent=d-normal*d.dot(normal);
        covariance.noalias()+=tangent*tangent.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(covariance/double(hi-lo));
    return eigen.info()==Eigen::Success && eigen.eigenvalues()[2]>.006*.006;
}

std::vector<Point> reconstructSheets(const std::vector<Point>& points,const std::vector<int>& core,
                                     const Config& c,Stats& stats) {
    const double radius=c.reconstructionRadius,spacing=radius/4.;
    auto cloud=std::make_shared<Cloud>();cloud->reserve(points.size());
    std::unordered_map<Key,int,Hash> cells;
    for(std::size_t i=0;i<points.size();++i) {
        const auto& p=points[i];cloud->push_back(pcl::PointXYZ(p.x,p.y,p.z));
        const Key k{std::int64_t(std::floor(p.x/spacing)),std::int64_t(std::floor(p.y/spacing)),std::int64_t(std::floor(p.z/spacing))};
        auto found=cells.find(k);
        if(found==cells.end() || p.weight>points[found->second].weight)cells[k]=static_cast<int>(i);
    }
    pcl::KdTreeFLANN<pcl::PointXYZ> tree;tree.setInputCloud(cloud);
    std::vector<LayerPair> layers;
    if(c.reconstructionLayers) {
        const double layerSpacing=radius/12.;
        std::unordered_map<Key,int,Hash> layerCells;
        for(std::size_t i=0;i<points.size();++i) {
            const auto& p=points[i];
            const Key key{std::int64_t(std::floor(p.x/layerSpacing)),std::int64_t(std::floor(p.y/layerSpacing)),std::int64_t(std::floor(p.z/layerSpacing))};
            auto found=layerCells.find(key);
            if(found==layerCells.end()||p.weight>points[found->second].weight)layerCells[key]=int(i);
        }
        std::vector<int> layerSeeds;for(const auto& entry:layerCells)layerSeeds.push_back(entry.second);
        std::sort(layerSeeds.begin(),layerSeeds.end());
        std::vector<LayerPair> fittedLayers(layerSeeds.size()*2);
        parallelChunks(layerSeeds.size(),[&](std::size_t begin,std::size_t end) {
            std::vector<int> ids;std::vector<float> distances;
            for(std::size_t i=begin;i<end;++i)for(int scale=0;scale<2;++scale) {
                const double r=radius*(scale==0?.2:1./3.);
                tree.radiusSearch((*cloud)[layerSeeds[i]],r,ids,distances);
                if(ids.size()>384){std::vector<int> sample;for(std::size_t j=0;j<384;++j)sample.push_back(ids[j*(ids.size()-1)/383]);ids.swap(sample);}
                fitLayers(points,ids,position(points[layerSeeds[i]]),r,fittedLayers[i*2+scale]);
            }
        });
        for(const auto& pair:fittedLayers)if(pair.valid)layers.push_back(pair);
    }
    // Small objects need their own physical sampling scale. The broad
    // 60 mm seed grid can miss an entire narrow object between its seeds.
    std::vector<Sheet> details;
    if(c.reconstructionDetails) {
        const double detailSpacing=radius/24.;
        std::unordered_map<Key,int,Hash> detailCells;
        for(std::size_t i=0;i<points.size();++i) {
            const auto& p=points[i];
            const Key key{std::int64_t(std::floor(p.x/detailSpacing)),std::int64_t(std::floor(p.y/detailSpacing)),std::int64_t(std::floor(p.z/detailSpacing))};
            auto found=detailCells.find(key);
            if(found==detailCells.end()||p.weight>points[found->second].weight)detailCells[key]=int(i);
        }
        std::vector<int> detailSeeds;for(const auto& entry:detailCells)detailSeeds.push_back(entry.second);
        std::sort(detailSeeds.begin(),detailSeeds.end());
        std::vector<Sheet> fitted(detailSeeds.size()*3);
        parallelChunks(detailSeeds.size(),[&](std::size_t begin,std::size_t end) {
            std::vector<int> neighbours;std::vector<float> squared;
            for(std::size_t i=begin;i<end;++i)for(int scale=0;scale<3;++scale) {
                const double r=radius*(scale==0?1./15.:(scale==1?.1:.2));
                tree.radiusSearch((*cloud)[detailSeeds[i]],r,neighbours,squared,256);
                fitSheet(points,neighbours,position(points[detailSeeds[i]]),r,fitted[i*3+scale],true,true);
            }
        });
        for(const auto& model:fitted)if(model.valid)details.push_back(model);
    }
    std::vector<int> seeds;seeds.reserve(cells.size());for(const auto& entry:cells)seeds.push_back(entry.second);
    std::sort(seeds.begin(),seeds.end());
    const int scales=c.reconstructionMultiscale?(c.reconstructionFineGuard?4:3):1;
    std::vector<Sheet> fitted(seeds.size()*scales);
    std::vector<Corner> fittedCorners(c.reconstructionCorners?seeds.size()*2:0);
    parallelChunks(seeds.size(),[&](std::size_t begin,std::size_t end) {
        std::vector<int> ids;std::vector<float> distances;
        for(std::size_t i=begin;i<end;++i) {
          for(int scale=0;scale<scales;++scale) {
            const double supportRadius=radius*(c.reconstructionMultiscale?(scale==0?.5:(scale==1?1.:(scale==2?1.5:1./3.))):1.);
            ids.clear();distances.clear();
            tree.radiusSearch((*cloud)[seeds[i]],supportRadius,ids,distances,c.reconstructionWideSupport?0:768);
            if(c.reconstructionWideSupport && ids.size()>768) {
                // PCL returns radius neighbours sorted by distance. A bounded
                // stratified sample spans the full radius without averaging
                // nearby thin surfaces or using progressively smoothed data.
                std::vector<int> sample;sample.reserve(768);
                for(std::size_t j=0;j<768;++j)sample.push_back(ids[j*(ids.size()-1)/767]);
                ids.swap(sample);
            }
            fitSheet(points,ids,position(points[seeds[i]]),supportRadius,fitted[i*scales+scale],c.reconstructionMultiscale);
            if(c.reconstructionCorners && scale<2)
                fitCorner(points,ids,position(points[seeds[i]]),supportRadius,fittedCorners[i*2+scale]);
          }
        }
    });
    std::vector<Sheet> models;auto centers=std::make_shared<Cloud>();
    for(const auto& m:fitted)if(m.valid) {models.push_back(m);centers->push_back(pcl::PointXYZ(float(m.origin.x()),float(m.origin.y()),float(m.origin.z())));}
    stats=Stats{};stats.models=stats.reconstructionModels=models.size();
    stats.detailModels=details.size();
    stats.layerModels=layers.size();
    std::vector<Corner> corners;auto cornerCenters=std::make_shared<Cloud>();
    for(const auto& m:fittedCorners)if(m.valid){corners.push_back(m);cornerCenters->push_back(pcl::PointXYZ(float(m.center.x()),float(m.center.y()),float(m.center.z())));}
    stats.cornerModels=corners.size();
    if(models.empty()&&corners.empty()&&details.empty()&&layers.empty()) {std::vector<Point> result;for(int id:core)result.push_back(points[id]);stats.unchanged=result.size();stats.reconstructionNoSupport=result.size();return result;}
    pcl::KdTreeFLANN<pcl::PointXYZ> modelTree;if(!models.empty())modelTree.setInputCloud(centers);
    auto detailCenters=std::make_shared<Cloud>();
    for(const auto& model:details)detailCenters->push_back(pcl::PointXYZ(float(model.origin.x()),float(model.origin.y()),float(model.origin.z())));
    pcl::KdTreeFLANN<pcl::PointXYZ> detailTree;if(!details.empty())detailTree.setInputCloud(detailCenters);
    pcl::KdTreeFLANN<pcl::PointXYZ> cornerTree;
    if(!corners.empty())cornerTree.setInputCloud(cornerCenters);
    auto layerCenters=std::make_shared<Cloud>();
    for(const auto& pair:layers)layerCenters->push_back(pcl::PointXYZ(float(pair.center.x()),float(pair.center.y()),float(pair.center.z())));
    pcl::KdTreeFLANN<pcl::PointXYZ> layerTree;if(!layers.empty())layerTree.setInputCloud(layerCenters);
    std::vector<Point> result(core.size());
    std::mutex statsMutex;
    Stats& combinedStats=stats;
    parallelChunks(core.size(),[&](std::size_t begin,std::size_t end) {
      Stats localStats;
      Stats& stats=localStats;
      std::vector<int> ids;std::vector<float> distances;
      for(std::size_t outputIndex=begin;outputIndex<end;++outputIndex) {
        const int id=core[outputIndex];
        Point out=points[id];const V p=position(out);
        if(!layers.empty()) {
            layerTree.radiusSearch(pcl::PointXYZ(out.x,out.y,out.z),radius*.2,ids,distances,48);
            struct Prediction {V n;double d,w,limit;};std::vector<Prediction> predictions;
            for(std::size_t j=0;j<ids.size();++j) {
                V n;double d,limit;const auto& pair=layers[ids[j]];
                if(layerPrediction(pair,p,n,d,limit))predictions.push_back({n,d,std::exp(-4*distances[j]/(pair.radius*pair.radius)),limit});
            }
            double best=0;int anchor=-1;
            for(std::size_t j=0;j<predictions.size();++j) {
                double score=0;int support=0;
                for(const auto& b:predictions){const double a=b.n.dot(predictions[j].n);if(std::abs(a)>.985&&std::abs(b.d/a-predictions[j].d)<.0015){score+=b.w;++support;}}
                if(support>=2&&score>best){best=score;anchor=int(j);}
            }
            if(anchor>=0) {
                const V n=predictions[anchor].n;double sum=0,d=0,limit=.006,competing=0;
                for(const auto& b:predictions) {
                    const double alignment=b.n.dot(n);if(std::abs(alignment)<.985)continue;
                    const double depth=b.d/alignment;
                    if(std::abs(depth-predictions[anchor].d)<.0015){sum+=b.w;d+=b.w*depth;limit=std::min(limit,b.limit);}
                    else if(std::abs(depth-predictions[anchor].d)>.003)competing+=b.w;
                }
                if(competing<best*.25) {
                    const double move=std::clamp(.8*d/sum,-limit,limit);
                    const V q=p-move*n;out.x=float(q.x());out.y=float(q.y());out.z=float(q.z());
                    if(std::abs(move)>.0001){++stats.corrected;++stats.layerCorrected;stats.displacementSum+=std::abs(move);stats.maxDisplacement=std::max(stats.maxDisplacement,std::abs(move));}
                    else ++stats.unchanged;
                    result[outputIndex]=out;continue;
                }
                ++stats.layerAmbiguous;
            }
        }
        if(!details.empty()) {
            detailTree.radiusSearch(pcl::PointXYZ(out.x,out.y,out.z),radius*.13,ids,distances,48);
            struct Prediction {V n;double d,w;};std::vector<Prediction> predictions;
            for(std::size_t j=0;j<ids.size();++j) {
                V n;double d;const auto& m=details[ids[j]];
                if(sheetPrediction(m,p,m.supportRadius,n,d)&&std::abs(d)<.008)
                    predictions.push_back({n,d,std::exp(-4*distances[j]/(m.supportRadius*m.supportRadius))});
            }
            double best=0;int anchor=-1;
            for(std::size_t j=0;j<predictions.size();++j) {
                double score=0;int support=0;
                for(const auto& b:predictions) {
                    const double alignment=b.n.dot(predictions[j].n);
                    if(std::abs(alignment)>.97 && std::abs(b.d/alignment-predictions[j].d)<.0025){score+=b.w;++support;}
                }
                if(support>=2&&score>best){best=score;anchor=int(j);}
            }
            if(anchor>=0) {
                const V n=predictions[anchor].n;double sum=0,d=0,competing=0;
                for(const auto& b:predictions) {
                    const double alignment=b.n.dot(n);
                    if(std::abs(alignment)<.97)continue;
                    const double depth=b.d/alignment;
                    if(std::abs(depth-predictions[anchor].d)<.0025){sum+=b.w;d+=b.w*depth;}
                    else if(std::abs(depth-predictions[anchor].d)>.004)competing+=b.w;
                }
                if(competing<best*.4) {
                    const double move=std::clamp(.8*d/sum,-.006,.006);
                    const V q=p-move*n;out.x=float(q.x());out.y=float(q.y());out.z=float(q.z());
                    if(std::abs(move)>.0001){++stats.corrected;++stats.detailCorrected;stats.displacementSum+=std::abs(move);stats.maxDisplacement=std::max(stats.maxDisplacement,std::abs(move));}
                    else ++stats.unchanged;
                    result[outputIndex]=out;continue;
                }
            }
        }
        if(!corners.empty()) {
            cornerTree.radiusSearch(pcl::PointXYZ(out.x,out.y,out.z),radius*.825,ids,distances,32);
            struct Candidate {V n;double d,w;};std::vector<Candidate> candidates;
            for(std::size_t j=0;j<ids.size();++j) {
                V n;double d;const auto& model=corners[ids[j]];
                if(cornerPrediction(model,p,n,d))candidates.push_back({n,d,std::exp(-4*distances[j]/(model.radius*model.radius))});
            }
            double best=0;int selected=-1;
            for(std::size_t j=0;j<candidates.size();++j) {
                double score=0;int support=0;
                for(const auto& b:candidates) {
                    const double alignment=b.n.dot(candidates[j].n);
                    if(std::abs(alignment)>.985 && std::abs(b.d/alignment-candidates[j].d)<.005){score+=b.w;++support;}
                }
                if(support>=2 && score>best){best=score;selected=int(j);}
            }
            if(selected>=0) {
                const V n=candidates[selected].n;double sum=0,d=0;
                for(const auto& b:candidates) {
                    const double alignment=b.n.dot(n);
                    if(std::abs(alignment)>.985 && std::abs(b.d/alignment-candidates[selected].d)<.005){sum+=b.w;d+=b.w*b.d/alignment;}
                }
                const double move=std::clamp(.8*d/sum,-.006,.006);
                const V q=p-move*n;out.x=float(q.x());out.y=float(q.y());out.z=float(q.z());
                if(std::abs(move)>.0001){++stats.corrected;++stats.cornerCorrected;stats.displacementSum+=std::abs(move);stats.maxDisplacement=std::max(stats.maxDisplacement,std::abs(move));}
                else ++stats.unchanged;
                result[outputIndex]=out;continue;
            }
        }
        ids.clear();distances.clear();
        if(!models.empty())modelTree.radiusSearch(pcl::PointXYZ(out.x,out.y,out.z),radius*.65*(c.reconstructionMultiscale?1.5:1.),ids,distances,c.reconstructionMultiscale?64:24);
        V direction=V::Zero();double sum=0,weighted=0,first=0;int count=0;bool conflict=false;
        if(c.reconstructionMultiscale) {
            struct Prediction {V n;double d,w;};
            std::vector<Prediction> predictions;
            for(std::size_t j=0;j<ids.size();++j) {
                const auto& m=models[ids[j]];V n;double d;
                if(!sheetPrediction(m,p,m.supportRadius,n,d)||std::abs(d)>c.rejectionDistance)continue;
                // Smaller models cannot dominate solely by fitting fewer points.
                const double w=std::exp(-4*distances[j]/(m.supportRadius*m.supportRadius));
                predictions.push_back({n,d,w});
            }
            double best=0;int anchor=-1;
            for(std::size_t j=0;j<predictions.size();++j) {
                double score=0;int support=0;
                for(const auto& b:predictions) {
                    const double alignment=b.n.dot(predictions[j].n);
                    if(std::abs(alignment)>.985&&std::abs(b.d/alignment-predictions[j].d)<.004) {score+=b.w;++support;}
                }
                if(support>=3&&score>best) {best=score;anchor=int(j);}
            }
            if(anchor>=0) {
                direction=predictions[anchor].n;first=predictions[anchor].d;
                double competing=0;
                for(const auto& b:predictions) {
                    const double alignment=b.n.dot(direction);
                    if(std::abs(alignment)<.985)continue;
                    const double d=b.d/alignment;
                    if(std::abs(d-first)<.004) {weighted+=b.w*d;sum+=b.w;++count;}
                    else if(std::abs(d-first)>.008)competing+=b.w;
                }
                // A coherent second layer remains ambiguous, while isolated
                // boundary models no longer veto every good wall prediction.
                if(competing>best*.6) {conflict=true;++stats.reconstructionDepthConflict;}
            }
        } else {
        for(std::size_t j=0;j<ids.size();++j) {
            const auto& m=models[ids[j]];V n;double d;
            if(!sheetPrediction(m,p,radius,n,d) || std::abs(d)>c.rejectionDistance)continue;
            if(count==0) {direction=n;first=d;}
            const double alignment=n.dot(direction);
            if(std::abs(alignment)<.985) {conflict=true;++stats.reconstructionNormalConflict;break;}
            d/=alignment;
            if(std::abs(d-first)>.004) {conflict=true;++stats.reconstructionDepthConflict;break;}
            const double w=std::exp(-4*distances[j]/(radius*radius))/std::max(.000009,m.sigma*m.sigma);
            weighted+=w*d;sum+=w;++count;
        }
        }
        if(!conflict && count>=3 && sum>0) {
            if(c.reconstructionFineGuard && c.reconstructionMultiscale && std::abs(weighted/sum)>.002) {
                double fineSum=0,fineDisplacement=0,firstFine=0;int preciseSupport=0;bool fineConflict=false;
                for(int modelId:ids) {
                    const auto& m=models[modelId];V n;double d;
                    if(m.supportRadius>radius*.35 || m.sigma>.002 ||
                       !sheetPrediction(m,p,m.supportRadius,n,d))continue;
                    const double alignment=n.dot(direction);
                    if(std::abs(alignment)<.985 || std::abs(d)>.005)continue;
                    d/=alignment;
                    if(preciseSupport==0)firstFine=d;
                    else if(std::abs(d-firstFine)>.003)fineConflict=true;
                    const double weight=1./std::max(.000001,m.sigma*m.sigma);
                    fineDisplacement+=weight*d;fineSum+=weight;++preciseSupport;
                }
                if(preciseSupport && !fineConflict) {
                    // Fine, low-noise local geometry takes precedence over a
                    // broad consensus that would flatten a resolved feature.
                    weighted=fineDisplacement;sum=fineSum;
                    ++stats.reconstructionProtected;
                }
            }
            const double displacement=std::clamp(c.reconstructionStrength*weighted/sum,
                -c.reconstructionMaxDisplacement,c.reconstructionMaxDisplacement);
            if(std::abs(displacement)>.006 && separateDepthComponent(p,direction,points,tree,c.reconstructionMultiscale)) {
                ++stats.unchanged;++stats.reconstructionAmbiguous;++stats.reconstructionProtected;result[outputIndex]=out;continue;
            }
            if(std::abs(c.reconstructionStrength*weighted/sum)>c.reconstructionMaxDisplacement)++stats.reconstructionLimited;
            const V q=p-displacement*direction;
            out.x=float(q.x());out.y=float(q.y());out.z=float(q.z());
            if(std::abs(displacement)>.0001) {++stats.corrected;stats.displacementSum+=std::abs(displacement);stats.maxDisplacement=std::max(stats.maxDisplacement,std::abs(displacement));}
            else ++stats.unchanged;
        } else {++stats.unchanged;if(conflict)++stats.reconstructionAmbiguous;else ++stats.reconstructionNoSupport;}
        result[outputIndex]=out;
      }
      std::lock_guard<std::mutex> lock(statsMutex);
      combinedStats.add(localStats);
    });
    return result;
}
}  // namespace

void Stats::add(const Stats& s) {
    layerModels+=s.layerModels;layerCorrected+=s.layerCorrected;layerAmbiguous+=s.layerAmbiguous;
    detailModels+=s.detailModels;detailCorrected+=s.detailCorrected;
    cornerModels+=s.cornerModels;cornerCorrected+=s.cornerCorrected;
    models += s.models; corrected += s.corrected; rejected += s.rejected;
    unchanged += s.unchanged; displacementSum += s.displacementSum;
    planarModels += s.planarModels; adaptiveCorrected += s.adaptiveCorrected;
    consensusCorrected += s.consensusCorrected;
    reconstructionModels += s.reconstructionModels;
    reconstructionAmbiguous += s.reconstructionAmbiguous;
    reconstructionNoSupport += s.reconstructionNoSupport;
    reconstructionNormalConflict += s.reconstructionNormalConflict;
    reconstructionDepthConflict += s.reconstructionDepthConflict;
    reconstructionProtected += s.reconstructionProtected;
    reconstructionLimited += s.reconstructionLimited;
    maxDisplacement = std::max(maxDisplacement, s.maxDisplacement);
}

std::vector<Point> fuse(const std::vector<Point>& points, const std::vector<int>& indices,
                        const Config& c, Stats& stats) {
    if(c.reconstructSurface) {
        if(!std::isfinite(c.reconstructionRadius) || c.reconstructionRadius<.12 || c.reconstructionRadius>.5)
            throw std::runtime_error("invalid surface reconstruction radius");
        if(!std::isfinite(c.reconstructionMaxDisplacement) || c.reconstructionMaxDisplacement<=0 ||
           !std::isfinite(c.rejectionDistance) || c.rejectionDistance<c.reconstructionMaxDisplacement ||
           !std::isfinite(c.reconstructionStrength) || c.reconstructionStrength<=0 || c.reconstructionStrength>1)
            throw std::runtime_error("invalid surface reconstruction displacement or strength");
        if(points.empty() || indices.empty()) {stats=Stats{};return {};}
        return reconstructSheets(points,indices,c,stats);
    }
    if (!std::isfinite(c.radius) || !std::isfinite(c.modelVoxel) ||
        !std::isfinite(c.maxDisplacement) || !std::isfinite(c.rejectionDistance) ||
        !std::isfinite(c.strength) || c.strength <= 0.0 || c.strength > 1.0 ||
        c.radius <= 0 || c.modelVoxel <= 0 || c.radius < 3 * c.modelVoxel ||
        c.maxDisplacement <= 0 || c.rejectionDistance < c.maxDisplacement ||
        c.minNeighbors < 8 || c.maxNeighbors < c.minNeighbors) {
        throw std::runtime_error("invalid robust surface fusion parameters");
    }
    stats = Stats{};
    std::unordered_map<Key, Seed, Hash> buckets;
    buckets.reserve(points.size() / 4 + 1);
    for (const auto& point : points) {
        const V p = position(point);
        if (!p.allFinite()) continue;
        const Key key{static_cast<std::int64_t>(std::floor(p.x() / c.modelVoxel)),
                      static_cast<std::int64_t>(std::floor(p.y() / c.modelVoxel)),
                      static_cast<std::int64_t>(std::floor(p.z() / c.modelVoxel))};
        auto& s = buckets[key];
        const V view = viewing(point);
        if (view.norm() > 0.2) {
            if (s.firstView.squaredNorm() < 0.5) s.firstView = view.normalized();
            else if (s.firstView.dot(view.normalized()) < -0.25) s.ambiguous = true;
        }
        const double w = std::clamp(static_cast<double>(point.weight), 0.01, 1000000.0);
        s.p += w * p; s.view += w * viewing(point); s.weight += w;
    }
    // Sorting makes output independent of unordered_map layout and tile order.
    std::vector<std::pair<Key, Seed>> ordered(buckets.begin(), buckets.end());
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
        if (a.first.x != b.first.x) return a.first.x < b.first.x;
        if (a.first.y != b.first.y) return a.first.y < b.first.y;
        return a.first.z < b.first.z;
    });
    std::unordered_set<Key, Hash> ambiguousCells;
    for (const auto& entry : ordered) if (entry.second.ambiguous) ambiguousCells.insert(entry.first);
    buckets.clear(); buckets.rehash(0);
    std::vector<Seed> seeds; seeds.reserve(ordered.size());
    auto cloud = std::make_shared<Cloud>(); cloud->reserve(ordered.size());
    for (auto& entry : ordered) {
        auto& s = entry.second; s.p /= s.weight; s.view /= s.weight;
        cloud->push_back(pcl::PointXYZ(static_cast<float>(s.p.x()), static_cast<float>(s.p.y()), static_cast<float>(s.p.z())));
        seeds.push_back(s);
    }
    ordered.clear(); ordered.shrink_to_fit();
    std::vector<Model> models;
    auto modelCloud = std::make_shared<Cloud>();
    if (seeds.size() >= static_cast<std::size_t>(c.minNeighbors)) {
        pcl::KdTreeFLANN<pcl::PointXYZ> tree; tree.setInputCloud(cloud);
        // A quadratic can approximate a crease surprisingly well. Detect
        // abrupt normal changes at a smaller scale before fitting it, so a
        // smooth polynomial cannot round a sharp corner into a false surface.
        parallelChunks(seeds.size(), [&](std::size_t begin, std::size_t end) {
          std::vector<int> neighbours; std::vector<float> distance;
          for (std::size_t i = begin; i < end; ++i) {
            neighbours.clear(); distance.clear();
            tree.radiusSearch((*cloud)[i], 0.75 * c.radius, neighbours, distance, 80);
            if (neighbours.size() < 8) continue;
            V mean = V::Zero();
            for (const int id : neighbours) mean += seeds[static_cast<std::size_t>(id)].p;
            mean /= static_cast<double>(neighbours.size());
            Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
            for (const int id : neighbours) {
                const V d = seeds[static_cast<std::size_t>(id)].p - mean;
                covariance.noalias() += d * d.transpose();
            }
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(covariance);
            if (eigen.info() == Eigen::Success && eigen.eigenvalues()[1] > 1e-6 &&
                eigen.eigenvalues()[0] < 0.18 * eigen.eigenvalues()[1] &&
                eigen.eigenvalues()[1] > 0.18 * eigen.eigenvalues()[2]) {
                seeds[i].normal = eigen.eigenvectors().col(0);
            }
          }
        });
        std::vector<Model> fitted(seeds.size());
        std::vector<std::uint8_t> valid(seeds.size());
        parallelChunks(seeds.size(), [&](std::size_t begin, std::size_t end) {
          std::vector<int> neighbours; std::vector<float> distance;
          for (std::size_t i = begin; i < end; ++i) {
            neighbours.clear(); distance.clear();
            tree.radiusSearch((*cloud)[i], c.radius, neighbours, distance, static_cast<unsigned int>(c.maxNeighbors));
            valid[i] = fit(seeds[i], seeds, neighbours, c, fitted[i]) ? 1 : 0;
          }
        });
        for (std::size_t i = 0; i < seeds.size(); ++i) {
            if (valid[i]) { models.push_back(fitted[i]); modelCloud->push_back((*cloud)[i]); }
        }
    }
    stats.models = models.size();
    for (const auto& m : models) if (m.planar) ++stats.planarModels;
    std::unordered_map<Key, V, Hash> queryNormals;
    queryNormals.reserve(seeds.size());
    for (const auto& seed : seeds) {
        const Key key{static_cast<std::int64_t>(std::floor(seed.p.x() / c.modelVoxel)),
                      static_cast<std::int64_t>(std::floor(seed.p.y() / c.modelVoxel)),
                      static_cast<std::int64_t>(std::floor(seed.p.z() / c.modelVoxel))};
        queryNormals[key] = seed.normal;
    }
    pcl::KdTreeFLANN<pcl::PointXYZ> modelTree;
    if (!models.empty()) modelTree.setInputCloud(modelCloud);
    auto originalCloud = std::make_shared<Cloud>();
    pcl::KdTreeFLANN<pcl::PointXYZ> originalTree;
    if (c.cleanup) {
        originalCloud->reserve(points.size());
        for (const Point& p : points) originalCloud->push_back(pcl::PointXYZ(p.x, p.y, p.z));
        if (!originalCloud->empty()) originalTree.setInputCloud(originalCloud);
    }
    std::vector<Point> result; result.reserve(indices.size());
    std::vector<int> nearest(16); std::vector<float> distance(16);
    for (const int index : indices) {
        if (index < 0 || static_cast<std::size_t>(index) >= points.size()) continue;
        Point point = points[static_cast<std::size_t>(index)];
        const V p = position(point), view = viewing(point);
        const Key key{static_cast<std::int64_t>(std::floor(p.x() / c.modelVoxel)),
                      static_cast<std::int64_t>(std::floor(p.y() / c.modelVoxel)),
                      static_cast<std::int64_t>(std::floor(p.z() / c.modelVoxel))};
        // A mixed-view cell can contain both a real thin surface and stray
        // returns. In cleanup mode, try a model with the point's own view
        // before preserving it; fitting still excludes mixed-view seeds.
        if (view.norm() < 0.2 || (!c.cleanup && ambiguousCells.find(key) != ambiguousCells.end())) {
            ++stats.unchanged; result.push_back(point); continue;
        }
        const auto queryNormal = queryNormals.find(key);
        V correction = V::Zero(); bool found = false, reject = false, adaptive = false, consensus = false;
        if (!models.empty()) {
            const int count = modelTree.nearestKSearch(pcl::PointXYZ(point.x, point.y, point.z),
                static_cast<int>(std::min<std::size_t>(16, models.size())), nearest, distance);
            bool conflictingFaces = false;
            const bool knownNormal = queryNormal != queryNormals.end() && queryNormal->second.squaredNorm() > .5;
            // Undefined local normals occur at edges, tiny tubes and sparse
            // features. Keep their measured coordinates in conservative mode.
            // A distant, smooth model is not evidence of their true shape.
            if (!c.cleanup && !knownNormal) {
                ++stats.unchanged; result.push_back(point); continue;
            }
            // Protect both faces near a crease, including points whose own
            // normal is known. A polynomial must not round their intersection.
            if (!c.cleanup && count > 0) {
                const V reference = models[static_cast<std::size_t>(nearest[0])].normal;
                for(int j=1;j<count && distance[static_cast<std::size_t>(j)]<.6*c.radius*c.radius;++j) {
                    if(std::abs(reference.dot(models[static_cast<std::size_t>(nearest[j])].normal)) < .94) {
                        conflictingFaces = true;break;
                    }
                }
            }
            if(conflictingFaces) {++stats.unchanged;result.push_back(point);continue;}
            for (int j = 0; j < count; ++j) {
                if (distance[static_cast<std::size_t>(j)] > c.radius * c.radius) break;
                const auto& m = models[static_cast<std::size_t>(nearest[static_cast<std::size_t>(j)])];
                if (view.norm() > 0.2 && m.view.norm() > 0.2 && view.normalized().dot(m.view) < -0.25) continue;
                const V d = p - m.center;
                const double x = d.dot(m.u) / c.radius, y = d.dot(m.v) / c.radius;
                // Interpolation only: preserve boundaries instead of extending
                // a fitted sheet into unobserved regions or adjacent objects.
                constexpr double margin = 0.06;
                if (x < m.minU + margin || x > m.maxU - margin ||
                    y < m.minV + margin || y > m.maxV - margin) continue;
                const double residual = d.dot(m.normal) - basis(x, y).dot(m.coefficients);
                // Conservative colour-map smoothing must never classify a
                // nearby separate feature as an outlier of this sheet. Try
                // another model; if none agrees, retain the original point.
                if (!c.cleanup && std::abs(residual) > c.maxDisplacement) continue;
                const double dx = (m.coefficients[1] + 2 * x * m.coefficients[3] + y * m.coefficients[4]) / c.radius;
                const double dy = (m.coefficients[2] + x * m.coefficients[4] + 2 * y * m.coefficients[5]) / c.radius;
                if (dx * dx + dy * dy > 1.0) continue;
                const V gradient = m.normal - dx * m.u - dy * m.v;
                if (queryNormal != queryNormals.end() && queryNormal->second.squaredNorm() > .5 &&
                    std::abs(gradient.normalized().dot(queryNormal->second)) < .95) continue;
                double strength = c.strength;
                // Do not increase smoothing solely because one model calls
                // a patch flat. Check nearby model predictions
                // at this query, and veto conflicting surfaces or curvature.
                if (c.adaptivePlanar && m.planar && m.support >= 32 && m.sigma <= .008) {
                    int agreeing = 0; bool conflict = false;
                    const V target = p - residual * gradient / gradient.squaredNorm();
                    for (int k = 0; k < count; ++k) {
                        if (distance[static_cast<std::size_t>(k)] > .36 * c.radius * c.radius) break;
                        const auto& other = models[static_cast<std::size_t>(nearest[k])];
                        const V offset = target - other.center;
                        const double ox = offset.dot(other.u) / c.radius;
                        const double oy = offset.dot(other.v) / c.radius;
                        if (ox < other.minU + margin || ox > other.maxU - margin ||
                            oy < other.minV + margin || oy > other.maxV - margin) continue;
                        if (std::abs(gradient.normalized().dot(other.normal)) < .985 ||
                            std::abs(offset.dot(other.normal) - basis(ox, oy).dot(other.coefficients)) > .0025) {
                            conflict = true; break;
                        }
                        if (other.planar && other.support >= 32) ++agreeing;
                    }
                    if (!conflict && agreeing >= 3) { strength = std::max(strength, .65); adaptive = true; }
                }
                double normalDisplacement = residual / gradient.norm();
                if (c.modelConsensus && !c.cleanup) {
                    // Blend compatible local predictions, not neighbouring
                    // XYZ coordinates. This reduces nearest-model switching
                    // while leaving tangential detail and distinct sheets intact.
                    const V direction = gradient.normalized();
                    double sum = 0, weighted = 0;
                    int support = 0; bool conflict = false;
                    for (int k = 0; k < count; ++k) {
                        if (distance[static_cast<std::size_t>(k)] > .36 * c.radius * c.radius) break;
                        const auto& other = models[static_cast<std::size_t>(nearest[k])];
                        if (other.view.norm() > .2 && view.normalized().dot(other.view) < -.25) continue;
                        const V offset = p - other.center;
                        const double ox = offset.dot(other.u) / c.radius;
                        const double oy = offset.dot(other.v) / c.radius;
                        if (ox < other.minU + margin || ox > other.maxU - margin ||
                            oy < other.minV + margin || oy > other.maxV - margin) continue;
                        const double odx = (other.coefficients[1]+2*ox*other.coefficients[3]+oy*other.coefficients[4])/c.radius;
                        const double ody = (other.coefficients[2]+ox*other.coefficients[4]+2*oy*other.coefficients[5])/c.radius;
                        V g = other.normal - odx*other.u - ody*other.v;
                        const double alignment = g.normalized().dot(direction);
                        if (std::abs(alignment) < .995) { conflict = true; break; }
                        const double displacement = (offset.dot(other.normal)-basis(ox,oy).dot(other.coefficients))/g.dot(direction);
                        if (std::abs(displacement-normalDisplacement) > .004) { conflict = true; break; }
                        const double weight = std::exp(-4*distance[static_cast<std::size_t>(k)]/(c.radius*c.radius)) /
                            std::max(.000004, other.sigma*other.sigma);
                        sum += weight; weighted += weight*displacement; ++support;
                    }
                    if (!conflict && support >= 3 && sum > 0) {
                        normalDisplacement = weighted/sum; consensus = true;
                    }
                }
                correction = strength * normalDisplacement * gradient.normalized();
                if (adaptive && correction.norm() > .008) correction *= .008 / correction.norm();
                const double rejection = c.cleanup ? std::min(c.rejectionDistance, std::max(0.012, 3.0 * m.sigma)) : c.rejectionDistance;
                reject = c.cleanup && std::abs(residual) > rejection && m.support >= 24;
                found = true; break;
            }
        }
        if (c.cleanup && !found && !coherentStructure(p, points, originalTree)) reject = true;
        if (reject) { ++stats.rejected; continue; }
        if (found && correction.norm() > 0.0001) {
            const double magnitude = correction.norm();
            if (magnitude > c.maxDisplacement) correction *= c.maxDisplacement / magnitude;
            const V corrected = p - correction;
            point.x = static_cast<float>(corrected.x()); point.y = static_cast<float>(corrected.y()); point.z = static_cast<float>(corrected.z());
            ++stats.corrected; stats.displacementSum += correction.norm();
            if (adaptive) ++stats.adaptiveCorrected;
            if (consensus) ++stats.consensusCorrected;
            stats.maxDisplacement = std::max(stats.maxDisplacement, correction.norm());
        } else { ++stats.unchanged; }
        result.push_back(point);
    }
    return result;
}
}  // namespace offline_surface
