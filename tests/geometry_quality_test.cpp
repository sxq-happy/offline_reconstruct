#include "../src/fast_lio_offline.cpp"
#include "../src/surface_fusion.h"
#include <iostream>
#include <random>

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* label) {
        std::cout << (ok ? "PASS: " : "FAIL: ") << label << '\n';
        if (!ok) ++failures;
    };
    using namespace offline_lio;
    {
        PlaneMap map(.5,.0025,100,8,false,12);
        std::vector<Eigen::Vector3d> wall;
        for(int i=0;i<20;++i)for(int j=0;j<20;++j)wall.emplace_back(i*.05,j*.05,.2);
        map.update(wall);Plane plane;double residual=0;
        check(map.nearestPlane(Eigen::Vector3d(.4,.4,.22),plane,residual,.08) &&
              std::abs(std::abs(residual)-.02)<1e-10,
              "nearest-return map recovers a planar surface without projecting measurements");
        PlaneMap line(.5,.0025,100,8,false,12);std::vector<Eigen::Vector3d> points;
        for(int i=0;i<30;++i)points.emplace_back(i*.05,0,0);
        line.update(points);
        check(!line.nearestPlane(Eigen::Vector3d(.5,.01,0),plane,residual,.08),
              "nearest-return plane fit rejects a collinear neighbourhood");
        map.clear();check(!map.nearestPlane(Eigen::Vector3d(.4,.4,.22),plane,residual,.08),
              "clearing nearest-return map invalidates its search index");
    }
    {
        const Eigen::Vector3d angle(.31,-.24,.17);
        const Eigen::Matrix3d rotation=expSo3(angle);
        const Eigen::Matrix3d jacobian=inverseRightJacobian(angle);
        Eigen::Matrix3d numerical;
        for(int axis=0;axis<3;++axis) {
            Eigen::Vector3d d=Eigen::Vector3d::Zero();d[axis]=1e-7;
            numerical.col(axis)=(logSo3(rotation*expSo3(d))-logSo3(rotation*expSo3(-d)))/2e-7;
        }
        check((jacobian-numerical).norm()<1e-8 &&
              (inverseRightJacobian(Eigen::Vector3d::Zero())-Eigen::Matrix3d::Identity()).norm()==0,
              "right-increment SO3 prior Jacobian matches finite differences and zero limit");
    }
    {
        constexpr std::int64_t epoch = 1788795969193849151LL;
        Config config;
        config.stationary_begin_ns = epoch;
        config.stationary_end_ns = epoch + 10000000000LL;
        config.lidar_to_imu_translation = Eigen::Vector3d(.04, -.02, .08);
        config.lidar_to_imu_rotation =
            Eigen::AngleAxisd(.2, Eigen::Vector3d::UnitY()).toRotationMatrix();
        std::vector<ImuSample> imu;
        for (int i = 0; i <= 2400; ++i)
            imu.push_back({epoch + i * 5000000LL, Eigen::Vector3d(0, 0, .01),
                           Eigen::Vector3d(0, 0, 9.80665)});
        std::vector<LidarPoint> raw;
        for (int i = 0; i < 120; ++i)
            raw.push_back({Eigen::Vector3d(2, .001 * i, .3),
                           static_cast<std::uint32_t>(i * 100000000ULL / 119)});
        FastLioOffline locked(imu, config);
        const auto prefix = locked.process(epoch - 100000000LL, epoch, raw);
        check(!prefix.usable && prefix.reason == "before_validated_startup_window",
              "moving prefix before validated initialization is excluded");
        const auto still = locked.process(epoch, epoch + 100000000LL, raw);
        bool fixedMotion = !still.motion.empty();
        for (const auto& knot : still.motion)
            fixedMotion &= knot.world_from_imu_translation.norm() == 0 &&
                (knot.world_from_imu_rotation - Eigen::Matrix3d::Identity()).norm() == 0;
        double deskewError = 0;
        for (std::size_t i = 0; i < raw.size(); ++i)
            deskewError = std::max(deskewError,
                (still.deskewed_points[i].cast<double>() - raw[i].position).norm());
        check(still.usable && still.stationary_locked && fixedMotion && deskewError < 1e-6 &&
              (still.world_from_lidar.block<3,1>(0,3) - config.lidar_to_imu_translation).norm() < 1e-12 &&
              (still.world_from_lidar.block<3,3>(0,0) - config.lidar_to_imu_rotation).norm() < 1e-12,
              "static pose, deskew and nonzero sensor lever arm stay consistent");
        const auto crossing = locked.process(epoch + 9950000000LL, epoch + 10050000000LL, raw);
        bool exactBoundary = false;
        for (const auto& knot : crossing.motion)
            if (knot.stamp_ns == config.stationary_end_ns)
                exactBoundary = knot.world_from_imu_translation.norm() == 0 &&
                    (knot.world_from_imu_rotation - Eigen::Matrix3d::Identity()).norm() == 0;
        const Eigen::Matrix3d expected =
            Eigen::AngleAxisd(.0005, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        check(crossing.usable && !crossing.stationary_locked && exactBoundary &&
              (crossing.motion.back().world_from_imu_rotation - expected).norm() < 1e-10,
              "sweep crossing static end resumes IMU integration at the exact boundary");
        const auto slow = locked.process(epoch + 10050000000LL, epoch + 10150000000LL, raw);
        check(slow.usable && !slow.stationary_locked &&
              Eigen::AngleAxisd(slow.motion.back().world_from_imu_rotation).angle() > .0014,
              "slow post-initialization motion below the old gate is not frozen");
        config.stationary_end_ns = config.stationary_begin_ns;
        FastLioOffline invalid(imu, config);
        const auto normal = invalid.process(epoch, epoch + 100000000LL, raw);
        check(normal.usable && !normal.stationary_locked &&
              Eigen::AngleAxisd(normal.motion.back().world_from_imu_rotation).angle() > .0009,
              "invalid or disabled interval keeps ordinary motion propagation");
    }
    // Both faces lie inside a single registration voxel. A centroid creates
    // an artificial point in the empty space between them.
    std::vector<Eigen::Vector3f> corner{{.002f,.01f,.04f},{.04f,.01f,.002f}};
    const auto sampled = voxelDownsample(corner,.05);
    check(sampled.size()==1 && std::min(std::abs(sampled[0].x()-.002),
          std::abs(sampled[0].z()-.002)) < 1e-6,
          "registration sampler retains an actual return at a corner");
    PlaneMap lineMap(.5,.0025,100,8);
    std::vector<Eigen::Vector3d> line;
    for(int i=0;i<80;++i) line.emplace_back(.02+i*.005,.12,.12);
    lineMap.update(line);
    check(lineMap.validPlaneCount()==0,"collinear returns cannot define a registration plane");
    {
        // A nearby observed patch must beat the infinite extrapolation of
        // a remote patch whose normal residual happens to be exactly zero.
        std::vector<Eigen::Vector3d> patches;
        for(int x=0;x<10;++x)for(int y=0;y<10;++y) {
            patches.emplace_back(.1+.03*x,.1+.03*y,.20);
            patches.emplace_back(.6+.03*x,.1+.03*y,.22);
        }
        PlaneMap legacy(.5,.0025,100,8),bounded(.5,.0025,100,8,true);
        legacy.update(patches);bounded.update(patches);
        Plane oldPlane,newPlane;double oldError=0,newError=0;
        const Eigen::Vector3d query(.60,.25,.20);
        const bool oldFound=legacy.nearestPlane(query,oldPlane,oldError,.08);
        const bool newFound=bounded.nearestPlane(query,newPlane,newError,.08);
        check(oldFound && newFound && oldPlane.center.x()<.5 && newPlane.center.x()>.5 &&
              std::abs(std::abs(newError)-.02)<1e-8,
              "bounded association does not extrapolate a distant parallel patch");
    }
    // A rejected correction must preserve every propagated state component,
    // including the covariance used by the next scan's inertial prediction.
    PlaneMap updateMap(.5,.0025,100,8);
    std::vector<Eigen::Vector3d> updatePoints;
    for(int x=0;x<30;++x) for(int y=0;y<30;++y)
        updatePoints.emplace_back(.02+.014*x,.02+.014*y,.2);
    updateMap.update(updatePoints);
    State initial;initial.position.z()=.04;
    initial.velocity=Eigen::Vector3d(.1,.2,.3);
    State rejectedState=initial;Config updateConfig;updateConfig.max_iterations=1;
    double fitness=0,rmse=0;std::size_t effective=0;
    const bool acceptedBad=updateStateFromPlanes(rejectedState,updatePoints,updateMap,updateConfig,
                                                .15,1.01,.12,fitness,rmse,effective);
    check(!acceptedBad && stateDifference(rejectedState,initial).norm()==0 &&
          (rejectedState.covariance-initial.covariance).norm()==0,
          "failed final acceptance leaves position, biases and covariance intact");
    State corrected=initial;
    const bool acceptedGood=updateStateFromPlanes(corrected,updatePoints,updateMap,updateConfig,
                                                 .15,.5,.12,fitness,rmse,effective);
    double measuredError=0;std::size_t measuredCount=0;
    for(const auto& q:updatePoints) {
        Plane plane;double error=0;
        const Eigen::Vector3d world=corrected.rotation*q+corrected.position;
        if(updateMap.nearestPlane(world,plane,error,.15)) {measuredError+=error*error;++measuredCount;}
    }
    const double measuredRmse=measuredCount ? std::sqrt(measuredError/measuredCount) : 1.;
    check(acceptedGood && measuredCount==effective && std::abs(measuredRmse-rmse)<1e-10 && rmse<.01,
          "reported residual is recomputed after the final pose step");
    // A long crease formerly passed smallest/largest eigenvalue ratio even
    // when the middle eigenvalue showed two unresolved faces.
    PlaneMap cornerMap(.5,.0025,100,8);
    std::vector<Eigen::Vector3d> faces;
    for(int y=0;y<25;++y) for(int t=1;t<9;++t) {
        faces.emplace_back(.012+t*.009,.015+y*.018,.012);
        faces.emplace_back(.012,.015+y*.018,.012+t*.009);
    }
    cornerMap.update(faces);
    Plane p;double residual=0;
    const bool found=cornerMap.nearestPlane(Eigen::Vector3d(.05,.22,.012),p,residual,.05);
    check(!found || std::max(std::abs(p.normal.x()),std::abs(p.normal.z()))>.97,
          "mixed corner voxel cannot create a diagonal registration plane");
    // Rotation, uneven densities and millimetre noise defeat axis-aligned
    // ideal-only tests. Compare to each point's true face, not the fitted one.
    using P = offline_surface::Point;
    const Eigen::Matrix3d R=(Eigen::AngleAxisd(.37,Eigen::Vector3d::UnitX())*
                            Eigen::AngleAxisd(.61,Eigen::Vector3d::UnitZ())).toRotationMatrix();
    const Eigen::Vector3d T(.013,.027,.019);
    std::mt19937 rng(42);std::normal_distribution<double> noise(0,.003);
    std::vector<P> points;std::vector<int> ids;std::vector<int> face;
    for(int side=0;side<2;++side) for(int y=-32;y<=32;++y) for(int x=0;x<=45;++x) {
        if(side && (x+y+100)%3==0) continue;
        Eigen::Vector3d q(side ? noise(rng) : .007*x,.007*y,side ? .007*x : noise(rng));
        q=R*q+T;const Eigen::Vector3d v=R*Eigen::Vector3d(-.70710678,0,.70710678);
        points.push_back({float(q.x()),float(q.y()),float(q.z()),200,200,200,4,1,
                          float(v.x()),float(v.y()),float(v.z())});
        if(x<=10 && std::abs(y)<20) {ids.push_back(int(points.size()-1));face.push_back(side);}
    }
    offline_surface::Config c;c.cleanup=false;offline_surface::Stats stats;
    const auto output=offline_surface::fuse(points,ids,c,stats);
    double before=0,after=0,maxMove=0;
    for(std::size_t i=0;i<output.size();++i) {
        const auto& a=points[ids[i]];const auto& b=output[i];
        const Eigen::Vector3d qa=R.transpose()*(Eigen::Vector3d(a.x,a.y,a.z)-T);
        const Eigen::Vector3d qb=R.transpose()*(Eigen::Vector3d(b.x,b.y,b.z)-T);
        const int axis=face[i] ? 0 : 2;before+=qa[axis]*qa[axis];after+=qb[axis]*qb[axis];
        maxMove=std::max(maxMove,(qa-qb).norm());
    }
    std::cout << "rotated crease RMS before=" << std::sqrt(before/ids.size())
              << " after=" << std::sqrt(after/ids.size()) << " max_move=" << maxMove << '\n';
    check(output.size()==ids.size() && after<=before*1.10 && maxMove<.012,
          "noisy rotated crease is not rounded or displaced into another face");
    // Every point on a narrow tube can have a plausible neighbouring plane;
    // the denoiser must preserve the tube rather than flattening its crest.
    points.clear(); ids.clear();
    constexpr double radius=.018;
    for(int y=-30;y<=30;++y) for(int angle=0;angle<40;++angle) {
        const double theta=angle*6.283185307179586/40;
        const Eigen::Vector3d q=R*Eigen::Vector3d(radius*std::cos(theta),y*.007,radius*std::sin(theta))+T;
        const Eigen::Vector3d v=R*Eigen::Vector3d(std::cos(theta),0,std::sin(theta));
        points.push_back({float(q.x()),float(q.y()),float(q.z()),200,200,200,3,1,
                          float(v.x()),float(v.y()),float(v.z())});
        ids.push_back(int(points.size()-1));
    }
    const auto tube=offline_surface::fuse(points,ids,c,stats);
    double maxRadiusError=0;
    for(const auto& p:tube) {
        const Eigen::Vector3d q=R.transpose()*(Eigen::Vector3d(p.x,p.y,p.z)-T);
        maxRadiusError=std::max(maxRadiusError,std::abs(std::hypot(q.x(),q.z())-radius));
    }
    check(tube.size()==points.size() && maxRadiusError<.002,
          "small rotated tube keeps its measured radius");
    // Compare against known geometry, including a shallow curved surface
    // that must not be mistaken for a flat wall by the model selector.
    for (bool curved : {false, true}) {
        points.clear(); ids.clear();
        std::vector<Eigen::Vector3d> truth;
        for (int x=-45;x<=45;++x) for (int y=-45;y<=45;++y) {
            const double px=x*.007, py=y*.007;
            const double z=curved ? .7*px*px : 0.;
            const Eigen::Vector3d q=R*Eigen::Vector3d(px,py,z+noise(rng))+T;
            const Eigen::Vector3d v=R*Eigen::Vector3d(0,0,1);
            points.push_back({float(q.x()),float(q.y()),float(q.z()),200,200,200,4,1,
                              float(v.x()),float(v.y()),float(v.z())});
            if (std::abs(x)<28 && std::abs(y)<28) ids.push_back(int(points.size()-1));
        }
        auto legacyConfig=c; legacyConfig.adaptivePlanar=false;
        const auto legacy=offline_surface::fuse(points,ids,legacyConfig,stats);
        const auto adaptive=offline_surface::fuse(points,ids,c,stats);
        auto singleModelConfig=c; singleModelConfig.modelConsensus=false;
        const auto single=offline_surface::fuse(points,ids,singleModelConfig,stats);
        const auto consensusOutput=offline_surface::fuse(points,ids,c,stats);
        double singleError=0, consensusError=0;
        for(std::size_t i=0;i<single.size();++i) {
            const auto error=[&](const P& p) {
                const Eigen::Vector3d q=R.transpose()*(Eigen::Vector3d(p.x,p.y,p.z)-T);
                return q.z()-(curved?.7*q.x()*q.x():0.);
            };
            singleError+=std::pow(error(single[i]),2);
            consensusError+=std::pow(error(consensusOutput[i]),2);
        }
        std::cout << "consensus RMS="<<std::sqrt(consensusError/ids.size())
                  <<" single-model="<<std::sqrt(singleError/ids.size())<<'\n';
        check(consensusError<=singleError*1.03,"model consensus does not damage known plane or curve");
        double legacyError=0, adaptiveError=0, bias=0, maxMove=0;
        for(std::size_t i=0;i<adaptive.size();++i) {
            const auto local=[&](const P& p) -> Eigen::Vector3d {
                return R.transpose()*(Eigen::Vector3d(p.x,p.y,p.z)-T);
            };
            const auto a=local(legacy[i]), b=local(adaptive[i]);
            const double ea=a.z()-(curved ? .7*a.x()*a.x() : 0.);
            const double eb=b.z()-(curved ? .7*b.x()*b.x() : 0.);
            legacyError+=ea*ea; adaptiveError+=eb*eb; bias+=eb;
            maxMove=std::max(maxMove,(b-local(points[ids[i]])).norm());
        }
        std::cout << (curved?"shallow curve":"flat wall") << " RMS legacy="
                  <<std::sqrt(legacyError/ids.size())<<" adaptive="<<std::sqrt(adaptiveError/ids.size())
                  <<" bias="<<bias/ids.size()<<" enhanced="<<stats.adaptiveCorrected<<'\n';
        check(adaptive.size()==ids.size() && std::abs(bias/ids.size())<.0005 && maxMove<=.0081 &&
              adaptiveError<legacyError*(curved?1.10:.85),
              curved?"shallow curvature is retained without systematic flattening":"planar denoising reduces known noise without moving the wall");
    }
    return failures ? 1 : 0;
}
