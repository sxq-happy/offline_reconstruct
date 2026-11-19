#include "rgb_refinement.h"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_set>
#if defined(OFFLINE_HAVE_CERES)
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#endif

namespace offline_rgb {
namespace {
constexpr double pi=3.14159265358979323846;
double sample(const std::vector<float>& pixels,int w,int h,double x,double y) {
    if(!std::isfinite(x)||!std::isfinite(y)||x<1||y<1||x>=w-2||y>=h-2)
        return std::numeric_limits<double>::quiet_NaN();
    const int ix=static_cast<int>(x),iy=static_cast<int>(y);
    const double dx=x-ix,dy=y-iy;
    return (1-dy)*((1-dx)*pixels[iy*w+ix]+dx*pixels[iy*w+ix+1])+
        dy*((1-dx)*pixels[(iy+1)*w+ix]+dx*pixels[(iy+1)*w+ix+1]);
}
enum Partition {Training=0,Tuning=1,Audit=2};
struct Observation {int a{},b{};Eigen::Vector3d world;Partition partition{};};
struct State {std::array<double,6> pose{};std::array<double,2> light{};};
struct Pyramid {
    std::array<std::vector<float>,3> pixels;
    std::array<int,3> width{},height{};
    explicit Pyramid(const Frame& frame,int w,int h) {
        pixels[0]=frame.gray;width[0]=w;height[0]=h;
        for(int l=1;l<3;++l) {
            width[l]=width[l-1]/2;height[l]=height[l-1]/2;
            pixels[l].resize(static_cast<std::size_t>(width[l]*height[l]));
            for(int y=0;y<height[l];++y)for(int x=0;x<width[l];++x) {
                const int i=2*y*width[l-1]+2*x;
                pixels[l][y*width[l]+x]=.25f*(pixels[l-1][i]+pixels[l-1][i+1]+
                    pixels[l-1][i+width[l-1]]+pixels[l-1][i+width[l-1]+1]);
            }
        }
    }
};
Eigen::Matrix3d rotation(const double* pose) {
    const Eigen::Vector3d aa(pose[0],pose[1],pose[2]);const double angle=aa.norm();
    return angle>1e-14?Eigen::AngleAxisd(angle,aa/angle).toRotationMatrix():Eigen::Matrix3d::Identity();
}
Eigen::Vector3d transform(const Frame& frame,const Eigen::Vector3d& world,const double* pose) {
    const Eigen::Vector3d p=frame.worldToCamera.topLeftCorner<3,3>()*world+frame.worldToCamera.topRightCorner<3,1>();
    return rotation(pose)*p+Eigen::Vector3d(pose[3],pose[4],pose[5]);
}
double value(const Frame& frame,const Pyramid& pyramid,const Eigen::Vector3d& world,
             const CameraModel& model,const double* pose,const double* light,int level) {
    double u{},v{};if(!project(transform(frame,world,pose),model,u,v))return std::numeric_limits<double>::quiet_NaN();
    const double scale=static_cast<double>(1<<level);
    const double raw=sample(pyramid.pixels[level],pyramid.width[level],pyramid.height[level],
                           (u+.5)/scale-.5,(v+.5)/scale-.5);
    return std::exp(light[0])*raw+light[1];
}
bool supported(const Frame& f,const CameraModel& m,const Eigen::Vector3d& p,double& u,double& v) {
    const Eigen::Vector3d local=f.worldToCamera.topLeftCorner<3,3>()*p+f.worldToCamera.topRightCorner<3,1>();
    if(!project(local,m,u,v)||u<16||v<16||u>=m.width-16||v>=m.height-16)return false;
    const int x=static_cast<int>(std::lround(u)),y=static_cast<int>(std::lround(v));
    double lo=std::numeric_limits<double>::infinity(),hi=0;int count=0;
    // Do not optimize on depth discontinuities or fill an actual hole.
    for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx) {
        const float z=f.depth[(y+dy)*m.width+x+dx];
        if(std::isfinite(z)){lo=std::min(lo,static_cast<double>(z));hi=std::max(hi,static_cast<double>(z));++count;}
    }
    if(count<12||hi-lo>std::max(.035,local.z()*.008)||
       std::abs(local.z()-lo)>std::max(.025,local.z()*.008))return false;
    const double raw=sample(f.gray,m.width,m.height,u,v);
    const double gx=sample(f.gray,m.width,m.height,u+1,v)-sample(f.gray,m.width,m.height,u-1,v);
    const double gy=sample(f.gray,m.width,m.height,u,v+1)-sample(f.gray,m.width,m.height,u,v-1);
    return raw>12&&raw<243&&gx*gx+gy*gy>16&&gx*gx+gy*gy<10000;
}
std::uint64_t spatialHash(const Eigen::Vector3d& p) {
    const auto x=static_cast<std::int64_t>(std::floor(p.x()*8));
    const auto y=static_cast<std::int64_t>(std::floor(p.y()*8));
    const auto z=static_cast<std::int64_t>(std::floor(p.z()*8));
    std::uint64_t h=static_cast<std::uint64_t>(x)*73856093ULL^
        static_cast<std::uint64_t>(y)*19349663ULL^static_cast<std::uint64_t>(z)*83492791ULL;
    h^=h>>33;h*=0xff51afd7ed558ccdULL;h^=h>>33;return h;
}
struct Metrics {double mean{},p90{};std::vector<double> perFrame;std::vector<int> counts;};
Metrics metrics(const std::vector<Observation>& observations,const std::vector<Frame>& frames,
                const std::vector<Pyramid>& pyramids,const std::vector<State>& states,const CameraModel& model,Partition partition) {
    Metrics result;result.perFrame.resize(frames.size());result.counts.resize(frames.size());
    std::vector<double> errors;
    for(const auto& o:observations)if(o.partition==partition) {
        const double a=value(frames[o.a],pyramids[o.a],o.world,model,states[o.a].pose.data(),states[o.a].light.data(),0);
        const double b=value(frames[o.b],pyramids[o.b],o.world,model,states[o.b].pose.data(),states[o.b].light.data(),0);
        // Invalid projections keep a penalty instead of disappearing from validation.
        const double error=std::isfinite(a)&&std::isfinite(b)?
            std::abs(photometricDifference(a,b,states[o.a].light[0],states[o.b].light[0])):255.;
        errors.push_back(error);for(int id:{o.a,o.b}) {result.perFrame[id]+=error;++result.counts[id];}
    }
    if(errors.empty())return result;
    result.mean=std::accumulate(errors.begin(),errors.end(),0.)/errors.size();
    std::sort(errors.begin(),errors.end());result.p90=errors[static_cast<std::size_t>(.9*(errors.size()-1))];
    for(std::size_t i=0;i<frames.size();++i)if(result.counts[i])result.perFrame[i]/=result.counts[i];
    return result;
}
#if defined(OFFLINE_HAVE_CERES)
struct PhotometricCost {
    const Frame *a,*b;const Pyramid *pa,*pb;Eigen::Vector3d world;
    const CameraModel* model;int level;
    bool operator()(const double* sa,const double* la,const double* sb,const double* lb,double* r)const {
        const double x=value(*a,*pa,world,*model,sa,la,level),y=value(*b,*pb,world,*model,sb,lb,level);
        // All training points have a 16 px initial margin; hard pose bounds
        // keep them on-screen. A penalty also covers an invalid model branch.
        r[0]=(std::isfinite(x)&&std::isfinite(y))?photometricDifference(x,y,la[0],lb[0])/6.:40.;return true;
    }
};
struct PosePrior {
    template<typename T>bool operator()(const T* p,T* r)const {
        for(int k=0;k<3;++k){r[k]=p[k]/T(.00436332313);r[k+3]=p[k+3]/T(.010);}return true;
    }
};
struct LightPrior {
    template<typename T>bool operator()(const T* p,T* r)const {r[0]=p[0]/T(.15);r[1]=p[1]/T(10.);return true;}
};
#endif
} // namespace

double photometricDifference(double correctedA,double correctedB,double logGainA,double logGainB) {
    return (correctedA-correctedB)*std::exp(-.5*(logGainA+logGainB));
}

bool project(const Eigen::Vector3d& p,const CameraModel& m,double& u,double& v) {
    if(!p.allFinite()||p.z()<=.15)return false;
    const double x=p.x()/p.z(),y=p.y()/p.z(),r2=x*x+y*y,r4=r2*r2;
    const auto& d=m.distortion;const double radial=1+d[0]*r2+d[1]*r4+d[4]*r4*r2;
    if(radial<=0||1+3*d[0]*r2+5*d[1]*r4+7*d[4]*r4*r2<=0)return false;
    u=m.fx*(x*radial+2*d[2]*x*y+d[3]*(r2+2*x*x))+m.cx;
    v=m.fy*(y*radial+d[2]*(r2+2*y*y)+2*d[3]*x*y)+m.cy;
    return std::isfinite(u)&&std::isfinite(v)&&u>=1&&v>=1&&u<m.width-2&&v<m.height-2;
}

Report refine(std::vector<Frame>& frames,const std::vector<Eigen::Vector3f>& world,
              const CameraModel& model,const Config& config) {
    Report report;
#if !defined(OFFLINE_HAVE_CERES)
    (void)frames;(void)world;(void)model;(void)config;report.reason="ceres_unavailable";return report;
#else
    if(frames.size()<3||frames.size()>96||model.width<64||model.height<64||
       !std::isfinite(model.fx)||!std::isfinite(model.fy)||model.fx<=0||model.fy<=0||
       !std::isfinite(model.cx)||!std::isfinite(model.cy)||
       !std::all_of(model.distortion.begin(),model.distortion.end(),[](double d){return std::isfinite(d);})) {
        report.reason="insufficient_window_or_invalid_camera";return report;
    }
    if(config.maxPairGap<1||config.samplesPerPair<1||config.minTraining<1||config.minValidation<1||
       !std::isfinite(config.maxTranslation)||config.maxTranslation<=0||
       !std::isfinite(config.maxRotationDeg)||config.maxRotationDeg<=0) {
        report.reason="invalid_config";return report;
    }
    const auto pixels=static_cast<std::size_t>(model.width)*static_cast<std::size_t>(model.height);
    for(const auto& f:frames)if(f.gray.size()!=pixels||f.depth.size()!=pixels||!f.worldToCamera.allFinite()||
        (f.worldToCamera.topLeftCorner<3,3>().transpose()*f.worldToCamera.topLeftCorner<3,3>()-
         Eigen::Matrix3d::Identity()).norm()>1e-3||
        f.worldToCamera.topLeftCorner<3,3>().determinant()<.999||
        (f.worldToCamera.row(3)-Eigen::RowVector4d(0,0,0,1)).norm()>1e-6||
        !std::all_of(f.gray.begin(),f.gray.end(),[](float p){return std::isfinite(p)&&p>=0&&p<=255;})||
        !std::isfinite(f.gain)||!std::isfinite(f.bias)||f.gain<.8||f.gain>1.25||std::abs(f.bias)>15) {
        report.reason="invalid_frame";return report;
    }
    std::vector<Observation> observations;std::vector<std::unordered_set<int>> cells(frames.size());
    std::vector<int> training(frames.size());
    for(int a=0;a<static_cast<int>(frames.size());++a)for(int b=a+1;b<static_cast<int>(frames.size())&&b<=a+config.maxPairGap;++b) {
        std::map<int,std::vector<Observation>> spatial;
        for(const auto& raw:world) {
            const Eigen::Vector3d p=raw.cast<double>();double u{},v{},s{},t{};
            if(!p.allFinite())continue;
            if(!supported(frames[a],model,p,u,v)||!supported(frames[b],model,p,s,t))continue;
            const auto hash=spatialHash(p);const int cell=static_cast<int>(v/32)*(model.width/32+1)+static_cast<int>(u/32);
            auto& bucket=spatial[cell];if(bucket.size()>=8)continue;
            const auto split=hash%5;
            bucket.push_back({a,b,p,split<3?Training:split==3?Tuning:Audit});
        }
        int n=0;
        // Round-robin image cells avoids one highly textured poster dominating.
        for(std::size_t round=0;round<8&&n<config.samplesPerPair;++round)for(const auto& kv:spatial) {
            if(round>=kv.second.size()||n>=config.samplesPerPair)continue;
            const auto& o=kv.second[round];observations.push_back(o);++n;
            if(o.partition==Training){++training[a];++training[b];cells[a].insert(kv.first);
                double u{},v{};project(frames[b].worldToCamera.topLeftCorner<3,3>()*o.world+
                    frames[b].worldToCamera.topRightCorner<3,1>(),model,u,v);
                cells[b].insert(static_cast<int>(v/32)*(model.width/32+1)+static_cast<int>(u/32));}
        }
        if(n)++report.pairs;
    }
    for(const auto& o:observations) {
        if(o.partition==Training)++report.training;
        else if(o.partition==Tuning)++report.tuning;
        else ++report.validation;
    }
    if(report.training<config.minTraining||report.tuning<config.minValidation||report.validation<config.minValidation) {
        report.reason="insufficient_visible_texture";return report;
    }
    std::vector<Pyramid> pyramids;pyramids.reserve(frames.size());
    std::vector<State> states(frames.size());
    for(std::size_t i=0;i<frames.size();++i) {
        pyramids.emplace_back(frames[i],model.width,model.height);
        states[i].light={std::log(frames[i].gain),frames[i].bias};
    }
    const auto original=states;
    const auto tuneBefore=metrics(observations,frames,pyramids,states,model,Tuning);
    report.tuningBefore=tuneBefore.mean;
    if(tuneBefore.mean<.5){report.reason="already_consistent";return report;}
    std::vector<bool> eligible(frames.size());
    for(std::size_t i=0;i<frames.size();++i)eligible[i]=training[i]>=60&&cells[i].size()>=8&&tuneBefore.counts[i]>=15;
    // Anchor each connected eligible component, not only camera zero.
    std::vector<int> parent(frames.size());std::iota(parent.begin(),parent.end(),0);
    const auto find=[&](int i){while(parent[i]!=i)i=parent[i];return i;};
    for(const auto& o:observations)if(o.partition==Training&&eligible[o.a]&&eligible[o.b])parent[find(o.b)]=find(o.a);
    std::vector<bool> anchor(frames.size(),false);
    for(std::size_t i=0;i<frames.size();++i)if(eligible[i])anchor[find(static_cast<int>(i))]=true;
    for(int level=2;level>=0;--level) {
        ceres::Problem problem;
        for(std::size_t i=0;i<frames.size();++i) {
            auto& s=states[i];problem.AddParameterBlock(s.pose.data(),6);problem.AddParameterBlock(s.light.data(),2);
            problem.AddResidualBlock(new ceres::AutoDiffCostFunction<PosePrior,6,6>(new PosePrior),nullptr,s.pose.data());
            problem.AddResidualBlock(new ceres::AutoDiffCostFunction<LightPrior,2,2>(new LightPrior),nullptr,s.light.data());
            if(!config.adjustPose||!eligible[i]||anchor[i])problem.SetParameterBlockConstant(s.pose.data());
            if(!config.exposure||!eligible[i]||anchor[i])problem.SetParameterBlockConstant(s.light.data());
            const double angle=config.maxRotationDeg*pi/180.;
            for(int k=0;k<6;++k) {const double limit=k<3?angle:config.maxTranslation;
                problem.SetParameterLowerBound(s.pose.data(),k,-limit);problem.SetParameterUpperBound(s.pose.data(),k,limit);}
            problem.SetParameterLowerBound(s.light.data(),0,std::log(.8));problem.SetParameterUpperBound(s.light.data(),0,std::log(1.25));
            problem.SetParameterLowerBound(s.light.data(),1,-15);problem.SetParameterUpperBound(s.light.data(),1,15);
        }
        for(const auto& o:observations)if(o.partition==Training&&eligible[o.a]&&eligible[o.b]) {
            auto* functor=new PhotometricCost{&frames[o.a],&frames[o.b],&pyramids[o.a],&pyramids[o.b],o.world,&model,level};
            auto* cost=new ceres::NumericDiffCostFunction<PhotometricCost,ceres::CENTRAL,1,6,2,6,2>(functor);
            problem.AddResidualBlock(cost,new ceres::HuberLoss(1.),states[o.a].pose.data(),states[o.a].light.data(),
                                     states[o.b].pose.data(),states[o.b].light.data());
        }
        ceres::Solver::Options options;options.max_num_iterations=12;options.num_threads=2;
        options.linear_solver_type=ceres::SPARSE_NORMAL_CHOLESKY;options.minimizer_progress_to_stdout=false;
        ceres::Solver::Summary summary;ceres::Solve(options,&problem,&summary);
        if(!summary.IsSolutionUsable()){report.reason="solver_failed";return report;}
    }
    const auto optimized=states;
    const auto improved=[](const Metrics& before,const Metrics& after) {
        return after.mean<=before.mean*.98&&before.mean-after.mean>=.05&&
            after.p90<=before.p90*1.02+.15;
    };
    const auto perFrameSafe=[](const Metrics& before,const Metrics& after) {
        for(std::size_t i=0;i<before.counts.size();++i)
            if(before.counts[i]>=15&&after.perFrame[i]>before.perFrame[i]*1.05+.25)return false;
        return true;
    };
    const auto trainBefore=metrics(observations,frames,pyramids,original,model,Training);
    // Select a bounded correction using tuning cells only. The final audit
    // below is never used to choose the scale or retry a rejected candidate.
    for(double scale=1.;scale>=1./64.;scale*=.5) {
        bool bounded=true;double maxShift=0,maxAngle=0;
        for(std::size_t i=0;i<states.size();++i) {
            for(int k=0;k<6;++k)states[i].pose[k]=optimized[i].pose[k]*scale;
            for(int k=0;k<2;++k)states[i].light[k]=original[i].light[k]+
                scale*(optimized[i].light[k]-original[i].light[k]);
            const auto& p=states[i].pose;
            const double shift=Eigen::Vector3d(p[3],p[4],p[5]).norm();
            const double angle=Eigen::Vector3d(p[0],p[1],p[2]).norm()*180./pi;
            maxShift=std::max(maxShift,shift);maxAngle=std::max(maxAngle,angle);
            bounded=bounded&&std::isfinite(shift)&&std::isfinite(angle)&&
                shift<=config.maxTranslation&&angle<=config.maxRotationDeg;
        }
        report.maxTranslation=maxShift;report.maxRotationDeg=maxAngle;
        if(!bounded)continue;
        const auto tuneAfter=metrics(observations,frames,pyramids,states,model,Tuning);
        report.tuningAfter=tuneAfter.mean;
        if(!improved(tuneBefore,tuneAfter)||!perFrameSafe(tuneBefore,tuneAfter))continue;
        const auto trainAfter=metrics(observations,frames,pyramids,states,model,Training);
        if(trainAfter.mean>=trainBefore.mean)continue;
        report.acceptedScale=scale;break;
    }
    if(report.acceptedScale==0){report.reason="tuning_no_safe_step";return report;}
    const auto before=metrics(observations,frames,pyramids,original,model,Audit);
    const auto after=metrics(observations,frames,pyramids,states,model,Audit);
    report.beforeMean=before.mean;report.beforeP90=before.p90;
    report.afterMean=after.mean;report.afterP90=after.p90;
    if(!improved(before,after)) {report.reason="audit_no_improvement";return report;}
    if(!perFrameSafe(before,after)) {report.reason="audit_per_frame_regression";return report;}
    for(std::size_t i=0;i<frames.size();++i)if(eligible[i]&&!anchor[i]) {
        const auto& s=states[i];Eigen::Matrix4d delta=Eigen::Matrix4d::Identity();
        delta.topLeftCorner<3,3>()=rotation(s.pose.data());
        delta.topRightCorner<3,1>()=Eigen::Vector3d(s.pose[3],s.pose[4],s.pose[5]);
        if(config.adjustPose)frames[i].worldToCamera=delta*frames[i].worldToCamera;
        frames[i].gain=std::exp(s.light[0]);frames[i].bias=s.light[1];
        if(Eigen::Vector3d(s.pose[0],s.pose[1],s.pose[2]).norm()>1e-7||
           Eigen::Vector3d(s.pose[3],s.pose[4],s.pose[5]).norm()>1e-7||
           std::abs(frames[i].gain-1)>.001||std::abs(frames[i].bias)>.01)++report.changedFrames;
    }
    report.accepted=true;report.reason="accepted";return report;
#endif
}
} // namespace offline_rgb
