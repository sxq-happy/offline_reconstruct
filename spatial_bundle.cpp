#include "spatial_bundle.h"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#if defined(OFFLINE_HAVE_CERES)
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#endif

namespace offline_bundle {
namespace {
using V=Eigen::Vector3d;
using M=Eigen::Matrix4d;
using Key=std::array<long long,3>;
struct Obs { int frame; V p; };
struct Patch { std::vector<Obs> points; V center, normal, u, v; std::array<double,3> delta{}; };
Key key(const V& p,double s) {return {static_cast<long long>(std::floor(p.x()/s)),
    static_cast<long long>(std::floor(p.y()/s)),static_cast<long long>(std::floor(p.z()/s))};}
V world(const M& t,const V& p) {return t.block<3,3>(0,0)*p+t.block<3,1>(0,3);}
bool plane(const std::vector<V>& p,V& mean,V& normal,V& u,V& v,double sigma) {
    if(p.size()<16)return false;
    mean.setZero();for(const auto& q:p)mean+=q;mean/=double(p.size());
    Eigen::Matrix3d cov=Eigen::Matrix3d::Zero();
    for(const auto& q:p){const V d=q-mean;cov.noalias()+=d*d.transpose();}
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> e(cov/double(p.size()));
    if(e.info()!=Eigen::Success)return false;
    const V a=e.eigenvalues();
    if(a[1]<.0003 || a[0]>.08*a[1] || a[0]>sigma*sigma || a[1]<.08*a[2])return false;
    normal=e.eigenvectors().col(0);u=e.eigenvectors().col(1);v=e.eigenvectors().col(2);return true;
}
#if defined(OFFLINE_HAVE_CERES)
struct PlaneFactor {
    V rotated,translation,center,n,u,v;
    double weight;
    template<class T> bool operator()(const T* pose,const T* patch,T* r)const {
        const T p[3]={T(rotated.x()),T(rotated.y()),T(rotated.z())};T q[3];
        ceres::AngleAxisRotatePoint(pose,p,q);
        T dot=T(0),norm=T(0);
        for(int k=0;k<3;++k){
            const T nk=T(n[k])+patch[0]*T(u[k])+patch[1]*T(v[k]);
            dot+=nk*(q[k]+T(translation[k]-center[k])+pose[3+k]);norm+=nk*nk;
        }
        r[0]=T(weight)*(dot/ceres::sqrt(norm)-patch[2]);return true;
    }
};
struct SmoothPlaneFactor {
    PlaneFactor factor;
    double alpha;
    template<class T> bool operator()(const T* a,const T* b,const T* patch,T* r)const {
        T pose[6];
        for(int k=0;k<6;++k)pose[k]=T(1-alpha)*a[k]+T(alpha)*b[k];
        return factor(pose,patch,r);
    }
};
struct Prior {
    double rotation,translation;
    template<class T> bool operator()(const T* x,T* r)const {
        for(int k=0;k<6;++k)r[k]=x[k]/T(k<3?rotation:translation);return true;
    }
};
struct Relative {
    double rotation,translation;
    template<class T> bool operator()(const T* a,const T* b,T* r)const {
        for(int k=0;k<6;++k)r[k]=(a[k]-b[k])/T(k<3?rotation:translation);return true;
    }
};
#endif
}
Report refine(std::vector<offline_joint::Frame>& frames,const Config& config) {
    Report report;
#if !defined(OFFLINE_HAVE_CERES)
    report.reason="ceres_unavailable";return report;
#else
    if(frames.size()<5 || config.cellSize<=0 || config.maxPlaneSigma<=0 ||
       config.positionPrior<=0 || config.rotationPrior<=0 || config.relativePositionPrior<=0 ||
       config.relativeRotationPrior<=0 || config.iterations<1 || config.pointsPerFrame<100 ||
       config.correctionStride<1)return report;
    const M anchor=frames.front().pose;
    std::vector<M> original;for(const auto& f:frames) {
        if(!f.pose.allFinite()){report.reason="invalid_pose";return report;}
        original.push_back(anchor.inverse()*f.pose);
    }
    std::map<Key,std::vector<Obs>> cells;
    for(std::size_t i=0;i<frames.size();++i) {
        std::map<Key,V> sampled;
        for(const auto& q:frames[i].points)if(q.allFinite()) {
            const V p=q.cast<double>();const auto k=key(p,.04);
            auto it=sampled.find(k);
            const V c((k[0]+.5)*.04,(k[1]+.5)*.04,(k[2]+.5)*.04);
            if(it==sampled.end())sampled[k]=p;
            else if((p-c).squaredNorm()<(it->second-c).squaredNorm())it->second=p;
        }
        const std::size_t stride=std::max<std::size_t>(1,(sampled.size()+config.pointsPerFrame-1)/config.pointsPerFrame);
        std::size_t j=0;for(const auto& x:sampled)if(j++%stride==0) {
            const V p=world(original[i],x.second);cells[key(p,config.cellSize)].push_back({int(i),x.second});
        }
    }
    std::vector<Patch> training,validation;
    std::vector<int> trainSupport(frames.size(),0);
    for(auto& cell:cells) {
        Patch p;std::map<int,std::vector<Obs>> perFrame;
        for(const auto& o:cell.second)perFrame[o.frame].push_back(o);
        if(std::count_if(perFrame.begin(),perFrame.end(),[](const auto& x){return x.second.size()>=3;})<3)continue;
        // Taking the first twelve lexicographically ordered points selects
        // a thin strip and can make a valid planar patch appear collinear.
        // Spread each frame's bounded contribution across the complete cell.
        for(const auto& frame:perFrame) {
            const auto& observations=frame.second;
            const std::size_t n=std::min<std::size_t>(12,observations.size());
            for(std::size_t j=0;j<n;++j)
                p.points.push_back(observations[(2*j+1)*observations.size()/(2*n)]);
        }
        std::vector<V> q;for(const auto& o:p.points)q.push_back(world(original[o.frame],o.p));
        if(!plane(q,p.center,p.normal,p.u,p.v,config.maxPlaneSigma))continue;
        const auto& k=cell.first;
        // Same physical cells, all contributing frames excluded from training.
        const auto h=static_cast<unsigned long long>(k[0])*73856093ULL ^
            static_cast<unsigned long long>(k[1])*19349663ULL ^static_cast<unsigned long long>(k[2])*83492791ULL;
        if(h%5==0)validation.push_back(std::move(p));
        else {for(const auto& o:p.points)++trainSupport[o.frame];training.push_back(std::move(p));}
    }
    report.planes=training.size();report.validationPlanes=validation.size();
    if(training.size()<30 || validation.size()<10)return report;
    // Store each withheld patch once. Leave-one-frame-out targets are shared
    // by its three source queries, avoiding quadratic copies of observations.
    struct Check {std::size_t patch; int frame; std::vector<Obs> sources; double before;};
    std::vector<Check> checks;
    const auto evaluate=[&](const Patch& p,int excluded,const std::vector<M>& poses,
                            const std::vector<Obs>& sources,double& error) {
        std::vector<V> target;std::set<int> others;
        for(const auto& t:p.points)if(t.frame!=excluded) {
            target.push_back(world(poses[t.frame],t.p));others.insert(t.frame);
        }
        V mean,n,u,v;
        if(others.size()<2 || !plane(target,mean,n,u,v,config.maxPlaneSigma*2))return false;
        error=0;for(const auto& o:sources)error+=std::pow(n.dot(world(poses[o.frame],o.p)-mean),2);
        return std::isfinite(error);
    };
    for(std::size_t i=0;i<validation.size();++i) {
        std::map<int,std::vector<Obs>> groups;
        for(const auto& o:validation[i].points)
            if(!frames[o.frame].fixed && groups[o.frame].size()<3)groups[o.frame].push_back(o);
        for(auto& group:groups) {
            Check c{i,group.first,std::move(group.second),0};
            if(!evaluate(validation[i],c.frame,original,c.sources,c.before))continue;
            report.validationPoints+=c.sources.size();checks.push_back(std::move(c));
        }
    }
    if(report.validationPoints<200)return report;
    // Piecewise linear corrections have far fewer degrees of freedom than
    // per-sweep corrections. Original measured high-frequency motion is kept.
    // Put a knot at both sides of every fixed/variable transition, so a
    // stationary anchor can never acquire an interpolated moving correction.
    std::vector<std::size_t> knots{0};
    for(std::size_t i=1;i<frames.size();++i)
        if(i%config.correctionStride==0 || i+1==frames.size() ||
           frames[i].fixed!=frames[i-1].fixed ||
           (i+1<frames.size() && frames[i].fixed!=frames[i+1].fixed))knots.push_back(i);
    struct Blend {std::size_t a,b;double alpha;};
    std::vector<Blend> blends;
    for(std::size_t i=0,j=0;i<frames.size();++i) {
        while(j+1<knots.size()-1 && knots[j+1]<=i)++j;
        blends.push_back({j,j+1,double(i-knots[j])/double(knots[j+1]-knots[j])});
    }
    std::vector<std::array<double,6>> delta(knots.size());
    ceres::Problem problem;
    for(std::size_t i=0;i<knots.size();++i) {
        problem.AddParameterBlock(delta[i].data(),6);
        problem.AddResidualBlock(new ceres::AutoDiffCostFunction<Prior,6,6>(
            new Prior{config.rotationPrior,config.positionPrior}),nullptr,delta[i].data());
        if(i)problem.AddResidualBlock(new ceres::AutoDiffCostFunction<Relative,6,6,6>(
            new Relative{config.relativeRotationPrior,config.relativePositionPrior}),nullptr,delta[i-1].data(),delta[i].data());
        int support=0;
        const std::size_t begin=i?knots[i-1]:0,end=i+1<knots.size()?knots[i+1]:frames.size()-1;
        for(std::size_t j=begin;j<=end;++j)support+=trainSupport[j];
        if(i==0 || frames[knots[i]].fixed || support<24)problem.SetParameterBlockConstant(delta[i].data());
    }
    for(auto& patch:training)for(const auto& o:patch.points) {
        const auto& t=original[o.frame];
        const auto& blend=blends[o.frame];
        problem.AddResidualBlock(new ceres::AutoDiffCostFunction<SmoothPlaneFactor,1,6,6,3>(new SmoothPlaneFactor{
            {t.block<3,3>(0,0)*o.p,t.block<3,1>(0,3),patch.center,patch.normal,patch.u,patch.v,1/.012},blend.alpha}),
            new ceres::HuberLoss(1.5),delta[blend.a].data(),delta[blend.b].data(),patch.delta.data());
    }
    ceres::Solver::Options options;options.max_num_iterations=config.iterations;
    options.linear_solver_type=ceres::ITERATIVE_SCHUR;options.preconditioner_type=ceres::SCHUR_JACOBI;
    auto ordering=std::make_shared<ceres::ParameterBlockOrdering>();
    for(auto& p:training)ordering->AddElementToGroup(p.delta.data(),0);
    for(auto& d:delta)ordering->AddElementToGroup(d.data(),1);
    options.linear_solver_ordering=ordering;options.num_threads=3;options.max_solver_time_in_seconds=240;
    ceres::Solver::Summary summary;ceres::Solve(options,&problem,&summary);
    if(!summary.IsSolutionUsable() || summary.final_cost>=summary.initial_cost) {
        report.reason="no_training_gain";return report;
    }
    double before=0;for(const auto& c:checks)before+=c.before;
    report.before=std::sqrt(before/report.validationPoints);
    // Accept a whole correction with fixed held-out associations; never
    // discard a difficult validation point to improve the reported score.
    for(double scale=1;scale>=.125;scale*=.5) {
        std::vector<M> trial=original;bool bounded=true;
        report.maxTranslation=0;report.maxRotation=0;
        for(std::size_t i=0;i<frames.size();++i) {
            const auto& blend=blends[i];std::array<double,6> d{};
            for(int k=0;k<6;++k)d[k]=scale*((1-blend.alpha)*delta[blend.a][k]+blend.alpha*delta[blend.b][k]);
            const V a(d[0],d[1],d[2]);
            const V t(d[3],d[4],d[5]);
            report.maxTranslation=std::max(report.maxTranslation,t.norm());report.maxRotation=std::max(report.maxRotation,a.norm());
            if(t.norm()>config.maxTranslation || a.norm()>config.maxRotation)bounded=false;
            if(a.norm()>1e-12)trial[i].block<3,3>(0,0)=Eigen::AngleAxisd(a.norm(),a.normalized()).toRotationMatrix()*original[i].block<3,3>(0,0);
            trial[i].block<3,1>(0,3)+=t;
        }
        if(!bounded)continue;
        double after=0;std::vector<double> fb(frames.size()),fa(frames.size());std::vector<int> counts(frames.size());
        for(const auto& c:checks) {
            double r=0;
            if(!evaluate(validation[c.patch],c.frame,trial,c.sources,r)){bounded=false;break;}
            after+=r;fb[c.frame]+=c.before;fa[c.frame]+=r;counts[c.frame]+=int(c.sources.size());
        }
        report.after=std::sqrt(after/report.validationPoints);
        Trial diagnostic;diagnostic.scale=scale;diagnostic.before=report.before;diagnostic.after=report.after;
        for(std::size_t i=0;i<frames.size();++i)
            if(counts[i]>=30 && fa[i]>fb[i]*1.10+counts[i]*1e-7) {
                bounded=false;diagnostic.regressedFrames.push_back(frames[i].id);
            }
        report.trials.push_back(std::move(diagnostic));
        if(!bounded || after>=before*.99)continue;
        for(std::size_t i=0;i<frames.size();++i)
            if(i && !frames[i].fixed)frames[i].pose=anchor*trial[i];
        report.accepted=true;report.reason="accepted";return report;
    }
    report.reason="validation_or_pose_gate";return report;
#endif
}
}
