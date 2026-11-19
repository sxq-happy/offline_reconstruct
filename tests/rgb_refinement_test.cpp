#include "rgb_refinement.h"
#include <Eigen/Geometry>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

void require(bool ok,const char* reason){if(!ok)throw std::runtime_error(reason);}
double texture(double x,double y) {
    return 120+28*std::sin(17*x+2*y)+24*std::cos(19*y-x)+15*std::sin(31*x+27*y);
}
int main() {
    const double residual=offline_rgb::photometricDifference(150,120,0,0);
    require(std::abs(offline_rgb::photometricDifference(120,96,std::log(.8),std::log(.8))-residual)<1e-10,
            "common darkening artificially reduced the photometric objective");
    offline_rgb::CameraModel model{320,240,260,258,160,120,{}};
    std::vector<Eigen::Vector3f> world;
    for(int y=18;y<222;y+=2)for(int x=18;x<302;x+=2)
        world.emplace_back(static_cast<float>((x-160)*3./260),static_cast<float>((y-120)*3./258),3.f);
    const auto untouchedWorld=world;
    std::vector<offline_rgb::Frame> frames(5);
    for(int i=0;i<5;++i) {
        auto& f=frames[i];f.id=static_cast<std::uint32_t>(i+1);
        const double centre=.025*i;f.worldToCamera(0,3)=-centre;
        f.gray.resize(320*240);f.depth.assign(320*240,3.f);
        for(int y=0;y<240;++y)for(int x=0;x<320;++x)
            f.gray[y*320+x]=static_cast<float>((texture((x-160)*3./260+centre,(y-120)*3./258)-i*1.2)/(1+i*.018));
        if(i) {
            f.worldToCamera(0,3)+=.007*std::sin(i*1.3);
            f.worldToCamera(1,3)+=.006*std::cos(i*.7);
        }
    }
    const auto initial=frames;
    auto geometric=frames;
    offline_rgb::Config geometryConfig;
    for(const auto& f:initial)geometryConfig.referenceWorldToCamera.push_back(f.worldToCamera);
    const auto geometry=offline_rgb::refineGeometry(geometric,world,model,geometryConfig);
    std::cout<<"geometry: "<<geometry.reason<<" matches "<<geometry.matches<<" attempted "<<geometry.attempted
        <<" pixels "<<geometry.beforeMean<<" -> "<<geometry.afterMean<<" rejected "<<geometry.patchRejected
        <<" ambiguous "<<geometry.ambiguous<<" curvature "<<geometry.curvatureRejected<<" cycle "<<geometry.cycleRejected<<std::endl;
#if defined(OFFLINE_HAVE_CERES)
    require(geometry.accepted&&geometry.changedFrames>0,"known pose error was not geometrically corrected");
    require(geometry.afterMean<geometry.beforeMean*.7,"geometric held-out transfer error did not improve");
    double priorError=0,correctedError=0;
    for(std::size_t i=1;i<geometric.size();++i) {
        Eigen::Matrix4d truth=Eigen::Matrix4d::Identity();truth(0,3)=-.025*i;
        priorError+=(initial[i].worldToCamera-truth).norm();
        correctedError+=(geometric[i].worldToCamera-truth).norm();
        require(geometric[i].gain==initial[i].gain&&geometric[i].bias==initial[i].bias,"geometry altered exposure");
    }
    require(correctedError<priorError*.6,"pixel correction failed to recover known camera poses");
    require((geometric[0].worldToCamera-initial[0].worldToCamera).norm()==0,"geometry anchor moved");
    auto bounded=initial;auto impossible=geometryConfig;
    for(auto& reference:impossible.referenceWorldToCamera)reference(0,3)+=.1;
    const auto refused=offline_rgb::refineGeometry(bounded,world,model,impossible);
    require(!refused.accepted&&refused.reason=="geometry_no_safe_step","cumulative camera trust bounds were ignored");
    for(std::size_t i=0;i<bounded.size();++i)
        require((bounded[i].worldToCamera-initial[i].worldToCamera).norm()==0&&bounded[i].gain==initial[i].gain&&bounded[i].bias==initial[i].bias,
                "cumulative-bound rejection modified input");
    auto exposureOnly=geometric;
    offline_rgb::Config lightConfig;lightConfig.adjustPose=false;
    const auto light=offline_rgb::refine(exposureOnly,world,model,lightConfig);
    require(light.accepted,"exposure-only correction was rejected on known exposure differences");
    for(std::size_t i=0;i<geometric.size();++i)
        require((exposureOnly[i].worldToCamera-geometric[i].worldToCamera).norm()==0,"exposure-only correction moved camera");
#endif
    const auto report=offline_rgb::refine(frames,world,model);
    std::cout<<report.reason<<" validation "<<report.beforeMean<<" -> "<<report.afterMean
             <<" p90 "<<report.beforeP90<<" -> "<<report.afterP90<<'\n';
#if defined(OFFLINE_HAVE_CERES)
    require(report.accepted&&report.changedFrames>0,"known small image/pose error was not corrected");
    require(report.afterMean<report.beforeMean*.7,"photometric correction did not generalize to held-out cells");
    require((frames[0].worldToCamera-initial[0].worldToCamera).norm()<1e-12,"anchor moved");
    require(report.training>0&&report.tuning>0&&report.validation>0&&report.acceptedScale>0,
            "three-way spatial validation was not recorded");
    require(report.maxTranslation<=.025&&report.maxRotationDeg<=.75,"accepted pose exceeded trust region");
#endif
    for(std::size_t i=0;i<world.size();++i)require((world[i]-untouchedWorld[i]).norm()==0,"LiDAR XYZ changed");
    for(auto& f:frames)std::fill(f.gray.begin(),f.gray.end(),100.f);
    const auto plain=frames;const auto rejected=offline_rgb::refine(frames,world,model);
    require(!rejected.accepted,"untextured scene was optimized");
    require(!offline_rgb::refineGeometry(frames,world,model).accepted,"untextured scene was geometrically optimized");
    for(std::size_t i=0;i<frames.size();++i)
        require((frames[i].worldToCamera-plain[i].worldToCamera).norm()==0&&frames[i].gain==plain[i].gain&&frames[i].bias==plain[i].bias,
                "failed validation changed input");
    auto hidden=initial;for(auto& f:hidden)std::fill(f.depth.begin(),f.depth.end(),1.f);
    require(!offline_rgb::refine(hidden,world,model).accepted,"occluded background used for alignment");
    const auto occluded=hidden;
    require(!offline_rgb::refineGeometry(hidden,world,model).accepted,"occluded background used for geometric alignment");
    for(std::size_t i=0;i<hidden.size();++i)
        require((hidden[i].worldToCamera-occluded[i].worldToCamera).norm()==0,"rejected geometry moved camera");
    auto invalid=initial;invalid[1].gray[100]=std::numeric_limits<float>::quiet_NaN();
    require(!offline_rgb::refine(invalid,world,model).accepted,"non-finite image was optimized");
    require(!offline_rgb::refineGeometry(invalid,world,model).accepted,"non-finite image was geometrically optimized");
    auto malformed=initial;malformed[1].worldToCamera(3,0)=.1;
    require(!offline_rgb::refineGeometry(malformed,world,model).accepted,"malformed homogeneous matrix was accepted");
    auto badModel=model;badModel.distortion[4]=std::numeric_limits<double>::quiet_NaN();
    auto valid=initial;
    require(!offline_rgb::refine(valid,world,badModel).accepted,"non-finite distortion was accepted");
    offline_rgb::Config invalidConfig;invalidConfig.maxTranslation=-1;
    require(!offline_rgb::refine(valid,world,model,invalidConfig).accepted,"invalid trust bounds were accepted");
    double u{},v{};auto distorted=model;distorted.distortion={.1,-.05,-.003,.001,-.4};
    require(offline_rgb::project({.4,.2,2},distorted,u,v),"five-term projection rejected valid ray");
    const double withK3=u;distorted.distortion[4]=0;
    require(offline_rgb::project({.4,.2,2},distorted,u,v)&&std::abs(u-withK3)>1e-5,"k3 omitted from optimizer");
    std::cout<<"PASS: multi-view correction, spatial validation, anchor, fixed geometry, fallback, occlusion and k3\n";
}
