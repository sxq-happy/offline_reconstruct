#include "rgb_refinement.h"
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_types.h>
#include <algorithm>
#include <cmath>
#include <map>
#include <limits>
#include <numeric>
#include <unordered_set>
#if defined(OFFLINE_HAVE_CERES)
#include <ceres/ceres.h>
#endif

namespace offline_rgb {
namespace {
constexpr double pi=3.14159265358979323846;
using Pose=std::array<double,6>;
struct Plane {Eigen::Vector3d normal;double distance{};};
struct Feature {
    Eigen::Vector2d pixel;
    Eigen::Vector3d world;
    Plane plane;
    std::array<Eigen::Vector3d,25> patch;
    std::array<double,25> values;
};
struct Match {
    int a{},b{},partition{};
    Eigen::Vector2d pa,pb;
    Eigen::Vector3d rayA,rayB,world;
    Plane plane;
};
double sample(const Frame& f,const CameraModel& m,double x,double y) {
    if(!std::isfinite(x)||!std::isfinite(y)||x<1||y<1||x>=m.width-2||y>=m.height-2)
        return std::numeric_limits<double>::quiet_NaN();
    const int ix=static_cast<int>(x),iy=static_cast<int>(y);const double dx=x-ix,dy=y-iy;
    return (1-dy)*((1-dx)*f.gray[iy*m.width+ix]+dx*f.gray[iy*m.width+ix+1])+
        dy*((1-dx)*f.gray[(iy+1)*m.width+ix]+dx*f.gray[(iy+1)*m.width+ix+1]);
}
Eigen::Matrix4d corrected(const Frame& frame,const Pose& p) {
    Eigen::Matrix4d delta=Eigen::Matrix4d::Identity();
    const Eigen::Vector3d aa(p[0],p[1],p[2]);const double angle=aa.norm();
    if(angle>1e-14)delta.topLeftCorner<3,3>()=Eigen::AngleAxisd(angle,aa/angle).toRotationMatrix();
    delta.topRightCorner<3,1>()=Eigen::Vector3d(p[3],p[4],p[5]);
    return delta*frame.worldToCamera;
}
Eigen::Vector2d distort(const Eigen::Vector2d& p,const CameraModel& m) {
    const double x=p.x(),y=p.y(),r2=p.squaredNorm(),r4=r2*r2;
    const auto& d=m.distortion;const double r=1+d[0]*r2+d[1]*r4+d[4]*r4*r2;
    return {x*r+2*d[2]*x*y+d[3]*(r2+2*x*x),y*r+d[2]*(r2+2*y*y)+2*d[3]*x*y};
}
bool ray(const Eigen::Vector2d& pixel,const CameraModel& m,Eigen::Vector3d& result) {
    const Eigen::Vector2d target((pixel.x()-m.cx)/m.fx,(pixel.y()-m.cy)/m.fy);
    Eigen::Vector2d xy=target;
    for(int i=0;i<12;++i) {
        const Eigen::Vector2d error=distort(xy,m)-target;
        if(error.norm()<1e-11)break;
        Eigen::Matrix2d j;
        for(int k=0;k<2;++k) {auto p=xy;p[k]+=1e-6;j.col(k)=(distort(p,m)-distort(xy,m))/1e-6;}
        if(!j.allFinite()||std::abs(j.determinant())<.05)return false;
        xy-=j.inverse()*error;
        if(!xy.allFinite()||xy.norm()>3)return false;
    }
    if((distort(xy,m)-target).norm()>1e-7)return false;
    result={xy.x(),xy.y(),1};double u{},v{};
    return project(result,m,u,v)&&(Eigen::Vector2d(u,v)-pixel).norm()<1e-4;
}
bool intersect(const Eigen::Matrix4d& camera,const Eigen::Vector3d& direction,
               const Plane& plane,Eigen::Vector3d& world) {
    const Eigen::Matrix3d rt=camera.topLeftCorner<3,3>().transpose();
    const Eigen::Vector3d origin=-rt*camera.topRightCorner<3,1>(),d=rt*direction;
    const double denominator=plane.normal.dot(d);
    if(std::abs(denominator)<.2)return false;
    const double z=(plane.distance-plane.normal.dot(origin))/denominator;
    if(!std::isfinite(z)||z<.2||z>60)return false;
    world=origin+z*d;return world.allFinite();
}
bool visible(const Frame& f,const CameraModel& m,const Eigen::Vector3d& p,Eigen::Vector2d& pixel) {
    const Eigen::Vector3d local=f.worldToCamera.topLeftCorner<3,3>()*p+f.worldToCamera.topRightCorner<3,1>();
    if(!project(local,m,pixel.x(),pixel.y())||pixel.x()<12||pixel.y()<12||
       pixel.x()>=m.width-12||pixel.y()>=m.height-12)return false;
    const int x=static_cast<int>(std::lround(pixel.x())),y=static_cast<int>(std::lround(pixel.y()));
    double lo=std::numeric_limits<double>::infinity(),hi=0;int n=0;
    for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx) {
        const auto z=f.depth[(y+dy)*m.width+x+dx];
        if(std::isfinite(z)&&z>.15f){lo=std::min(lo,double(z));hi=std::max(hi,double(z));++n;}
    }
    return n>=8&&hi-lo<std::max(.05,local.z()*.012)&&std::abs(local.z()-lo)<std::max(.04,local.z()*.012);
}
double correlation(const std::array<double,25>& a,const std::array<double,25>& b) {
    const double ma=std::accumulate(a.begin(),a.end(),0.)/25,mb=std::accumulate(b.begin(),b.end(),0.)/25;
    double ab=0,aa=0,bb=0;
    for(int i=0;i<25;++i) {const double x=a[i]-ma,y=b[i]-mb;ab+=x*y;aa+=x*x;bb+=y*y;}
    return aa>625&&bb>625?ab/std::sqrt(aa*bb):-2.;
}
bool search(const Frame& target,const CameraModel& model,const std::array<Eigen::Vector3d,25>& patch,
            const std::array<double,25>& reference,Eigen::Vector2d& match,GeometryReport& report) {
    std::array<Eigen::Vector2d,25> pixels;
    for(int i=0;i<25;++i) {
        const Eigen::Vector3d p=target.worldToCamera.topLeftCorner<3,3>()*patch[i]+target.worldToCamera.topRightCorner<3,1>();
        if(!project(p,model,pixels[i].x(),pixels[i].y()))return false;
    }
    const auto score=[&](double dx,double dy) {
        std::array<double,25> values;
        for(int i=0;i<25;++i) {
            values[i]=sample(target,model,pixels[i].x()+dx,pixels[i].y()+dy);
            if(!std::isfinite(values[i]))return -2.;
        }
        return correlation(reference,values);
    };
    double scores[11][11],best=-2;int bx=0,by=0;
    for(int y=-5;y<=5;++y)for(int x=-5;x<=5;++x) {
        const double s=score(x,y);scores[y+5][x+5]=s;
        if(s>best){best=s;bx=x;by=y;}
    }
    if(best<.92||std::abs(bx)==5||std::abs(by)==5){++report.patchRejected;return false;}
    double second=-2;
    // Compare competing peaks, not the shoulder of the same smooth peak.
    // A broad shoulder is checked by the Hessian below; treating it as a
    // separate match rejects normal subpixel correspondences.
    for(int y=-4;y<=4;++y)for(int x=-4;x<=4;++x) {
        if((x-bx)*(x-bx)+(y-by)*(y-by)<=4)continue;
        const double s=scores[y+5][x+5];bool peak=true;
        for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx)
            if((dx||dy)&&scores[y+dy+5][x+dx+5]>s)peak=false;
        if(peak)second=std::max(second,s);
    }
    if(best-second<.025){++report.ambiguous;return false;}
    const double gx=.5*(score(bx+1,by)-score(bx-1,by));
    const double gy=.5*(score(bx,by+1)-score(bx,by-1));
    const double xx=score(bx+1,by)+score(bx-1,by)-2*best;
    const double yy=score(bx,by+1)+score(bx,by-1)-2*best;
    const double xy=.25*(score(bx+1,by+1)-score(bx+1,by-1)-score(bx-1,by+1)+score(bx-1,by-1));
    Eigen::Matrix2d h;h<<xx,xy,xy,yy;
    if(xx>=-.001||yy>=-.001||h.determinant()<1e-5){++report.curvatureRejected;return false;}
    const Eigen::Vector2d offset=-h.inverse()*Eigen::Vector2d(gx,gy);
    if(!offset.allFinite()||offset.cwiseAbs().maxCoeff()>.9)return false;
    Eigen::Vector2d shift=Eigen::Vector2d(bx,by)+offset;
    // Refine the correlation peak at subpixel scale. A single fit over
    // integer neighbours biases the forward/backward check on smooth images.
    constexpr double step=.2;
    for(int iteration=0;iteration<6;++iteration) {
        const double x=shift.x(),y=shift.y(),centre=score(x,y);
        const double px=score(x+step,y),nx=score(x-step,y),py=score(x,y+step),ny=score(x,y-step);
        Eigen::Vector2d gradient((px-nx)/(2*step),(py-ny)/(2*step));
        Eigen::Matrix2d curvature;
        curvature(0,0)=(px+nx-2*centre)/(step*step);
        curvature(1,1)=(py+ny-2*centre)/(step*step);
        curvature(0,1)=curvature(1,0)=(score(x+step,y+step)-score(x+step,y-step)-
            score(x-step,y+step)+score(x-step,y-step))/(4*step*step);
        if(curvature(0,0)>=0||curvature(1,1)>=0||curvature.determinant()<1e-6)break;
        const Eigen::Vector2d update=-curvature.inverse()*gradient;
        if(!update.allFinite()||update.norm()>.75)break;
        if(score(x+update.x(),y+update.y())<centre)break;
        shift+=update;if(update.norm()<.005)break;
    }
    if(shift.cwiseAbs().maxCoeff()>=4.8)return false;
    match=pixels[12]+shift;return true;
}
std::uint64_t hash(const Eigen::Vector3d& p) {
    std::uint64_t h=static_cast<std::uint64_t>(std::int64_t(std::floor(p.x()*8)))*73856093ULL^
        static_cast<std::uint64_t>(std::int64_t(std::floor(p.y()*8)))*19349663ULL^
        static_cast<std::uint64_t>(std::int64_t(std::floor(p.z()*8)))*83492791ULL;
    h^=h>>33;h*=0xff51afd7ed558ccdULL;h^=h>>33;return h;
}
std::vector<Feature> features(const Frame& frame,const CameraModel& model,
                            const pcl::PointCloud<pcl::PointXYZ>& cloud,pcl::KdTreeFLANN<pcl::PointXYZ>& tree) {
    std::vector<Feature> out;
    const auto supportedFeature=[&](const Eigen::Vector2d& pixel,Feature& f) {
        const int x=int(pixel.x()),y=int(pixel.y());std::vector<float> depths;
        for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx) {
            const float d=frame.depth[(y+dy)*model.width+x+dx];if(std::isfinite(d)&&d>.2f)depths.push_back(d);
        }
        if(depths.size()<5)return false;
        std::sort(depths.begin(),depths.end());Eigen::Vector3d direction;
        if(!ray(pixel,model,direction))return false;
        const Eigen::Vector3d guess=frame.worldToCamera.topLeftCorner<3,3>().transpose()*
            (direction*depths[depths.size()/2]-frame.worldToCamera.topRightCorner<3,1>());
        std::vector<int> ids(32);std::vector<float> distances(32);
        const int n=tree.nearestKSearch(pcl::PointXYZ(float(guess.x()),float(guess.y()),float(guess.z())),32,ids,distances);
        if(n<12||distances[11]>.15f*.15f)return false;
        Eigen::Vector3d mean=Eigen::Vector3d::Zero();int count=0;
        for(int k=0;k<n&&distances[k]<.15f*.15f;++k){mean+=cloud[ids[k]].getVector3fMap().cast<double>();++count;}
        mean/=count;Eigen::Matrix3d covariance=Eigen::Matrix3d::Zero();
        for(int k=0;k<count;++k){const Eigen::Vector3d d=cloud[ids[k]].getVector3fMap().cast<double>()-mean;covariance+=d*d.transpose();}
        covariance/=count;Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(covariance);
        const auto values=eigen.eigenvalues();
        if(eigen.info()!=Eigen::Success||values[1]<.00003||values[0]>.04*values[1]||values[0]>.0001)return false;
        f.pixel=pixel;f.plane.normal=eigen.eigenvectors().col(0);f.plane.distance=f.plane.normal.dot(mean);
        if(!intersect(frame.worldToCamera,direction,f.plane,f.world)||(f.world-guess).norm()>.04)return false;
        int k=0;
        for(int dy=-4;dy<=4;dy+=2)for(int dx=-4;dx<=4;dx+=2) {
            Eigen::Vector3d d;if(!ray(pixel+Eigen::Vector2d(dx,dy),model,d)||
                !intersect(frame.worldToCamera,d,f.plane,f.patch[k]))return false;
            f.values[k++]=sample(frame,model,pixel.x()+dx,pixel.y()+dy);
        }
        return correlation(f.values,f.values)>.99;
    };
    // Dense, bounded cells provide distributed observations. A strong corner
    // often lies on a depth discontinuity; retry distinct corners in the same
    // cell instead of discarding the cell when that corner lacks plane support.
    constexpr int cell=16;
    for(int cy=16;cy<model.height-16;cy+=cell)for(int cx=16;cx<model.width-16;cx+=cell) {
        std::vector<std::pair<double,Eigen::Vector2d>> candidates;
        for(int y=cy;y<std::min(cy+cell,model.height-16);y+=2)for(int x=cx;x<std::min(cx+cell,model.width-16);x+=2) {
            double xx=0,xy=0,yy=0;
            for(int dy=-2;dy<=2;dy+=2)for(int dx=-2;dx<=2;dx+=2) {
                const auto i=(y+dy)*model.width+x+dx;
                const double gx=(frame.gray[i+1]-frame.gray[i-1])*.5,gy=(frame.gray[i+model.width]-frame.gray[i-model.width])*.5;
                xx+=gx*gx;xy+=gx*gy;yy+=gy*gy;
            }
            const double score=.5*(xx+yy-std::sqrt((xx-yy)*(xx-yy)+4*xy*xy));
            if(score>40)candidates.emplace_back(score,Eigen::Vector2d(x,y));
        }
        std::sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){return a.first>b.first;});
        std::vector<Eigen::Vector2d> tried;
        for(const auto& candidate:candidates) {
            if(std::any_of(tried.begin(),tried.end(),[&](const auto& p){return (p-candidate.second).squaredNorm()<25;}))continue;
            tried.push_back(candidate.second);Feature f;
            if(supportedFeature(candidate.second,f)){out.push_back(std::move(f));break;}
            if(tried.size()>=4)break;
        }
    }
    return out;
}
bool transfer(const Match& m,const Eigen::Matrix4d& a,const Eigen::Matrix4d& b,
              const CameraModel& model,Eigen::Matrix<double,4,1>& error) {
    Eigen::Vector3d wa,wb;
    if(!intersect(a,m.rayA,m.plane,wa)||!intersect(b,m.rayB,m.plane,wb))return false;
    const Eigen::Vector3d pb=b.topLeftCorner<3,3>()*wa+b.topRightCorner<3,1>();
    const Eigen::Vector3d pa=a.topLeftCorner<3,3>()*wb+a.topRightCorner<3,1>();
    double u{},v{};
    if(!project(pb,model,u,v))return false;error.head<2>()=Eigen::Vector2d(u,v)-m.pb;
    if(!project(pa,model,u,v))return false;error.tail<2>()=Eigen::Vector2d(u,v)-m.pa;
    return error.allFinite();
}
struct Metrics {double mean{},p90{};std::vector<double> frame;std::vector<int> count;};
Metrics measure(const std::vector<Match>& matches,const std::vector<Frame>& frames,
                const std::vector<Pose>& states,const CameraModel& model,int partition) {
    Metrics result;result.frame.resize(frames.size());result.count.resize(frames.size());
    std::vector<Eigen::Matrix4d> poses;for(std::size_t i=0;i<frames.size();++i)poses.push_back(corrected(frames[i],states[i]));
    std::vector<double> errors;
    for(const auto& m:matches)if(m.partition==partition) {
        Eigen::Matrix<double,4,1> e;const double error=transfer(m,poses[m.a],poses[m.b],model,e)?e.norm()/std::sqrt(2.):20.;
        errors.push_back(error);for(int id:{m.a,m.b}){result.frame[id]+=error;++result.count[id];}
    }
    if(errors.empty())return result;
    result.mean=std::accumulate(errors.begin(),errors.end(),0.)/errors.size();std::sort(errors.begin(),errors.end());
    result.p90=errors[std::size_t(.9*(errors.size()-1))];
    for(std::size_t i=0;i<frames.size();++i)if(result.count[i])result.frame[i]/=result.count[i];
    return result;
}
bool improves(const Metrics& a,const Metrics& b) {
    return b.mean<a.mean*.97&&a.mean-b.mean>.02&&b.p90<=a.p90*1.02+.03;
}
bool safe(const Metrics& a,const Metrics& b) {
    for(std::size_t i=0;i<a.count.size();++i)if(a.count[i]>=8&&b.frame[i]>a.frame[i]*1.05+.05)return false;
    return true;
}
#if defined(OFFLINE_HAVE_CERES)
struct TransferCost {
    const Match* match;const Frame *a,*b;const CameraModel* model;
    bool operator()(const double* x,const double* y,double* residual)const {
        Pose pa,pb;std::copy_n(x,6,pa.begin());std::copy_n(y,6,pb.begin());
        Eigen::Matrix<double,4,1> e;
        if(!transfer(*match,corrected(*a,pa),corrected(*b,pb),*model,e))e.setConstant(20.);
        for(int i=0;i<4;++i)residual[i]=e[i]/.7;return true;
    }
};
struct Prior {
    template<typename T>bool operator()(const T* p,T* r)const {
        for(int i=0;i<3;++i){r[i]=p[i]/T(.00436332313);r[i+3]=p[i+3]/T(.010);}return true;
    }
};
#endif
} // namespace

GeometryReport refineGeometry(std::vector<Frame>& frames,const std::vector<Eigen::Vector3f>& world,
                              const CameraModel& model,const Config& config) {
    GeometryReport report;
#if !defined(OFFLINE_HAVE_CERES)
    (void)frames;(void)world;(void)model;(void)config;report.reason="ceres_unavailable";return report;
#else
    if(frames.size()<3||frames.size()>96||model.width<64||model.height<64||
       !std::isfinite(model.fx)||!std::isfinite(model.fy)||model.fx<=0||model.fy<=0||
       !std::isfinite(model.cx)||!std::isfinite(model.cy)||
       !std::all_of(model.distortion.begin(),model.distortion.end(),[](double x){return std::isfinite(x);})||
       config.maxPairGap<1||!std::isfinite(config.maxTranslation)||config.maxTranslation<=0||
       !std::isfinite(config.maxRotationDeg)||config.maxRotationDeg<=0||
       (!config.referenceWorldToCamera.empty()&&config.referenceWorldToCamera.size()!=frames.size())) {
        report.reason="invalid_geometry_input";return report;
    }
    for(const auto& f:frames)if(f.gray.size()!=std::size_t(model.width)*model.height||f.depth.size()!=f.gray.size()||
        !f.worldToCamera.allFinite()||(f.worldToCamera.row(3)-Eigen::RowVector4d(0,0,0,1)).norm()>1e-9||
        (f.worldToCamera.topLeftCorner<3,3>().transpose()*f.worldToCamera.topLeftCorner<3,3>()-Eigen::Matrix3d::Identity()).norm()>1e-3||
        f.worldToCamera.topLeftCorner<3,3>().determinant()<.999||
        !std::all_of(f.gray.begin(),f.gray.end(),[](float v){return std::isfinite(v)&&v>=0&&v<=255;})) {
        report.reason="invalid_geometry_frame";return report;
    }
    for(const auto& reference:config.referenceWorldToCamera)if(!reference.allFinite()||
        (reference.row(3)-Eigen::RowVector4d(0,0,0,1)).norm()>1e-9||
        (reference.topLeftCorner<3,3>().transpose()*reference.topLeftCorner<3,3>()-Eigen::Matrix3d::Identity()).norm()>1e-3||
        reference.topLeftCorner<3,3>().determinant()<.999) {
        report.reason="invalid_geometry_reference";return report;
    }
    auto cloud=pcl::make_shared<pcl::PointCloud<pcl::PointXYZ>>();cloud->reserve(world.size());
    for(const auto& p:world)if(p.allFinite())cloud->emplace_back(p.x(),p.y(),p.z());
    if(cloud->size()<32){report.reason="insufficient_geometry";return report;}
    pcl::KdTreeFLANN<pcl::PointXYZ> tree;tree.setInputCloud(cloud);
    std::vector<std::vector<Feature>> keypoints;keypoints.reserve(frames.size());
    for(const auto& frame:frames)keypoints.push_back(features(frame,model,*cloud,tree));
    std::vector<Match> matches;std::vector<int> counts(frames.size());std::vector<std::unordered_set<int>> cells(frames.size());
    for(int a=0;a<int(frames.size());++a)for(int b=a+1;b<int(frames.size())&&b<=a+config.maxPairGap;++b) {
        for(const auto& f:keypoints[a]) {
            Eigen::Vector2d predicted;if(!visible(frames[b],model,f.world,predicted))continue;
            ++report.attempted;Eigen::Vector2d pixel;
            if(!search(frames[b],model,f.patch,f.values,pixel,report))continue;
            Eigen::Vector3d direction,centre;if(!ray(pixel,model,direction)||!intersect(frames[b].worldToCamera,direction,f.plane,centre))continue;
            Feature reverse;reverse.pixel=pixel;bool valid=true;int k=0;
            for(int dy=-4;dy<=4;dy+=2)for(int dx=-4;dx<=4;dx+=2) {
                Eigen::Vector3d d;
                if(!ray(pixel+Eigen::Vector2d(dx,dy),model,d)||!intersect(frames[b].worldToCamera,d,f.plane,reverse.patch[k]))valid=false;
                reverse.values[k++]=sample(frames[b],model,pixel.x()+dx,pixel.y()+dy);
            }
            Eigen::Vector2d back;if(!valid||!search(frames[a],model,reverse.patch,reverse.values,back,report)||(back-f.pixel).norm()>.65){++report.cycleRejected;continue;}
            Match m;m.a=a;m.b=b;m.pa=f.pixel;m.pb=pixel;m.plane=f.plane;m.world=f.world;
            if(!ray(m.pa,model,m.rayA)||!ray(m.pb,model,m.rayB))continue;
            const auto split=hash(f.world)%5;m.partition=split<3?0:split==3?1:2;
            matches.push_back(m);
            if(m.partition==0)for(int id:{a,b}) {
                ++counts[id];const auto p=id==a?m.pa:m.pb;cells[id].insert(int(p.y()/32)*(model.width/32+1)+int(p.x()/32));
            }
        }
    }
    report.matches=int(matches.size());
    for(const auto& m:matches){if(m.partition==0)++report.training;else if(m.partition==1)++report.tuning;else ++report.validation;}
    if(report.training<80||report.tuning<25||report.validation<25){report.reason="insufficient_verified_matches";return report;}
    std::vector<Pose> states(frames.size());const auto original=states;
    const auto tuneBefore=measure(matches,frames,states,model,1);
    std::vector<bool> eligible(frames.size());
    for(std::size_t i=0;i<frames.size();++i)eligible[i]=counts[i]>=16&&cells[i].size()>=6&&tuneBefore.count[i]>=8;
    report.eligibleFrames=int(std::count(eligible.begin(),eligible.end(),true));
    report.frameTraining=counts;report.frameTuning=tuneBefore.count;
    if(report.eligibleFrames==0){report.reason="insufficient_distributed_matches";return report;}
    std::vector<int> parent(frames.size());std::iota(parent.begin(),parent.end(),0);
    const auto find=[&](int i){while(parent[i]!=i)i=parent[i];return i;};
    for(const auto& m:matches)if(m.partition==0&&eligible[m.a]&&eligible[m.b])parent[find(m.b)]=find(m.a);
    std::vector<bool> anchors(frames.size()),fixedSupport(frames.size());
    for(const auto& m:matches)if(m.partition==0&&eligible[m.a]!=eligible[m.b])
        fixedSupport[find(eligible[m.a]?m.a:m.b)]=true;
    for(int i=0;i<int(frames.size());++i)if(eligible[i]&&!fixedSupport[find(i)])anchors[find(i)]=true;
    // Fixed neighbours are valid geometric constraints. The old condition
    // discarded all matches to a camera that lacked enough evidence to move.
    std::vector<Match> affected;
    for(const auto& m:matches)if((eligible[m.a]&&!anchors[m.a])||(eligible[m.b]&&!anchors[m.b]))affected.push_back(m);
    for(const auto& m:matches)if(m.partition==2)report.auditObservations.push_back({
        frames[m.a].id,frames[m.b].id,m.pa,m.pb,m.plane.normal,m.plane.distance,
        (eligible[m.a]&&!anchors[m.a])||(eligible[m.b]&&!anchors[m.b])});
    report.optimizedMatches=int(affected.size());
    const auto affectedTuneBefore=measure(affected,frames,states,model,1);
    report.tuningBefore=affectedTuneBefore.mean;
    if(std::accumulate(affectedTuneBefore.count.begin(),affectedTuneBefore.count.end(),0)<50) {
        report.reason="insufficient_affected_tuning";return report;
    }
    ceres::Problem problem;
    for(std::size_t i=0;i<states.size();++i) {
        auto& p=states[i];problem.AddResidualBlock(new ceres::AutoDiffCostFunction<Prior,6,6>(new Prior),nullptr,p.data());
        if(!eligible[i]||anchors[i])problem.SetParameterBlockConstant(p.data());
        for(int k=0;k<6;++k) {
            const double limit=k<3?config.maxRotationDeg*pi/180.:config.maxTranslation;
            problem.SetParameterLowerBound(p.data(),k,-limit);problem.SetParameterUpperBound(p.data(),k,limit);
        }
    }
    for(const auto& m:affected)if(m.partition==0) {
        auto* functor=new TransferCost{&m,&frames[m.a],&frames[m.b],&model};
        problem.AddResidualBlock(new ceres::NumericDiffCostFunction<TransferCost,ceres::CENTRAL,4,6,6>(functor),
            new ceres::HuberLoss(1.5),states[m.a].data(),states[m.b].data());
    }
    ceres::Solver::Options options;options.max_num_iterations=25;options.num_threads=2;
    options.linear_solver_type=ceres::SPARSE_NORMAL_CHOLESKY;ceres::Solver::Summary summary;
    ceres::Solve(options,&problem,&summary);
    if(!summary.IsSolutionUsable()){report.reason="geometry_solver_failed";return report;}
    const auto optimized=states;const auto trainBefore=measure(affected,frames,original,model,0);
    report.frameTuningBefore=affectedTuneBefore.frame;
    report.trainingBefore=trainBefore.mean;
    for(double scale=1.;scale>=1./64.;scale*=.5) {
        bool bounded=true;report.maxTranslation=0;report.maxRotationDeg=0;
        for(std::size_t i=0;i<states.size();++i) {
            for(int k=0;k<6;++k)states[i][k]=optimized[i][k]*scale;
            const auto& p=states[i];const double angle=Eigen::Vector3d(p[0],p[1],p[2]).norm()*180./pi;
            const double shift=Eigen::Vector3d(p[3],p[4],p[5]).norm();
            bounded=bounded&&std::isfinite(shift)&&std::isfinite(angle)&&shift<=config.maxTranslation&&angle<=config.maxRotationDeg;
            if(!config.referenceWorldToCamera.empty()) {
                const Eigen::Matrix4d total=corrected(frames[i],states[i])*config.referenceWorldToCamera[i].inverse();
                const double totalAngle=Eigen::AngleAxisd(total.topLeftCorner<3,3>()).angle()*180./pi;
                const double totalShift=total.topRightCorner<3,1>().norm();
                bounded=bounded&&total.allFinite()&&totalShift<=config.maxTranslation&&totalAngle<=config.maxRotationDeg;
            }
            report.maxTranslation=std::max(report.maxTranslation,shift);report.maxRotationDeg=std::max(report.maxRotationDeg,angle);
        }
        if(!bounded)continue;
        const auto tuneAfter=measure(affected,frames,states,model,1),trainAfter=measure(affected,frames,states,model,0);
        report.tuningAfter=tuneAfter.mean;report.trainingAfter=trainAfter.mean;
        report.frameTuningAfter=tuneAfter.frame;
        if(!improves(affectedTuneBefore,tuneAfter)||!safe(affectedTuneBefore,tuneAfter)||trainAfter.mean>=trainBefore.mean)continue;
        report.acceptedScale=scale;break;
    }
    if(report.acceptedScale==0){report.reason="geometry_no_safe_step";return report;}
    const auto before=measure(affected,frames,original,model,2),after=measure(affected,frames,states,model,2);
    report.beforeMean=before.mean;report.afterMean=after.mean;report.beforeP90=before.p90;report.afterP90=after.p90;
    report.frameAudit=before.count;
    if(std::accumulate(before.count.begin(),before.count.end(),0)<50||!improves(before,after)||!safe(before,after)) {
        report.reason="geometry_audit_rejected";return report;
    }
    for(std::size_t i=0;i<frames.size();++i)if(eligible[i]&&!anchors[i]) {
        const auto updated=corrected(frames[i],states[i]);
        if((updated-frames[i].worldToCamera).norm()>1e-7)++report.changedFrames;
        frames[i].worldToCamera=updated;
    }
    report.accepted=true;report.reason="accepted";return report;
#endif
}
} // namespace offline_rgb
