#include "../src/spatial_bundle.h"
#include <iostream>
#include <random>
#include <stdexcept>
int main() {
    using namespace offline_joint;
    const auto require=[](bool ok,const char* message) {
        if(!ok)throw std::runtime_error(message);std::cout<<"PASS: "<<message<<std::endl;
    };
    std::mt19937 rng(735);std::normal_distribution<float> noise(0,.004f);
    std::vector<Frame> frames;
    for(int i=0;i<24;++i) {
        Frame f;f.id=i;f.fixed=i<3;
        const double t=i<3?0:.018*std::sin(i*.18);
        f.pose(0,3)=t;f.pose(1,3)=-t*.7;f.pose(2,3)=t*.5;
        // First/last visits to the same surfaces; retain exact scan returns.
        for(int x=0;x<28;++x)for(int y=0;y<28;++y) {
            const float a=x*.06f+.017f,b=y*.06f+.023f;
            f.points.emplace_back(a+noise(rng),b+noise(rng),.17f+noise(rng));
            f.points.emplace_back(2.17f+noise(rng),a+noise(rng),b+noise(rng));
            f.points.emplace_back(a+noise(rng),-.17f+noise(rng),b+noise(rng));
        }
        frames.push_back(std::move(f));
    }
    const auto original=frames;
    double before=0;for(const auto& f:frames)before+=f.pose.block<3,1>(0,3).squaredNorm();
    offline_bundle::Config c;c.pointsPerFrame=3000;
    const auto r=offline_bundle::refine(frames,c);
    double after=0;for(const auto& f:frames)after+=f.pose.block<3,1>(0,3).squaredNorm();
    std::cout<<r.reason<<" planes="<<r.planes<<" withheld="<<r.validationPlanes<<'/'<<r.validationPoints
             <<" heldout="<<r.before<<" -> "<<r.after<<" pose="<<before<<" -> "<<after<<std::endl;
    require(r.accepted && after<before*.75,"global spatial constraints reduce known revisit misalignment");
    require(r.validationPlanes>=10 && r.validationPoints>=200,"whole spatial patches remain held out");
    bool unchanged=true;
    for(std::size_t i=0;i<frames.size();++i) {
        if(original[i].fixed)require((frames[i].pose-original[i].pose).norm()<1e-12,"static anchor stays fixed");
        for(std::size_t j=0;j<frames[i].points.size();++j)
            unchanged &= (frames[i].points[j]-original[i].points[j]).squaredNorm()==0;
    }
    require(unchanged,"scan returns stay unchanged");
    auto wall=original;
    for(auto& f:wall) {
        std::vector<Eigen::Vector3f> points;
        for(std::size_t j=0;j<f.points.size();j+=3)points.push_back(f.points[j]);
        f.points=std::move(points);f.pose(0,3)=0;f.pose(1,3)=0;
    }
    const auto w=offline_bundle::refine(wall,c);
    double tangent=0;for(const auto& f:wall)tangent=std::max(tangent,f.pose.block<2,1>(0,3).norm());
    std::cout<<"wall "<<w.reason<<" tangent="<<tangent<<std::endl;
    require(tangent<.0005,"single-plane ambiguity does not invent tangential motion");
    auto fixed=original;for(auto& f:fixed)f.fixed=true;
    require(!offline_bundle::refine(fixed,c).accepted,"fully fixed interval is preserved");
    auto sparse=original;for(auto& f:sparse)f.points.resize(5);
    require(!offline_bundle::refine(sparse,c).accepted,"unsupported geometry rejects the solve");
}
