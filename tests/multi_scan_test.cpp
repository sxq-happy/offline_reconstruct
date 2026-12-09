#include "../src/multi_scan_refinement.h"
#include <Eigen/Geometry>
#include <iostream>
#include <random>
#include <stdexcept>

int main() {
    std::cout << std::unitbuf;
    using namespace offline_joint;
    auto require=[](bool ok,const char* s) {
        if(!ok) throw std::runtime_error(s);
        std::cout<<"PASS: "<<s<<'\n';
    };
    std::mt19937 rng(37);
    std::normal_distribution<float> noise(0,.002f);
    std::vector<Frame> frames;
    double before=0;
    for(int i=0;i<11;++i) {
        Frame f;f.id=i;f.fixed=i==0 || i==10;
        const double error=.009*std::sin(i*3.141592653589793/10);
        f.pose(0,3)=error;f.pose(1,3)=-error*.7;f.pose(2,3)=error*.5;
        before+=f.pose.block<3,1>(0,3).squaredNorm();
        for(int a=0;a<46;++a) for(int b=0;b<46;++b) {
            const float u=.04f*a+.013f,v=.04f*b+.019f;
            f.points.emplace_back(u+noise(rng),v+noise(rng),.13f+noise(rng));
            f.points.emplace_back(2.13f+noise(rng),u+noise(rng),v+noise(rng));
            f.points.emplace_back(u+noise(rng),-.13f+noise(rng),v+noise(rng));
        }
        frames.push_back(std::move(f));
    }
    const auto original=frames;
    const auto result=refine(frames);
    double after=0;
    for(const auto& f:frames) after+=f.pose.block<3,1>(0,3).squaredNorm();
    std::cout<<"accepted="<<result.accepted<<" planes="<<result.planes
             <<" withheld="<<result.validation_points<<" validation="<<result.validation_before
             <<" -> "<<result.validation_after<<" pose_squared="<<before<<" -> "<<after<<'\n';
    require(result.accepted && after<before*.8,"joint optimization reduces known multi-frame pose errors");
    require(result.iterations>0 && result.objective_after<result.objective_before,
            "accepted steps lower the fixed-observation robust objective");
    require(result.validation_planes>=8 && result.validation_points>=200,
            "validation uses complete spatial patches excluded from the training objective");
    require((frames.front().pose-original.front().pose).norm()==0 &&
            (frames.back().pose-original.back().pose).norm()==0,"window boundary poses remain exact anchors");
    bool unchanged=true;
    for(std::size_t i=0;i<frames.size();++i)
        for(std::size_t j=0;j<frames[i].points.size();++j)
            unchanged &= (frames[i].points[j]-original[i].points[j]).squaredNorm()==0;
    require(unchanged,"optimization changes poses without smoothing or moving scan-local returns");
    auto insufficient=original;
    for(auto& f:insufficient) f.points.resize(10);
    const auto rejected=refine(insufficient);
    require(!rejected.accepted,"insufficient observations reject the window");
    for(std::size_t i=0;i<insufficient.size();++i)
        require((insufficient[i].pose-original[i].pose).norm()==0,"rejected solve preserves original pose");
    auto stationary=original;
    for(auto& f:stationary) f.fixed=true;
    require(!refine(stationary).accepted,"fully fixed static interval is preserved");
    auto wall=original;
    // Select only the horizontal face, leaving translation in x/y unobservable.
    for(auto& f:wall) {
        std::vector<Eigen::Vector3f> points;
        for(std::size_t j=0;j<f.points.size();j+=3) points.push_back(f.points[j]);
        f.points=std::move(points);
        f.pose(0,3)=.006;
        f.pose(1,3)=-.004;
    }
    const auto w=refine(wall);
    double tangent=0;
    for(const auto& f:wall)
        tangent=std::max(tangent,std::hypot(f.pose(0,3)-.006,f.pose(1,3)+.004));
    std::cout<<"single-wall maximum tangent correction="<<tangent<<'\n';
    require(tangent<1e-5,"single-wall degeneracy preserves unobservable tangential motion");
    std::cout<<"single-wall accepted="<<w.accepted<<'\n';
}
