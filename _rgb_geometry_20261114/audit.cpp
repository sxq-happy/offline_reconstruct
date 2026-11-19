#include "rgb_refinement.h"
#include <Eigen/Geometry>
#include <QCoreApplication>
#include <QImage>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
namespace fs=std::filesystem;
int main(int argc,char** argv) {
    QCoreApplication app(argc,argv);
    if(argc<2)return 2;
    const fs::path root=argv[1];std::ifstream input(root/"frames.bin",std::ios::binary);
    auto read=[&](auto& value){input.read(reinterpret_cast<char*>(&value),sizeof(value));};
    offline_rgb::CameraModel model;read(model.width);read(model.height);read(model.fx);read(model.fy);read(model.cx);read(model.cy);
    for(auto& d:model.distortion)read(d);
    std::uint32_t n{},count{};read(n);read(count);std::vector<Eigen::Vector3f> world;world.reserve(count);
    for(std::uint32_t i=0;i<count;++i){float x,y,z;read(x);read(y);read(z);world.emplace_back(x,y,z);}
    std::vector<offline_rgb::Frame> frames;
    for(std::uint32_t i=0;i<n;++i) {
        offline_rgb::Frame f;read(f.id);
        for(int y=0;y<4;++y)for(int x=0;x<4;++x)read(f.worldToCamera(y,x));
        std::uint32_t len{};read(len);std::string path(len,' ');input.read(path.data(),len);
        QImage image(QString::fromStdString(path));image=image.convertToFormat(QImage::Format_RGB888);
        if(image.width()!=model.width||image.height()!=model.height)return 3;
        f.gray.resize(std::size_t(model.width)*model.height);f.depth.resize(f.gray.size());
        for(int y=0;y<model.height;++y){const auto* row=image.constScanLine(y);
            for(int x=0;x<model.width;++x)f.gray[y*model.width+x]=.299f*row[x*3]+.587f*row[x*3+1]+.114f*row[x*3+2];}
        input.read(reinterpret_cast<char*>(f.depth.data()),f.depth.size()*sizeof(float));frames.push_back(std::move(f));
    }
    if(!input)return 4;
    const auto original=frames;const auto r=offline_rgb::refineGeometry(frames,world,model);
    std::cout<<std::setprecision(9)<<"geometry "<<r.reason<<" attempted "<<r.attempted<<" matches "<<r.matches
        <<" eligible "<<r.eligibleFrames<<" active "<<r.optimizedMatches<<" train "<<r.trainingBefore<<" -> "<<r.trainingAfter
        <<" tuning "<<r.tuningBefore<<" -> "<<r.tuningAfter<<" audit "<<r.beforeMean<<" -> "<<r.afterMean
        <<" changed "<<r.changedFrames<<" scale "<<r.acceptedScale<<std::endl;
    std::ofstream observations(root/"frozen_audit.csv");observations<<std::setprecision(17)
        <<"image_a,image_b,u_a,v_a,u_b,v_b,n_x,n_y,n_z,distance,affected\n";
    for(const auto& o:r.auditObservations)observations<<o.imageA<<','<<o.imageB<<','
        <<o.pixelA.x()<<','<<o.pixelA.y()<<','<<o.pixelB.x()<<','<<o.pixelB.y()<<','
        <<o.normal.x()<<','<<o.normal.y()<<','<<o.normal.z()<<','<<o.distance<<','<<o.affected<<'\n';
    std::ofstream out(root/"frame_diagnostic.csv");out<<"id,train,tune,audit,tune_before,tune_after\n";
    for(std::size_t i=0;i<frames.size();++i)out<<frames[i].id<<','<<(i<r.frameTraining.size()?r.frameTraining[i]:0)<<','
        <<(i<r.frameTuning.size()?r.frameTuning[i]:0)<<','<<(i<r.frameAudit.size()?r.frameAudit[i]:0)<<','
        <<(i<r.frameTuningBefore.size()?r.frameTuningBefore[i]:0)<<','<<(i<r.frameTuningAfter.size()?r.frameTuningAfter[i]:0)<<'\n';
    std::ofstream poses(root/"camera_corrected.bin",std::ios::binary);
    for(const auto& f:frames)for(int y=0;y<4;++y)for(int x=0;x<4;++x){const double p=f.worldToCamera(y,x);poses.write(reinterpret_cast<const char*>(&p),8);}
    // Audit-only tool never edits capture files or production calibration.
    return 0;
}
