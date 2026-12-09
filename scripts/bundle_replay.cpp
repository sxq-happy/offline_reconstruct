#include "../src/spatial_bundle.h"
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
namespace fs=std::filesystem;
int main(int argc,char**argv) {
    try {
        if(argc<3)throw std::runtime_error("bundle_replay AUDIT NEW_OUTPUT [BASELINE_POSES] [KNOT_STRIDE] [CELL_SIZE]");
        const fs::path input=argv[1],output=argv[2];
        if(fs::exists(output))throw std::runtime_error("output already exists");
        fs::create_directories(output);
        std::vector<offline_joint::Frame> frames;std::vector<Eigen::Matrix4d> original;
        std::ifstream csv(input/"poses.csv");std::string line;std::getline(csv,line);
        std::map<int,std::size_t> byId;
        while(std::getline(csv,line)) {
            std::stringstream row(line);std::vector<std::string> v;std::string part;
            while(std::getline(row,part,','))v.push_back(part);
            if(v.size()!=13)throw std::runtime_error("invalid pose row");
            if(v[3]!="1")continue;
            offline_joint::Frame f;f.id=std::stoi(v[0]);f.fixed=v[2]=="1";
            f.pose.block<3,1>(0,3)=Eigen::Vector3d(std::stod(v[6]),std::stod(v[7]),std::stod(v[8]));
            f.pose.block<3,3>(0,0)=Eigen::Quaterniond(std::stod(v[12]),std::stod(v[9]),std::stod(v[10]),std::stod(v[11])).normalized().toRotationMatrix();
            byId[f.id]=frames.size();original.push_back(f.pose);frames.push_back(std::move(f));
        }
        std::ifstream points(input/"observations.bin",std::ios::binary);
        std::uint32_t id;std::array<float,3> p;std::array<char,12> tail;
        while(points.read(reinterpret_cast<char*>(&id),4)) {
            points.read(reinterpret_cast<char*>(p.data()),12);points.read(tail.data(),12);
            if(!points || !byId.count(int(id)))throw std::runtime_error("invalid observation");
            const auto i=byId.at(int(id));const auto& pose=original[i];
            frames[i].points.push_back((pose.block<3,3>(0,0).transpose()*(Eigen::Vector3d(p[0],p[1],p[2])-pose.block<3,1>(0,3))).cast<float>());
        }
        if(argc>3) {
            std::ifstream baseline(argv[3]);std::getline(baseline,line);
            while(std::getline(baseline,line)) {
                std::stringstream row(line);std::vector<std::string> v;std::string part;
                while(std::getline(row,part,','))v.push_back(part);
                if(v.size()!=11)throw std::runtime_error("invalid baseline row");
                if(!byId.count(std::stoi(v[0])))continue;
                auto& f=frames[byId.at(std::stoi(v[0]))];
                f.pose.block<3,1>(0,3)=Eigen::Vector3d(std::stod(v[2]),std::stod(v[3]),std::stod(v[4]));
                f.pose.block<3,3>(0,0)=Eigen::Quaterniond(std::stod(v[8]),std::stod(v[5]),std::stod(v[6]),std::stod(v[7])).normalized().toRotationMatrix();
            }
        }
        for(auto& f:frames) {
            std::vector<Eigen::Vector3f> sampled;
            const auto stride=std::max<std::size_t>(1,(f.points.size()+2399)/2400);
            for(std::size_t j=0;j<f.points.size();j+=stride)sampled.push_back(f.points[j]);
            f.points=std::move(sampled);
        }
        const auto before=frames;
        offline_bundle::Config config;
        if(argc>4)config.correctionStride=std::stoi(argv[4]);
        if(argc>5)config.cellSize=std::stod(argv[5]);
        auto r=offline_bundle::refine(frames,config);
        std::cout<<r.reason<<" planes="<<r.planes<<" withheld="<<r.validationPlanes<<'/'<<r.validationPoints<<' '<<r.before<<" -> "<<r.after<<std::endl;
        std::ofstream report(output/"report.json");report<<std::setprecision(15);
        report<<"{\n\"accepted\":"<<(r.accepted?"true":"false")<<",\n\"reason\":\""<<r.reason<<"\",\n\"before\":"<<r.before<<",\n\"after\":"<<r.after<<",\n\"trials\":[";
        for(std::size_t i=0;i<r.trials.size();++i) {
            const auto& t=r.trials[i];if(i)report<<',';
            report<<"{\"scale\":"<<t.scale<<",\"before\":"<<t.before<<",\"after\":"<<t.after<<",\"regressed_frames\":[";
            for(std::size_t j=0;j<t.regressedFrames.size();++j) {if(j)report<<',';report<<t.regressedFrames[j];}
            report<<"]}";
        }
        report<<"]\n}";
        std::ofstream poses(output/"corrections.csv");poses<<std::setprecision(15)<<"id,fixed,tx,ty,tz,rx,ry,rz\n";
        for(std::size_t i=0;i<frames.size();++i) {
            Eigen::AngleAxisd a(frames[i].pose.block<3,3>(0,0)*before[i].pose.block<3,3>(0,0).transpose());
            const auto t=(frames[i].pose.block<3,1>(0,3)-before[i].pose.block<3,1>(0,3)).eval();const auto v=(a.axis()*a.angle()).eval();
            poses<<frames[i].id<<','<<frames[i].fixed<<','<<t.x()<<','<<t.y()<<','<<t.z()<<','<<v.x()<<','<<v.y()<<','<<v.z()<<'\n';
        }
        return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
