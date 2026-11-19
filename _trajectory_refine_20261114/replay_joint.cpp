// Reuse saved, unfiltered per-return observations. No ROS or RGB dependency.
#include "../multi_scan_refinement.h"
#include <Eigen/Geometry>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
namespace fs=std::filesystem;
int main(int argc,char** argv) {
    if(argc<3) return 2;
    const fs::path input=argv[1],output=argv[2];fs::create_directories(output);
    std::vector<offline_joint::Frame> frames;
    std::vector<std::string> stamps;
    std::ifstream csv(input/"poses.csv");std::string line;std::getline(csv,line);
    while(std::getline(csv,line)) {
        std::stringstream row(line);std::vector<std::string> v;std::string part;
        while(std::getline(row,part,',')) v.push_back(part);
        if(v.size()!=13) return 3;
        offline_joint::Frame f;f.id=std::stoi(v[0]);f.fixed=v[2]=="1";
        f.pose.block<3,1>(0,3)=Eigen::Vector3d(std::stod(v[6]),std::stod(v[7]),std::stod(v[8]));
        f.pose.block<3,3>(0,0)=Eigen::Quaterniond(std::stod(v[12]),std::stod(v[9]),
                                              std::stod(v[10]),std::stod(v[11])).normalized().toRotationMatrix();
        frames.push_back(f);stamps.push_back(v[1]);
    }
    const auto original=frames;
    std::ifstream points(input/"observations.bin",std::ios::binary);
    std::uint32_t id;std::array<float,3> p;std::array<char,12> tail;
    while(points.read(reinterpret_cast<char*>(&id),4)) {
        points.read(reinterpret_cast<char*>(p.data()),12);points.read(tail.data(),12);
        if(!points || id>=frames.size()) return 4;
        const auto& pose=original[id].pose;
        frames[id].points.push_back((pose.block<3,3>(0,0).transpose()*
            (Eigen::Vector3d(p[0],p[1],p[2])-pose.block<3,1>(0,3))).cast<float>());
    }
    const int window=argc>3?std::stoi(argv[3]):25,stride=window/2;
    if(window<5 || stride<1)return 5;
    std::ofstream audit(output/"windows.csv");
    audit<<"first,last,accepted,reason,planes,withheld,before,after,cost_before,cost_after,iterations\n";
    int accepted=0;
    for(int first=1;first+4<int(frames.size());first+=stride) {
        const int last=std::min(int(frames.size()),first+window);
        std::vector<offline_joint::Frame> subset(frames.begin()+first,frames.begin()+last);
        bool moving=false;for(const auto& f:subset)moving|=!f.fixed;
        if(!moving)continue;
        const auto r=offline_joint::refine(subset);
        bool commit=r.accepted;
        for(const auto& f:subset) {
            const auto& o=original[f.id].pose;
            const double angle=Eigen::AngleAxisd(f.pose.block<3,3>(0,0)*o.block<3,3>(0,0).transpose()).angle();
            if((f.pose.block<3,1>(0,3)-o.block<3,1>(0,3)).norm()>.025 || angle>.0087)commit=false;
        }
        if(commit) {++accepted;for(const auto& f:subset)frames[f.id].pose=f.pose;}
        audit<<first<<','<<last-1<<','<<commit<<','<<r.reason<<','<<r.planes<<','<<r.validation_points
             <<','<<r.validation_before<<','<<r.validation_after<<','<<r.objective_before<<','<<r.objective_after
             <<','<<r.iterations<<'\n';
        std::cout<<first<<'-'<<last-1<<' '<<commit<<' '<<r.reason<<" heldout "<<r.validation_before
                 <<" -> "<<r.validation_after<<std::endl;
        if(last==int(frames.size()))break;
    }
    points.clear();points.seekg(0);std::ofstream out(output/"observations.bin",std::ios::binary);
    while(points.read(reinterpret_cast<char*>(&id),4)) {
        points.read(reinterpret_cast<char*>(p.data()),12);points.read(tail.data(),12);
        if(!points)return 4;
        const Eigen::Matrix4d correction=frames[id].pose*original[id].pose.inverse();
        const Eigen::Vector3d q=correction.block<3,3>(0,0)*Eigen::Vector3d(p[0],p[1],p[2])+correction.block<3,1>(0,3);
        for(int axis=0;axis<3;++axis)p[axis]=float(q[axis]);
        out.write(reinterpret_cast<char*>(&id),4);out.write(reinterpret_cast<char*>(p.data()),12);out.write(tail.data(),12);
    }
    std::ofstream poses(output/"poses.csv");poses<<"id,stamp,locked,usable,fitness,rmse,tx,ty,tz,qx,qy,qz,qw\n"<<std::setprecision(17);
    for(const auto& f:frames) {
        const Eigen::Quaterniond q(f.pose.block<3,3>(0,0));
        poses<<f.id<<','<<stamps[f.id]<<','<<f.fixed<<','<<(f.id>0)<<",0,0,"
             <<f.pose(0,3)<<','<<f.pose(1,3)<<','<<f.pose(2,3)<<','<<q.x()<<','<<q.y()<<','<<q.z()<<','<<q.w()<<'\n';
    }
    std::cout<<"accepted windows "<<accepted<<std::endl;
}
