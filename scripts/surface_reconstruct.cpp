// Apply the exact production surface model to an exported cloud. The aligned
// XYZ sidecar preserves the input vertex order, including every unchanged
// point, so quality checks cannot select a different/easier set of returns.
#include "../src/surface_fusion.h"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>

namespace fs=std::filesystem;
using Point=offline_surface::Point;
struct Key {
    int x,y,z;
    bool operator==(const Key& b)const{return x==b.x&&y==b.y&&z==b.z;}
};
struct Hash {
    std::size_t operator()(const Key& k)const {
        return std::size_t(k.x)*73856093U ^ std::size_t(k.y)*19349663U ^ std::size_t(k.z)*83492791U;
    }
};
int typeSize(const std::string& name) {
    if(name=="float"||name=="float32"||name=="uint"||name=="int")return 4;
    if(name=="uchar"||name=="uint8"||name=="char")return 1;
    if(name=="double"||name=="float64")return 8;
    if(name=="short"||name=="ushort")return 2;
    throw std::runtime_error("unsupported PLY property type "+name);
}
int main(int argc,char** argv) {
  try {
    if(argc<3)throw std::runtime_error("surface_reconstruct INPUT.ply NEW_DIRECTORY [radius_m] [legacy|wide|multiscale|guarded|corners|details|layers|features]");
    if(argc>4&&std::string(argv[4])!="legacy"&&std::string(argv[4])!="wide"&&std::string(argv[4])!="multiscale"&&std::string(argv[4])!="guarded"&&std::string(argv[4])!="corners"&&std::string(argv[4])!="details"&&std::string(argv[4])!="layers"&&std::string(argv[4])!="features")
        throw std::runtime_error("unknown surface reconstruction mode");
    const fs::path source=argv[1],out=argv[2];
    if(fs::exists(out))throw std::runtime_error("output exists; choose a new directory");
    std::vector<Point> points;
    if(fs::is_directory(source)) {
        // Use genuine accepted production records. Do not infer sensor rays
        // from exported XYZ; that would invalidate the physical-face gate.
        std::vector<fs::path> chunks;
        for(const auto& entry:fs::directory_iterator(source))
            if(entry.path().extension()==".vxf")chunks.push_back(entry.path());
        std::sort(chunks.begin(),chunks.end());
        for(const auto& path:chunks) {
            std::ifstream in(path,std::ios::binary);char magic[4];std::uint32_t version;std::uint64_t n;
            in.read(magic,4);in.read(reinterpret_cast<char*>(&version),4);in.read(reinterpret_cast<char*>(&n),8);
            if(!in||std::memcmp(magic,"VXF4",4)||version!=4||n>100000000||fs::file_size(path)!=16+n*sizeof(Point))
                throw std::runtime_error("invalid VXF4 audit chunk");
            const auto start=points.size();points.resize(start+std::size_t(n));
            in.read(reinterpret_cast<char*>(points.data()+start),n*sizeof(Point));
            if(!in)throw std::runtime_error("truncated VXF4 audit chunk");
        }
        if(points.empty())throw std::runtime_error("no audit records");
    } else {
    std::ifstream input(source,std::ios::binary);
    if(!input)throw std::runtime_error("cannot read input");
    std::string line;std::size_t count=0,stride=0;bool vertex=false,binary=false;
    std::unordered_map<std::string,std::pair<std::string,int>> fields;
    while(std::getline(input,line)) {
        if(!line.empty()&&line.back()=='\r')line.pop_back();
        std::istringstream row(line);std::string key,a,b;row>>key>>a>>b;
        if(key=="format")binary=a=="binary_little_endian";
        if(key=="element") {vertex=a=="vertex";if(vertex)count=std::stoull(b);}
        if(key=="property"&&vertex) {fields[b]={a,int(stride)};stride+=typeSize(a);}
        if(line=="end_header")break;
    }
    if(!binary||!count||stride>512)throw std::runtime_error("invalid PLY header");
    for(const auto& name:{"x","y","z"})
        if(!fields.count(name)||fields[name].first!="float")throw std::runtime_error("expected float XYZ");
    auto number=[&](const std::vector<char>& raw,const std::string& name,float fallback) {
        auto found=fields.find(name);if(found==fields.end())return fallback;
        const auto& f=found->second;
        if(f.first=="uchar"||f.first=="uint8")return float(static_cast<unsigned char>(raw[f.second]));
        float value;std::memcpy(&value,raw.data()+f.second,4);return value;
    };
    points.reserve(count);std::vector<char> raw(stride);
    for(std::size_t i=0;i<count;++i) {
        input.read(raw.data(),stride);if(!input)throw std::runtime_error("truncated input");
        Point p;p.x=number(raw,"x",0);p.y=number(raw,"y",0);p.z=number(raw,"z",0);
        p.r=number(raw,"red",200);p.g=number(raw,"green",200);p.b=number(raw,"blue",200);
        p.intensity=number(raw,"scalar_Intensity",std::numeric_limits<float>::quiet_NaN());
        if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z))throw std::runtime_error("non-finite input vertex");
        points.push_back(p);
    }
    }
    const std::size_t count=points.size();
    for(const auto& p:points)if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z))throw std::runtime_error("invalid geometry");
    offline_surface::Config config;config.reconstructSurface=!(argc>4&&std::string(argv[4])=="legacy");
    config.reconstructionWideSupport=argc>4&&std::string(argv[4])=="wide";
    config.reconstructionLayers=argc>4&&(std::string(argv[4])=="layers"||std::string(argv[4])=="features");
    config.reconstructionDetails=argc>4&&(std::string(argv[4])=="details"||config.reconstructionLayers);
    config.reconstructionCorners=argc>4&&(std::string(argv[4])=="corners"||std::string(argv[4])=="features");
    config.reconstructionFineGuard=argc>4&&(std::string(argv[4])=="guarded"||config.reconstructionCorners||config.reconstructionDetails);
    config.reconstructionMultiscale=argc>4&&(std::string(argv[4])=="multiscale"||config.reconstructionFineGuard);
    if(config.reconstructionMultiscale)config.reconstructionWideSupport=true;
    if(argc>3)config.reconstructionRadius=std::stod(argv[3]);
    constexpr double tileSize=2.;const double halo=config.reconstructionRadius*(config.reconstructionMultiscale?3.3:2.2);
    auto keyOf=[](const Point& p){return Key{int(std::floor(p.x/tileSize)),int(std::floor(p.y/tileSize)),int(std::floor(p.z/tileSize))};};
    std::unordered_map<Key,std::vector<int>,Hash> tiles;
    for(std::size_t i=0;i<points.size();++i)tiles[keyOf(points[i])].push_back(int(i));
    std::vector<Key> order;for(const auto& entry:tiles)order.push_back(entry.first);
    std::sort(order.begin(),order.end(),[](const Key& a,const Key& b){return std::tie(a.x,a.y,a.z)<std::tie(b.x,b.y,b.z);});
    fs::create_directories(out);
    const auto alignedPath=out/"aligned_xyz.bin";
    std::ofstream aligned(alignedPath,std::ios::binary);std::vector<std::array<float,3>> xyz;
    xyz.reserve(points.size());for(const auto& p:points)xyz.push_back({p.x,p.y,p.z});
    offline_surface::Stats total;
    for(std::size_t i=0;i<order.size();++i) {
        const Key key=order[i];const auto& indices=tiles.at(key);
        std::vector<Point> support;std::vector<int> core;
        for(int id:indices){core.push_back(int(support.size()));support.push_back(points[id]);}
        const Eigen::Vector3d lo(key.x*tileSize-halo,key.y*tileSize-halo,key.z*tileSize-halo);
        const Eigen::Vector3d hi((key.x+1)*tileSize+halo,(key.y+1)*tileSize+halo,(key.z+1)*tileSize+halo);
        for(int z=-1;z<=1;++z)for(int y=-1;y<=1;++y)for(int x=-1;x<=1;++x) {
            if(!x&&!y&&!z)continue;
            auto adjacent=tiles.find({key.x+x,key.y+y,key.z+z});if(adjacent==tiles.end())continue;
            for(int id:adjacent->second) {
                const auto& p=points[id];const Eigen::Vector3d q(p.x,p.y,p.z);
                if((q.array()<lo.array()).any()||(q.array()>=hi.array()).any())continue;
                support.push_back(p);
            }
        }
        offline_surface::Stats stats;auto result=offline_surface::fuse(support,core,config,stats);
        if(result.size()!=indices.size())throw std::runtime_error("surface reconstruction lost input vertices");
        for(std::size_t j=0;j<indices.size();++j)xyz[indices[j]]={result[j].x,result[j].y,result[j].z};
        total.add(stats);
        if(i%10==0||i+1==order.size())std::cout<<"surface tile "<<i+1<<'/'<<order.size()<<" corrected="<<total.corrected<<std::endl;
    }
    aligned.write(reinterpret_cast<const char*>(xyz.data()),xyz.size()*sizeof(xyz[0]));aligned.close();
    if(!aligned)throw std::runtime_error("aligned XYZ write failed");
    std::ofstream ply(out/"surface_registered.ply",std::ios::binary);
    ply<<"ply\nformat binary_little_endian 1.0\nelement vertex "<<count<<"\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty float scalar_Intensity\nend_header\n";
    for(std::size_t i=0;i<count;++i) {
        ply.write(reinterpret_cast<const char*>(xyz[i].data()),12);
        const auto& p=points[i];const std::array<unsigned char,3> rgb{static_cast<unsigned char>(std::clamp(p.r,0.f,255.f)),static_cast<unsigned char>(std::clamp(p.g,0.f,255.f)),static_cast<unsigned char>(std::clamp(p.b,0.f,255.f))};
        ply.write(reinterpret_cast<const char*>(rgb.data()),3);ply.write(reinterpret_cast<const char*>(&p.intensity),4);
    }
    ply.close();if(!ply)throw std::runtime_error("PLY write failed");
    std::ofstream report(out/"surface_stats.json");
    report<<"{\n  \"input_points\": "<<count<<",\n  \"output_points\": "<<count
          <<",\n  \"models\": "<<total.reconstructionModels<<",\n  \"corrected\": "<<total.corrected
          <<",\n  \"corner_models\": "<<total.cornerModels<<",\n  \"corner_corrected\": "<<total.cornerCorrected
          <<",\n  \"detail_models\": "<<total.detailModels<<",\n  \"detail_corrected\": "<<total.detailCorrected
          <<",\n  \"layer_models\": "<<total.layerModels<<",\n  \"layer_corrected\": "<<total.layerCorrected
          <<",\n  \"layer_ambiguous\": "<<total.layerAmbiguous
          <<",\n  \"unchanged\": "<<total.unchanged<<",\n  \"ambiguous\": "<<total.reconstructionAmbiguous
          <<",\n  \"wide_support\": "<<(config.reconstructionWideSupport?"true":"false")
          <<",\n  \"multiscale\": "<<(config.reconstructionMultiscale?"true":"false")
          <<",\n  \"support_radius_m\": "<<config.reconstructionRadius
          <<",\n  \"no_support\": "<<total.reconstructionNoSupport
          <<",\n  \"normal_conflict\": "<<total.reconstructionNormalConflict
          <<",\n  \"depth_conflict\": "<<total.reconstructionDepthConflict
          <<",\n  \"structure_protected\": "<<total.reconstructionProtected
          <<",\n  \"displacement_limited\": "<<total.reconstructionLimited
          <<",\n  \"maximum_displacement_m\": "<<total.maxDisplacement
          <<",\n  \"mean_displacement_m\": "<<(total.corrected?total.displacementSum/total.corrected:0.)<<"\n}\n";
    return 0;
  }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
