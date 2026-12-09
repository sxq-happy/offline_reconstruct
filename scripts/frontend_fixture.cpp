#include "../src/fast_lio_offline.h"
#include <Eigen/Geometry>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cstring>
#include <stdexcept>
namespace fs=std::filesystem;
template<class T> void read(std::istream& in,T& value) {
    if(!in.read(reinterpret_cast<char*>(&value),sizeof(T)))throw std::runtime_error("truncated fixture");
}
int main(int argc,char**argv) {
    try {
        if(argc<4)throw std::runtime_error("frontend_fixture FIXTURE NEW_OUTPUT MODE [capture|mid360]");
        std::ifstream input(argv[1],std::ios::binary);
        std::array<char,8> magic;read(input,magic);
        if(std::memcmp(magic.data(),"LIOAUD1\0",8))throw std::runtime_error("invalid fixture");
        std::array<double,21> values;read(input,values);
        offline_lio::Config config;
        for(int i=0;i<9;++i)config.lidar_to_imu_rotation(i/3,i%3)=values[i];
        for(int i=0;i<3;++i) {
            config.lidar_to_imu_translation[i]=values[9+i];
            config.initial_gyro_bias[i]=values[12+i];config.initial_accel_mean[i]=values[15+i];
        }
        config.accel_scale=values[18];config.voxel_size=values[19];config.plane_threshold=values[20];
        read(input,config.stationary_begin_ns);read(input,config.stationary_end_ns);
        std::uint64_t imu_count,scan_count;read(input,imu_count);read(input,scan_count);
        if(imu_count>1000000 || scan_count>100000)throw std::runtime_error("oversized fixture");
        std::vector<offline_lio::ImuSample> imu;
        for(std::size_t i=0;i<imu_count;++i) {
            offline_lio::ImuSample s;std::array<double,6> raw;read(input,s.stamp_ns);read(input,raw);
            s.gyro=Eigen::Vector3d(raw[0],raw[1],raw[2]);s.accel=Eigen::Vector3d(raw[3],raw[4],raw[5]);imu.push_back(s);
        }
        const std::string mode=argv[3];
        if(mode!="bounded" && mode!="legacy" && mode!="manifold" && mode!="sample-noise" && mode!="knn" && mode!="knn5" && mode!="redeskew")
            throw std::runtime_error("invalid replay mode");
        config.bounded_plane_association=mode=="bounded";
        config.manifold_prior=mode=="manifold";
        config.sample_noise_covariance=mode=="sample-noise";
        config.nearest_plane_samples=mode=="knn"?12:(mode=="knn5"?5:0);
        config.redeskew_iterations=mode=="redeskew"?2:0;
        if(argc>4 && std::string(argv[4])=="mid360")config.lidar_to_imu_translation=Eigen::Vector3d(-.011,-.02329,.04412);
        const fs::path output=argv[2];
        if(fs::exists(output))throw std::runtime_error("output already exists");fs::create_directories(output);
        offline_lio::FastLioOffline lio(std::move(imu),config);
        std::ofstream observations(output/"observations.bin",std::ios::binary),poses(output/"poses.csv");
        poses<<std::setprecision(17)<<"id,stamp,locked,usable,fitness,rmse,tx,ty,tz,qx,qy,qz,qw\n";
        std::cout<<std::unitbuf<<"association="<<mode<<" scans="<<scan_count<<std::endl;
        for(std::size_t scan=0;scan<scan_count;++scan) {
            std::uint32_t id,count;std::int64_t stamp,next;
            read(input,id);read(input,stamp);read(input,next);read(input,count);
            if(count>200000)throw std::runtime_error("oversized scan");
            std::vector<offline_lio::LidarPoint> points;std::vector<std::uint32_t> flags;
            for(std::size_t i=0;i<count;++i) {
                std::array<float,3> p;std::uint32_t offset,flag;read(input,p);read(input,offset);read(input,flag);
                points.push_back({Eigen::Vector3d(p[0],p[1],p[2]),offset});flags.push_back(flag);
            }
            const auto result=lio.process(stamp,next,points);
            const Eigen::Quaterniond q(result.world_from_lidar.block<3,3>(0,0));
            poses<<id<<','<<stamp<<','<<result.stationary_locked<<','<<result.usable<<','<<result.fitness<<','<<result.rmse<<','
                <<result.world_from_lidar(0,3)<<','<<result.world_from_lidar(1,3)<<','<<result.world_from_lidar(2,3)<<','
                <<q.x()<<','<<q.y()<<','<<q.z()<<','<<q.w()<<'\n';
            if(result.usable)for(std::size_t i=0;i<points.size();++i) {
                const auto local=offline_lio::FastLioOffline::deskewPoint(points[i],result.motion,config);
                if(!local.allFinite() || local.norm()<config.blind || local.norm()>config.max_range)continue;
                const Eigen::Vector3d world=result.world_from_lidar.block<3,3>(0,0)*local.cast<double>()+result.world_from_lidar.block<3,1>(0,3);
                const std::array<float,3> p{float(world.x()),float(world.y()),float(world.z())};
                const float range=float(points[i].position.norm());
                observations.write(reinterpret_cast<const char*>(&id),4);observations.write(reinterpret_cast<const char*>(p.data()),12);
                observations.write(reinterpret_cast<const char*>(&points[i].offset_ns),4);observations.write(reinterpret_cast<const char*>(&range),4);
                observations.write(reinterpret_cast<const char*>(&flags[i]),4);
            }
            if(scan%50==0)std::cout<<"scan="<<scan<<" fit="<<result.fitness<<" rmse="<<result.rmse<<std::endl;
        }
        if(!poses || !observations)throw std::runtime_error("fixture output write failed");
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
