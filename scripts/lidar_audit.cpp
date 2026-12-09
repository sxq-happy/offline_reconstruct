// Exact production decoder/front end, with no image decoding or final smoothing.
#define main offline_application_main
#include "../src/offline_reconstruct.cpp"
#undef main
int main(int argc,char**argv) {
    QCoreApplication app(argc,argv);std::cout<<std::unitbuf;
    try {
        if(argc<3)throw std::runtime_error("lidar_audit CAPTURE NEW_DIRECTORY [MAX_SCANS] [probabilistic|legacy] [MAP_VOXEL] [capture|mid360]");
        const fs::path capture=argv[1],output=argv[2];
        if(fs::exists(output))throw std::runtime_error("choose a new audit directory");
        fs::create_directories(output);
        const Calibration cal=loadCalibration(capture);
        LongDataset data(capture,cal.imageTimeOffsetSec,cal.imuTimeOffsetSec);
        offline_lio::Config config;config.lidar_to_imu_rotation=cal.lidarToImuR;
        config.lidar_to_imu_translation=cal.lidarToImuT;
        config.initial_gyro_bias=cal.imuInitialization.gyroBias;
        config.initial_accel_mean=cal.imuInitialization.accelMean;
        config.accel_scale=cal.imuInitialization.accelScale;
        config.voxel_size=cal.lioVoxelSize;config.plane_threshold=cal.lioPlaneThreshold;
        if(argc>4) {
            const std::string mode=argv[4];
            if(mode!="probabilistic" && mode!="legacy")throw std::runtime_error("invalid measurement mode");
            config.probabilistic_measurements=mode=="probabilistic";
        }
        if(argc>5)config.voxel_size=std::stod(argv[5]);
        if(argc>6) {
            const std::string mode=argv[6];
            if(mode!="capture" && mode!="mid360")throw std::runtime_error("invalid LiDAR-IMU extrinsic source");
            // Official FAST_LIO config/mid360.yaml, p_imu = R * p_lidar + t.
            // This diagnostic override leaves the capture snapshot untouched.
            if(mode=="mid360")config.lidar_to_imu_translation=Vec3d(-.011,-.02329,.04412);
        }
        auto init=cal.imuInitialization;
        init.startStampNs+=data.imuClockOffsetNs();init.endStampNs+=data.imuClockOffsetNs();
        const auto window=validatedStartupWindow(data.imu(),init);
        config.stationary_begin_ns=window.begin;config.stationary_end_ns=window.end;
        std::vector<offline_lio::ImuSample> imu;
        for(const auto&s:data.imu())imu.push_back({s.stamp,s.gyro,s.accel});
        offline_lio::FastLioOffline lio(imu,config);
        std::cout<<"probabilistic="<<config.probabilistic_measurements<<" voxel="<<config.voxel_size
                 <<" lidar_to_imu_translation="<<config.lidar_to_imu_translation.transpose()<<std::endl;
        std::ofstream points(output/"observations.bin",std::ios::binary),poses(output/"poses.csv");
        poses<<"id,stamp,locked,usable,fitness,rmse,tx,ty,tz,qx,qy,qz,qw\n"<<std::setprecision(17);
        const int limit=argc>3?std::stoi(argv[3]):500;
        data.streamScans([&](const ScanMeta&meta,const std::vector<LidarPoint>&raw) {
            std::vector<offline_lio::LidarPoint> input;
            for(const auto&p:raw)input.push_back({Vec3d(p.x,p.y,p.z),p.offsetNs});
            const auto next=std::size_t(meta.index+1)<data.scans().size()?lidarClockStamp(data.scans()[meta.index+1]):0;
            auto r=lio.process(lidarClockStamp(meta),next,input);
            const Eigen::Quaterniond q(r.world_from_lidar.block<3,3>(0,0));
            poses<<meta.index<<','<<lidarClockStamp(meta)<<','<<r.stationary_locked<<','<<r.usable<<','<<r.fitness<<','<<r.rmse<<','
                <<r.world_from_lidar(0,3)<<','<<r.world_from_lidar(1,3)<<','<<r.world_from_lidar(2,3)<<','
                <<q.x()<<','<<q.y()<<','<<q.z()<<','<<q.w()<<'\n';
            if(!r.usable)return;
            for(std::size_t i=0;i<input.size();++i) {
                Vec3f local=offline_lio::FastLioOffline::deskewPoint(input[i],r.motion,config);
                if(!local.allFinite() || local.norm()<config.blind || local.norm()>config.max_range)continue;
                const Vec3d world=r.world_from_lidar.block<3,3>(0,0)*local.cast<double>()+r.world_from_lidar.block<3,1>(0,3);
                const std::uint32_t id=meta.index,offset=input[i].offset_ns;
                float xyz[3]={float(world.x()),float(world.y()),float(world.z())};
                const float range=float(input[i].position.norm());
                const std::uint32_t flags=std::uint32_t(raw[i].line)|(std::uint32_t(raw[i].tag)<<8)|(std::uint32_t(raw[i].reflectivity)<<16);
                points.write(reinterpret_cast<const char*>(&id),4);points.write(reinterpret_cast<const char*>(xyz),12);
                points.write(reinterpret_cast<const char*>(&offset),4);points.write(reinterpret_cast<const char*>(&range),4);
                points.write(reinterpret_cast<const char*>(&flags),4);
            }
            if(meta.index%25==0)std::cout<<"audit "<<meta.index<<" fit="<<r.fitness<<" rmse="<<r.rmse<<std::endl;
        },limit);
        if(!points || !poses)throw std::runtime_error("audit write failed");
        return 0;
    } catch(const std::exception&e) {std::cerr<<e.what()<<std::endl;return 1;}
}
