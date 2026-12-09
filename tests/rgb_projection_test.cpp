// Exercise the actual production projection/timeline implementation.
#include <QTemporaryDir>
#define main offline_application_main
#include "../src/offline_reconstruct.cpp"
#undef main

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    {
        constexpr std::int64_t epoch = 1788795969193849151LL;
        require(yamlTimestamp("start_stamp_ns: 1788795969193849151\n", "start_stamp_ns") == epoch,
                "epoch nanoseconds lost integer precision");
        Calibration::ImuInitialization init;
        init.valid = true;
        init.startStampNs = epoch;
        init.endStampNs = epoch + 10000000000LL;
        init.gyroBias = Vec3d(.011, -.009, -.0006);
        init.accelMean = Vec3d(0, 0, 9.80665);
        std::vector<ImuSample> samples;
        for (int i = -100; i <= 2100; ++i) {
            ImuSample sample;
            sample.stamp = epoch + i * 5000000LL;
            sample.gyro = init.gyroBias + Vec3d(0,0,i < 0 ? .2 : 0.);
            sample.accel = init.accelMean;
            samples.push_back(sample);
        }
        auto window = validatedStartupWindow(samples, init);
        require(window.begin == epoch && window.end == init.endStampNs,
                "reset initialization window used capture start or extended its end");
        auto clipped = samples;
        clipped.erase(clipped.begin(), clipped.begin()+107); // recorder starts 35 ms late
        clipped.resize(1990); // and stops before the declared end
        const auto overlap = validatedStartupWindow(clipped, init);
        require(overlap.begin==clipped.front().stamp && overlap.end==clipped.back().stamp,
                "valid recorded stationary intersection was discarded or extended");
        clipped.erase(clipped.begin(),clipped.begin()+500);
        require(!validatedStartupWindow(clipped,init).enabled(),
                "less than eight seconds of recorded stationary IMU was accepted");
        auto missingBoundary=samples;
        missingBoundary.erase(missingBoundary.begin()+100,missingBoundary.begin()+110);
        require(!validatedStartupWindow(missingBoundary,init).enabled(),
                "internal missing boundary samples were mistaken for a clipped bag prefix");
        auto missing = init; missing.startStampNs = 0;
        require(!validatedStartupWindow(samples, missing).enabled(), "missing interval silently guessed");
        auto gapped = samples; gapped.erase(gapped.begin()+300, gapped.begin()+310);
        require(!validatedStartupWindow(gapped, init).enabled(), "IMU gap allowed in hard static constraint");
        auto moving = samples; moving[500].gyro.z() += .1;
        require(!validatedStartupWindow(moving, init).enabled(), "moving initialization accepted");
        // Constant acceleration magnitude alone cannot establish stationarity.
        auto rotating = samples;
        for (std::size_t i=100; i<2100; ++i)
            rotating[i].accel = Eigen::AngleAxisd(.1,Vec3d::UnitY()) * init.accelMean;
        require(!validatedStartupWindow(rotating, init).enabled(), "changing gravity direction accepted");
        std::vector<Mat4f> poses(3, Mat4f::Identity());
        poses[2](0,3)=1.1f;
        Mat4f relative=Mat4f::Identity(); relative(0,3)=-1.f;
        std::vector<PoseGraphEdge> edges{{0,1,Mat4f::Identity(),false},{1,2,relative,false}};
        const std::vector<bool> fixed{true,true,false};
        auto eigen=poses;
        optimizeSe3PoseGraphEigen(eigen,edges,fixed);
        require((eigen[0]-poses[0]).norm()==0 && (eigen[1]-poses[1]).norm()==0 &&
                std::abs(eigen[2](0,3)-1.f)<1e-4, "Eigen moved static keyframes");
#if defined(OFFLINE_HAVE_CERES)
        auto ceres=poses;
        optimizeSe3PoseGraphCeres(ceres,edges,fixed);
        require((ceres[0]-poses[0]).norm()==0 && (ceres[1]-poses[1]).norm()==0 &&
                std::abs(ceres[2](0,3)-1.f)<1e-4, "Ceres moved static keyframes");
#endif
        std::cout << "PASS: exact timestamps, bounded static validation, reset prefix and fixed graph anchors\n";
    }
    {
        QTemporaryDir dir;
        const fs::path root = dir.path().toStdString();
        std::ofstream(root / "camera_pinhole.yaml") <<
            "width: 640\nheight: 480\nfx: 600\nfy: 601\ncx: 320\ncy: 240\n"
            "d0: .1\nd1: .2\nd2: .003\nd3: .004\nk3: -.4\n";
        std::ofstream(root / "mid360.yaml") <<
            "Rcl: [1,0,0,0,1,0,0,0,1]\nPcl: [0,0,0]\n"
            "extrinsic_R: [1,0,0,0,1,0,0,0,1]\nextrinsic_T: [.04,.02,-.03]\n"
            "img_time_offset: .04\nimu_time_offset: .01\n";
        std::ofstream(root / "new.yaml") <<
            "Rcl: [0,-1,0,1,0,0,0,0,1]\nPcl: [.1,.2,.3]\n"
            "extrinsic_T: [9,9,9]\nimg_time_offset: 9\n";
        const auto original = loadCalibration(root);
        const auto revised = loadCalibration(root, root / "new.yaml");
        require((original.lidarToCameraT - Vec3d::Zero()).norm() < 1e-12, "capture extrinsics changed");
        require((revised.lidarToCameraT - Vec3d(.1,.2,.3)).norm() < 1e-12, "override not loaded");
        require((revised.lidarToImuT - original.lidarToImuT).norm() < 1e-12 &&
            revised.imageTimeOffsetSec == .04 && revised.imuTimeOffsetSec == .01 &&
            revised.fx == original.fx && revised.distortion[4] == -.4,
            "camera-only override changed timing, IMU or intrinsics");
        std::ofstream(root / "bad.yaml") << "Rcl: [2,0,0,0,1,0,0,0,1]\nPcl: [0,0,0]\n";
        bool rejected = false;
        try { loadCalibration(root, root / "bad.yaml"); } catch (const std::exception&) { rejected = true; }
        require(rejected, "invalid rotation override accepted");
        std::ofstream(root / "motion.txt") <<
            "1000.0 0 0 0 0 0 0 1\n1000.1 .1 .2 0 0 0 0 1\n1000.2 .2 .4 0 0 0 0 1\n";
        const ExternalImuTrajectory motion(root / "motion.txt");
        const auto mid = motion.at(1000050000000LL);
        require((mid.world_from_imu_translation - Vec3d(.05,.1,0)).norm() < 1e-8,
            "external IMU interpolation incorrect");
        const auto part = motion.slice(1000050000000LL,1000150000000LL);
        require(part.size() == 3 && part.front().stamp_ns == 1000050000000LL &&
            part.back().stamp_ns == 1000150000000LL, "external motion slicing changed sweep clock");
        rejected = false;
        try { motion.at(999000000000LL); } catch (const std::exception&) { rejected = true; }
        require(rejected, "out-of-range external pose accepted");
    }
    Calibration c;
    c.fx = c.fy = 600; c.cx = 320; c.cy = 240;
    QImage image(640, 480, QImage::Format_RGB888);
    image.fill(Qt::black);
    ImageProjection pixel;
    require(projectToImage(image, Vec3f(0, 0, 3), c, pixel), "central ray rejected");
    require(std::abs(pixel.u - 320) < 1e-6, "central projection incorrect");
    c.distortion = {0.1219913488, -0.0551562499, -0.0068157909, -0.0006672244, -0.4882131080};
    require(!projectToImage(image, Vec3f(4.1f, 0, 4), c, pixel), "folded peripheral ray was accepted");
    require(!projectToImage(image, Vec3f(std::numeric_limits<float>::quiet_NaN(), 0, 3), c, pixel), "NaN accepted");
    QImage wrongSize(320, 240, QImage::Format_RGB888);
    require(!projectToImage(wrongSize, Vec3f(0, 0, 3), c, pixel), "mismatched resolution accepted");

    c.distortion = {};
    // Non-identity LiDAR/IMU lever arm and rotation exercise frame conversion.
    c.lidarToImuR = Eigen::AngleAxisd(0.2, Vec3d::UnitY()).toRotationMatrix();
    c.lidarToImuT = Vec3d(0.04, 0.02, -0.03);
    AcceptedScan scan;
    constexpr std::int64_t begin = 1000000000LL, end = 1100000000LL;
    for (int i = 0; i <= 10; ++i) {
        const double fraction = i / 10.0;
        scan.lioMotion.push_back({begin + i * 10000000LL,
            Eigen::AngleAxisd(fraction * 0.1, Vec3d::UnitY()).toRotationMatrix(),
            Vec3d(fraction * 0.1, 0, 0)});
    }
    Mat4d imuFromLidar = Mat4d::Identity();
    imuFromLidar.block<3, 3>(0, 0) = c.lidarToImuR;
    imuFromLidar.block<3, 1>(0, 3) = c.lidarToImuT;
    Mat4d predictedEnd = Mat4d::Identity();
    predictedEnd.block<3, 3>(0, 0) = scan.lioMotion.back().world_from_imu_rotation;
    predictedEnd.block<3, 1>(0, 3) = scan.lioMotion.back().world_from_imu_translation;
    Mat4d correction = Mat4d::Identity();
    correction.block<3, 3>(0, 0) = Eigen::AngleAxisd(-0.08, Vec3d::UnitZ()).toRotationMatrix();
    correction.block<3, 1>(0, 3) = Vec3d(0.03, -0.05, 0.02);
    scan.optimizedPose = (correction * predictedEnd * imuFromLidar).cast<float>();
    const RgbPoseTimeline timeline({scan}, c);
    Mat4d atImage;
    require(timeline.poseAt(1050000000LL, atImage), "interior image pose missing");
    Mat4d expected = Mat4d::Identity();
    expected.block<3, 3>(0, 0) = Eigen::AngleAxisd(0.05, Vec3d::UnitY()).toRotationMatrix();
    expected.block<3, 1>(0, 3) = Vec3d(0.05, 0, 0);
    expected = correction * expected * imuFromLidar;
    require((atImage - expected).norm() < 1e-6, "image trajectory frame mismatch");
    const Eigen::Vector4d local(0.1, 0.05, 4, 1);
    const Eigen::Vector4d world = scan.optimizedPose.cast<double>() * local;
    const Eigen::Vector4d expectedImage = expected.inverse() * world;
    const Eigen::Vector4d actualImage = atImage.inverse() * scan.optimizedPose.cast<double>() * local;
    require((actualImage - expectedImage).norm() < 1e-6, "motion compensation wrong");
    require((scan.optimizedPose.cast<double>() * local - world).norm() == 0, "saved geometry changed");
    require(!timeline.poseAt(begin - 1, atImage), "out-of-range pose extrapolated");
    require(!timeline.poseAt(end + 1, atImage), "out-of-range pose extrapolated");
    require(timeline.poseAt(1055000000LL, atImage), "SLERP interpolation failed");
    // A hundred weak colour observations must not win by vote count.
    WeightedPoint clear{0.001f, 0.001f, 0.001f, 250, 10, 20, 1, 5};
    WeightedPoint blurred{0.002f, 0.001f, 0.001f, 10, 20, 250, 1, 0.5f};
    clear.sourceImage=7; blurred.sourceImage=9;
    std::vector<WeightedPoint> repeated(100, blurred); repeated.push_back(clear);
    const auto direct = reduceVoxels(repeated, 0.01f, true);
    require(direct.size() == 1 && direct[0].r == 250 && direct[0].b == 20 && direct[0].sourceImage==7,
            "repeated weak frames replaced clear colour");
    auto first = reduceVoxels(std::vector<WeightedPoint>(50, blurred), 0.01f, true);
    auto second = reduceVoxels(std::vector<WeightedPoint>(repeated.begin()+50, repeated.end()), 0.01f, true);
    first.insert(first.end(), second.begin(), second.end());
    const auto merged = reduceVoxels(first, 0.01f, true);
    require(merged[0].r == direct[0].r && std::abs(merged[0].x-direct[0].x) < 1e-7 &&
            merged[0].count == direct[0].count && merged[0].sourceImage==7,
            "chunk merge changed best colour, source image or geometry mean");
    QTemporaryDir temp;
    require(temp.isValid(), "temporary test directory unavailable");
    {
        WeightedPoint a{.001f,.001f,.001f,0,0,255,1,2};a.intensity=0;
        WeightedPoint b=a;b.intensity=180;b.weight=1;
        auto fused=reduceVoxels({a,b},.01f);
        require(fused.size()==1 && std::abs(fused[0].intensity-60)<1e-5,
                "reflectivity must be fused before applying the nonlinear colour map");
        const auto chunkPath=fs::path(temp.path().toStdString())/"intensity.vxf";
        DiskVoxelFusion::writeStandaloneChunk(chunkPath,fused);
        require(DiskVoxelFusion::readChunk(chunkPath)[0].intensity==60,"VXF4 lost measured intensity");
        auto missing=a;missing.intensity=std::numeric_limits<float>::quiet_NaN();
        require(std::isfinite(reduceVoxels({a,missing},.01f)[0].intensity),"unknown intensity contaminated measured zero");
        require(offline_intensity::color(0)[2]==255 && offline_intensity::color(255)[0]==255,
                "intensity scalar colour endpoints changed");
        Options intensityOptions;
        const auto path=fs::path(temp.path().toStdString())/"intensity.ply";
        writePlyChunksAtomic(path,{{{0,0,0},chunkPath,1}},1,false,.08f,nullptr,&intensityOptions);
        std::ifstream ply(path,std::ios::binary);std::string line;std::size_t headerBytes=0;bool scalar=false;
        while(std::getline(ply,line)){scalar|=line=="property float scalar_Intensity";if(line=="end_header"){headerBytes=std::size_t(ply.tellg());break;}}
        require(scalar && fs::file_size(path)==headerBytes+19,"PLY intensity field or record stride is wrong");
        // Older VXF3 padding must never be interpreted as intensity.
        {std::fstream old(chunkPath,std::ios::in|std::ios::out|std::ios::binary);
         old.write("VXF3",4);const std::uint32_t version=3;old.write(reinterpret_cast<const char*>(&version),4);}
        require(std::isnan(DiskVoxelFusion::readChunk(chunkPath)[0].intensity),"VXF3 padding fabricated a reflectivity measurement");
        offline_preview::Cloud preview(.1f,2);
        const std::vector<offline_preview::Point> display{{.01f,.01f,.01f,0},{.21f,.01f,.01f,255},{.41f,.01f,.01f,85}};
        preview.addFrame(display);preview.addFrame(display);
        require(preview.size()==2,"preview reservoir is not bounded");
        for(const auto& p:preview.points()) {
            require(p.intensity==0 || p.intensity==85 || p.intensity==255,"preview fabricated intensity");
            require(p.y==.01f && p.z==.01f,"preview changed measured coordinates");
        }
        const auto previewPath=fs::path(temp.path().toStdString())/"preview.ply";
        std::string previewError;
        require(writePreviewPly(previewPath,{{1,2,3,0},{4,5,6,255}},intensityOptions,previewError),"intensity preview write failed");
        std::ifstream previewPly(previewPath,std::ios::binary);
        while(std::getline(previewPly,line))if(line=="end_header")break;
        std::array<char,30> previewBytes{};previewPly.read(previewBytes.data(),previewBytes.size());
        require(static_cast<unsigned char>(previewBytes[14])==255 && static_cast<unsigned char>(previewBytes[27])==255,
            "preview used height instead of measured reflectivity");
        std::cout<<"PASS: intensity fusion, measured zero, VXF3/4 compatibility, PLY scalar stride\n";
    }
    {
        // Returns rejected in either tile must not re-enter a neighbouring
        // surface model through its halo. Dirty and clean input should give
        // exactly the same final geometry after unsupported returns vanish.
        const fs::path testRoot=fs::path(temp.path().toStdString())/"accepted_support";
        std::vector<WeightedPoint> clean,dirty;
        for(int x=0;x<=80;++x) for(int y=0;y<=60;++y) {
            const float px=1.68f+x*.008f, py=.7f+y*.008f;
            const float z=1.f+.003f*std::sin(x*1.71f+y*2.13f);
            clean.push_back({px,py,z,120,160,200,4,1,0,0,1});
        }
        dirty=clean;
        for(int x=0;x<12;++x) for(int y=0;y<8;++y)
            dirty.push_back({1.69f+x*.05f,.72f+y*.06f,1.06f,255,0,0,1,1,0,0,1});
        Options opt;opt.surfaceFusion=true;opt.denoiseTileSize=2.;
        opt.lidarDenoiseStd=0;opt.lidarIsolationRadius=0;opt.edgePlaneDenoise=false;
        opt.lidarMinFrameSupport=2;opt.supportRadius=.02;opt.supportMinNeighbors=3;
        opt.lidarColorMode="height";
        std::vector<std::vector<WeightedPoint>> results;
        for(int pass=0;pass<2;++pass) {
            const fs::path folder=testRoot/std::to_string(pass);fs::create_directories(folder);
            DiskVoxelFusion fusion(folder,"source",.002f,100000,4);
            fusion.add(pass?dirty:clean);
            std::vector<DiskVoxelFusion::SpatialChunk> retained;
            const auto s=finalizeProductStreaming(fusion,"lidar",folder/"lidar.ply",folder,opt,false,&retained);
            require(s.afterDenoise==clean.size(),"unsupported-return fixture failed to isolate only outliers");
            std::vector<WeightedPoint> result;
            for(const auto& tile:retained) {
                auto p=DiskVoxelFusion::readChunk(tile.path);result.insert(result.end(),p.begin(),p.end());
            }
            std::sort(result.begin(),result.end(),[](const auto&a,const auto&b){
                return std::tie(a.x,a.y,a.z)<std::tie(b.x,b.y,b.z);
            });
            results.push_back(std::move(result));
        }
        require(results[0].size()==results[1].size(),"rejected halo returns changed final point count");
        for(std::size_t i=0;i<results[0].size();++i) {
            const auto&a=results[0][i];const auto&b=results[1][i];
            require(a.x==b.x && a.y==b.y && a.z==b.z,"rejected returns contaminated a core or halo surface model");
        }
        std::cout<<"PASS: rejected returns cannot contaminate surface fitting across tile boundaries\n";
    }
    const fs::path chunk=fs::path(temp.path().toStdString())/"source.vxf";
    DiskVoxelFusion::writeStandaloneChunk(chunk,direct);
    require(DiskVoxelFusion::chunkPointCount(chunk)==1 &&
            DiskVoxelFusion::readChunk(chunk)[0].sourceImage==7,"disk fusion lost source image identity");
    std::vector<RgbMeta> testImages(2);
    for(int i=0;i<2;++i) {
        testImages[i].image=fs::path(temp.path().toStdString())/(std::to_string(i)+".jpg");
        std::ofstream photo(testImages[i].image); photo << "test photograph " << i;
    }
    StreamingProductStats exportStats;exportStats.sourceImagePoints[2]=123;
    exportContributingRgbImages(fs::path(temp.path().toStdString()),testImages,exportStats);
    const auto exportDir=fs::path(temp.path().toStdString())/"rgb_keyframes";
    require(!fs::exists(exportDir/"1_0.jpg") && fs::exists(exportDir/"2_1.jpg") &&
            fs::exists(testImages[0].image),"photo export copied an unused image or changed raw data");

    // An accumulated foreground sheet must hide background points even when
    // the current sparse scan contains only the background. Preserve the hole.
    Calibration visibilityCalibration;visibilityCalibration.fx=visibilityCalibration.fy=600;
    visibilityCalibration.cx=320;visibilityCalibration.cy=240;
    std::vector<WeightedPoint> boardGeometry;
    for(int y=-60;y<=60;++y) for(int x=-100;x<=100;++x) {
        if(std::abs(x)<10 && std::abs(y)<10) continue;
        boardGeometry.push_back({x*.005f,y*.005f,2,255,255,255,1,1,0,0,-1});
    }
    WeightedPoint behind{.5f,0,4,255,255,255,1,1,0,0,-1};
    WeightedPoint throughHole{0,0,4,20,50,200,1,1,0,0,-1};
    boardGeometry.push_back(behind);boardGeometry.push_back(throughHole);
    MapRgbCamera identityCamera;
    const auto accumulatedDepth=mapDepthBuffer(boardGeometry,identityCamera,visibilityCalibration);
    ImageProjection backgroundPixel,holePixel;
    require(projectToImage(image,Vec3f(behind.x,behind.y,behind.z),visibilityCalibration,backgroundPixel),"test background projection missing");
    require(projectToImage(image,Vec3f(0,0,4),visibilityCalibration,holePixel),"test hole projection missing");
    const auto sparseDepth=mapDepthBuffer({behind},identityCamera,visibilityCalibration);
    require(isVisibleInImage(backgroundPixel,sparseDepth,640,480),"sparse occlusion regression not exercised");
    require(!isVisibleInImage(backgroundPixel,accumulatedDepth,640,480),"accumulated sheet leaked foreground colour to background");
    require(isVisibleInImage(holePixel,accumulatedDepth,640,480),"accumulated visibility sealed a real hole");

    AcceptedScan stationary;stationary.lioMotion={{begin,Eigen::Matrix3d::Identity(),Vec3d::Zero()},
                                                {end,Eigen::Matrix3d::Identity(),Vec3d::Zero()}};
    const RgbPoseTimeline stationaryTimeline({stationary},visibilityCalibration);
    QImage texture(640,480,QImage::Format_RGB888);texture.fill(Qt::white);
    for(int y=225;y<=255;++y) for(int x=305;x<=335;++x) texture.setPixelColor(x,y,QColor(20,50,200));
    const fs::path visibilityRoot=fs::path(temp.path().toStdString())/"visibility";
    fs::create_directories(visibilityRoot);
    const fs::path photo=visibilityRoot/"texture.png";
    require(texture.save(QString::fromStdString(photo.string())),"cannot save synthetic texture");
    const fs::path lidarChunk=visibilityRoot/"lidar.vxf",rgbChunk=visibilityRoot/"rgb.vxf";
    DiskVoxelFusion::writeStandaloneChunk(lidarChunk,boardGeometry);
    WeightedPoint foreground=boardGeometry.front();foreground.x=.3f;foreground.y=.1f;
    DiskVoxelFusion::writeStandaloneChunk(rgbChunk,{behind,throughHole,foreground});
    std::vector<DiskVoxelFusion::SpatialChunk> visibilityTiles{{{0,0,0},lidarChunk,boardGeometry.size()}};
    std::vector<DiskVoxelFusion::SpatialChunk> colourTiles{{{0,0,0},rgbChunk,3}};
    RgbMeta meta;meta.image=photo;meta.alignedReceiveNs=(begin+end)/2;
    std::unordered_map<std::string,std::pair<std::uint64_t,std::uint64_t>> imageUsage{{photo.generic_string(),{1,3}}};
    Options visibilityOptions;visibilityOptions.output=visibilityRoot/"rgb.ply";
    visibilityOptions.rgbFromLidarGeometry=false;
    visibilityOptions.rgbDirectColor=false;
    visibilityOptions.rgbOcclusionCheck=true;
    visibilityOptions.minImageSharpness=0;
    ImageCache visibilityCache(2);StreamingProductStats visibilityStats;
    reprojectFinalRgb(visibilityTiles,colourTiles,{meta},imageUsage,stationaryTimeline,visibilityCalibration,
                     visibilityOptions,visibilityRoot,visibilityCache,visibilityStats);
    require(visibilityStats.afterSurface==2 && visibilityStats.mapReprojectionUnseen==1 &&
            visibilityStats.sourceImagePoints[1]==2,"final-map colour pass retained a hidden background point");
    // Default path uses ranked single-view MRF patch selection with occlusion checking,
    // photometric/geometric refinement, exposure correction, color harmonization,
    // and 3D Laplacian seam-leveling (no multi-view pixel blurring).
    Options defaultOptions;
    require(!defaultOptions.rgbDirectColor && defaultOptions.rgbOcclusionCheck &&
            defaultOptions.rgbPhotometricRefinement && defaultOptions.rgbGeometricRefinement &&
            defaultOptions.rgbExposureCorrection && defaultOptions.rgbColorHarmonization &&
            defaultOptions.rgbPatchConsistency && defaultOptions.rgbSeamLeveling &&
            !defaultOptions.rgbMultiViewBlend && !defaultOptions.rgbKeyframes,
            "default RGB path should enable occlusion check, refinement, MRF patch consistency and seam leveling");
    // The explicit direct-projection mode (--rgb-direct-color) must remain independently usable.
    Options directOptions; directOptions.output=visibilityRoot/"direct.ply";
    directOptions.rgbFromLidarGeometry=false;directOptions.minImageSharpness=0;
    directOptions.rgbDirectColor=true;directOptions.rgbOcclusionCheck=false;
    directOptions.rgbPhotometricRefinement=false;directOptions.rgbGeometricRefinement=false;
    directOptions.rgbExposureCorrection=false;
    auto directPoint=behind;directPoint.sourceImage=2;
    DiskVoxelFusion::writeStandaloneChunk(rgbChunk,{directPoint,throughHole,foreground});
    QImage green(640,480,QImage::Format_RGB888);green.fill(QColor(15,210,60));
    const auto greenPhoto=visibilityRoot/"green.png";
    require(green.save(QString::fromStdString(greenPhoto.string())),"cannot save direct-colour fixture");
    auto greenMeta=meta;greenMeta.image=greenPhoto;
    auto directUsage=imageUsage;directUsage[greenPhoto.generic_string()]={1,1};
    StreamingProductStats directStats;
    reprojectFinalRgb(visibilityTiles,colourTiles,{meta,greenMeta},directUsage,stationaryTimeline,
                     visibilityCalibration,directOptions,visibilityRoot,visibilityCache,directStats);
    require(directStats.afterSurface==3 && directStats.mapReprojectionUnseen==0 &&
            directStats.mapReprojectionOccludedTests==0 && directStats.sourceImagePoints[2]==1 &&
            directStats.rgbGeometryWindows==0 && directStats.rgbRefinementWindows==0,
            "direct projection filtered a hidden point, changed paired image or ran refinement");
    std::ifstream directFile(directOptions.output,std::ios::binary);std::string plyLine;
    while(std::getline(directFile,plyLine) && plyLine!="end_header") {}
    std::array<float,3> directXyz{};std::array<unsigned char,3> directRgb{};
    directFile.read(reinterpret_cast<char*>(directXyz.data()),12);
    directFile.read(reinterpret_cast<char*>(directRgb.data()),3);
    require(directFile.good() && directXyz[0]==behind.x && directXyz[2]==behind.z &&
            directRgb==std::array<unsigned char,3>{15,210,60},
            "direct projection changed XYZ or failed to copy original photograph RGB");
    require(!fs::exists(visibilityRoot/"visibility_1.bin") && !fs::exists(visibilityRoot/"visibility_2.bin"),
            "disabled visibility path still created depth buffers");
    ScanMeta pairedScan;
    pairedScan.image=photo;
    ImuPreintegrator emptyImu({}, Vec3d::Zero());
    std::vector<WeightedPoint> lidarObservations, rgbObservations;
    int projected=0;
    motionCompensatedGeometry({{0,0,2},{2,0,2}}, Mat4f::Identity(), 100000000,
                              pairedScan, emptyImu, visibilityCalibration, directOptions,
                              visibilityCache, projected, &rgbObservations, &lidarObservations,
                              nullptr, false, Vec3f::Zero(), nullptr, nullptr, nullptr, 7);
    require(projected==1 && lidarObservations.size()==2 &&
            lidarObservations[0].sourceImage==7 && lidarObservations[1].sourceImage==0,
            "the scanned geometry outside the paired image inherited its photo ID");

    // An early distant image and a later nearby image both project the point.
    // An unpaired point must use the latter even when it is considered second.
    AcceptedScan moving=stationary;
    moving.lioMotion.back().world_from_imu_translation=Vec3d(0,0,2);
    const RgbPoseTimeline movingTimeline({moving},visibilityCalibration);
    auto farMeta=meta; farMeta.alignedReceiveNs=begin;
    auto nearMeta=greenMeta; nearMeta.alignedReceiveNs=end;
    DiskVoxelFusion::writeStandaloneChunk(rgbChunk,{throughHole});
    colourTiles.front().count=1;
    directOptions.output=visibilityRoot/"fallback.ply";
    StreamingProductStats fallbackStats;
    reprojectFinalRgb(visibilityTiles,colourTiles,{farMeta,nearMeta},directUsage,movingTimeline,
                      visibilityCalibration,directOptions,visibilityRoot,visibilityCache,fallbackStats);
    require(fallbackStats.afterSurface==1 && fallbackStats.sourceImagePoints[2]==1,
            "the earliest projecting image displaced a better fallback viewpoint");
    const ImageProjection centered{320,240,4};
    require(directRgbFallbackScore(centered, visibilityCalibration, Vec3f(0,0,1), Vec3f(0,0,-1)) < 0,
            "direct colour fallback accepted the reverse side of an observed surface");
    DiskVoxelFusion::writeStandaloneChunk(rgbChunk,{behind,throughHole,foreground});
    colourTiles.front().count=3;
    auto geometryA=behind;geometryA.sourceImage=9;
    auto geometryB=behind;geometryB.sourceImage=2;
    auto geometryC=behind;geometryC.sourceImage=0;
    auto combined=reduceVoxels({geometryA,geometryB,geometryC},.01f);
    auto staged=reduceVoxels({geometryA,geometryC},.01f);
    staged.push_back(geometryB);staged=reduceVoxels(staged,.01f);
    require(combined.size()==1 && combined[0].sourceImage==2 && staged[0].sourceImage==2,
            "time-paired source photograph was lost during streamed voxel reduction");
    std::cout<<"PASS: direct original RGB, unchanged XYZ, preferred paired photo and disabled visibility/refinement\n";
    // Final map colouring must also reach geometry absent from the original
    // per-scan colour candidates, without painting hidden background returns.
    visibilityOptions.rgbFromLidarGeometry=true;
    StreamingProductStats fullMapStats;
    reprojectFinalRgb(visibilityTiles,{}, {meta},imageUsage,stationaryTimeline,visibilityCalibration,
                     visibilityOptions,visibilityRoot,visibilityCache,fullMapStats);
    require(fullMapStats.afterSurface>1000 && fullMapStats.mapReprojectionUnseen>=1,
            "RGB final pass is still restricted to sparse per-scan candidates");

    // A photo with no scan-pair usage can still colour geometry observed at
    // another time. Identical redundant photos must not expand the pool.
    const fs::path duplicatePhoto=visibilityRoot/"duplicate.png";
    require(texture.save(QString::fromStdString(duplicatePhoto.string())),"cannot save duplicate texture");
    RgbMeta duplicate=meta;duplicate.image=duplicatePhoto;
    StreamingProductStats coverageStats;
    reprojectFinalRgb(visibilityTiles,{}, {meta,duplicate},{},stationaryTimeline,visibilityCalibration,
                     visibilityOptions,visibilityRoot,visibilityCache,coverageStats);
    require(coverageStats.afterSurface==fullMapStats.afterSurface && coverageStats.rgbValidCameras==2 &&
            coverageStats.rgbSelectedCameras==1 && coverageStats.rgbAddedCameras==1,
            "unused photo did not restore coverage or redundant photo expanded the pool");
    RgbMeta outOfTime=meta;outOfTime.alignedReceiveNs=end+1000000000LL;
    StreamingProductStats noPoseStats;
    reprojectFinalRgb(visibilityTiles,{}, {outOfTime},{},stationaryTimeline,visibilityCalibration,
                     visibilityOptions,visibilityRoot,visibilityCache,noPoseStats);
    require(noPoseStats.afterSurface==0 && noPoseStats.rgbValidCameras==0 &&
            noPoseStats.mapReprojectionUnseen==boardGeometry.size(),
            "out-of-trajectory image was used or absent RGB prevented LiDAR completion");

    // Two equally sharp whole images can have very different local detail.
    // The view at the actual projected patch must win; textureless surfaces
    // must still retain a usable non-zero score.
    QImage localTexture(640,480,QImage::Format_RGB888);localTexture.fill(QColor(128,128,128));
    for(int y=0;y<480;++y) for(int x=0;x<320;++x) {
        const int g=((x/8+y/8)%2) ? 80 : 180;
        localTexture.setPixelColor(x,y,QColor(g,g,g));
    }
    const fs::path localPhoto=visibilityRoot/"local_quality.png";
    require(localTexture.save(QString::fromStdString(localPhoto.string())),"cannot save local quality texture");
    ImageQuality localQuality;double localSharpness=0;QImage localDecoded;
    require(visibilityCache.get(localPhoto,localDecoded,localSharpness,&localQuality),"local quality decoding failed");
    MapRgbCamera qualityCamera;qualityCamera.sharpness=localSharpness;qualityCamera.quality=localQuality;
    const double detailed=mapRgbViewScore(qualityCamera,{160,240,3},visibilityCalibration);
    const double plain=mapRgbViewScore(qualityCamera,{480,240,3},visibilityCalibration);
    require(detailed>plain*1.8 && plain>0,"local quality failed to prefer detail or rejected plain surfaces");
    ImageQuality cachedQuality;double cachedSharpness=0;
    require(visibilityCache.get(localPhoto,localDecoded,cachedSharpness,&cachedQuality) &&
            cachedQuality.sharpness==localQuality.sharpness && cachedSharpness==localSharpness,
            "image cache discarded local quality on a hit");

    // Repeated noisy measurements of one sheet should become thinner;
    // sparse edges, an orthogonal crease and two populated parallel sheets
    // must remain distinct rather than being bridged by a fitted surface.
    std::vector<WeightedPoint> plane;
    std::vector<int> core;
    for (int y=-30;y<=30;++y) for(int x=-30;x<=30;++x) {
        const float z=0.009f*std::sin(x*1.71f+y*2.13f);
        plane.push_back({x*.01f,y*.01f,z,200,200,200,4,1,0,0,1});
        if(std::abs(x)<15 && std::abs(y)<15) core.push_back(static_cast<int>(plane.size()-1));
    }
    offline_surface::Config config; config.cleanup=false;
    offline_surface::Stats surfaceStats;
    const auto thin=offline_surface::fuse(plane,core,config,surfaceStats);
    double beforeVariance=0,afterVariance=0;
    for(int id:core) beforeVariance+=plane[static_cast<std::size_t>(id)].z*plane[static_cast<std::size_t>(id)].z;
    for(const auto& p:thin) afterVariance+=p.z*p.z;
    require(thin.size()==core.size() && surfaceStats.corrected>0 && afterVariance<0.75*beforeVariance,
            "RGB sheet fusion failed to reduce measurement thickness");
    auto doubleSheet=plane;
    for(auto& p:doubleSheet) p.z=0;
    for(const auto& p:plane) { auto other=p;other.z=.04f; doubleSheet.push_back(other); }
    std::vector<int> doubleCore;
    for(int id:core){doubleCore.push_back(id);doubleCore.push_back(id+static_cast<int>(plane.size()));}
    const auto preserved=offline_surface::fuse(doubleSheet,doubleCore,config,surfaceStats);
    require(preserved.size()==doubleCore.size(), "conservative fusion removed a parallel sheet");
    for(const auto& p:preserved) require(std::min(std::abs(p.z),std::abs(p.z-.04f))<0.005,
        "parallel surfaces were fused into an invented middle sheet");
    std::vector<WeightedPoint> crease;
    for(int y=-25;y<=25;++y) for(int x=0;x<=30;++x) {
        crease.push_back({x*.01f,y*.01f,0,200,200,200,4,1,-.7071f,0,.7071f});
        if(x) crease.push_back({0,y*.01f,x*.01f,200,200,200,4,1,-.7071f,0,.7071f});
    }
    std::vector<int> creaseCore;
    for(std::size_t i=0;i<crease.size();++i) if(std::abs(crease[i].y)<.15f)
        creaseCore.push_back(static_cast<int>(i));
    const auto sharp=offline_surface::fuse(crease,creaseCore,config,surfaceStats);
    require(sharp.size()==creaseCore.size(), "conservative fusion removed a sharp edge");
    for(const auto& p:sharp) require(std::min(std::abs(p.x),std::abs(p.z))<.004,
        "surface fusion rounded a sharp crease");
    auto sparse=plane;
    std::vector<int> sparseCore;
    for(int i=-10;i<=10;++i) {
        sparseCore.push_back(static_cast<int>(sparse.size()));
        sparse.push_back({i*.01f,0,.065f,200,200,200,1,1,0,0,1});
    }
    const auto lines=offline_surface::fuse(sparse,sparseCore,config,surfaceStats);
    require(lines.size()==sparseCore.size(), "conservative fusion removed a sparse thin feature");
    for(const auto& p:lines) require(std::abs(p.z-.065f)<.004,
        "a sparse thin feature was pulled into a neighbouring plane");
    std::cout << "PASS: k3 branch, NaN, resolution, LiDAR/IMU transform, image-time pose, geometry preservation, interpolation/bounds\n";
    std::cout << "PASS: repeated-view best colour, chunk associativity, plane thickness, parallel surfaces, sharp creases, sparse features\n";
    std::cout << "PASS: accumulated visibility, real hole preservation, final-geometry reprojection and photo source counts\n";
    std::cout << "PASS: coverage-based unused photos, duplicate suppression, missing image pose and local patch quality\n";
}
