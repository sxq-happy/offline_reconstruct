# Offline LiDAR-RGB Point Cloud Reconstruction (离线激光点云高精度真彩色重建)

Windows C++17 离线激光雷达（Livox Mid-360 + IMU）与 RGB 相机（RealSense D435）三维重建与高精度真彩色赋色系统。程序直接解析 ROS 2 SQLite/CDR 数据包，Windows 端无需安装 ROS 2。

---

## 1. 工程目录架构 (Project Structure)

```text
offline_reconstruct/
├── src/                         # 【核心算法源码】C++17 激光惯性建图、表面融合与高精度 RGB 赋色模块
├── calibration/
│   └── current/                 # 【本地标定参数】程序默认自动加载（mid360.yaml, camera_pinhole.yaml）
├── data/
│   └── captures/                # 【原始采集输入】从开发板下载的采集文件夹统一放在这里
│       └── <采集名称>/           #   ├── raw_lidar_imu_rosbag2/  (.db3 + metadata.yaml)
│                                #   ├── images/                 (原始 JPEG 图像帧)
│                                #   └── rgb_frames.csv          (图像曝光时间戳索引)
├── outputs/                     # 【重建结果输出】自动按采集名称分目录保存点云与轨迹
│   └── <采集名称>/               #   ├── rgb_registered.ply      (高精度真彩色点云)
│                                #   ├── lidar_registered.ply    (完整激光点云)
│                                #   └── camera_poses.csv / trajectory_se3.csv / stats.json
├── scripts/                     # Python 预览、标定、校验与分析脚本
├── tests/                       # C++ 单元测试套件
├── docs/                        # 历史算法与采集说明文档
├── build/                       # 编译输出目录 (offline_reconstruct_cpp.exe)
├── CMakeLists.txt               # CMake 构建配置
├── run_cpp.bat                  # 一键离线重建启动脚本
└── build_msvc.bat               # 一键 MSVC + Ninja 编译脚本
```

---

## 2. 标定参数加载逻辑（无需开发板输出标定文件）

- **自动加载本地标定**：无论通过 `run_cpp.bat` 还是直接运行 `build\offline_reconstruct_cpp.exe`，程序**默认自动加载本地工作站 `calibration/current/` 下的 `mid360.yaml`（外参 `Rcl/Pcl`、雷达-IMU 外参、时间偏移 `img_time_offset`）和 `camera_pinhole.yaml`（相机内参与畸变）**。
- **开发板无需提供标定文件**：从开发板下载采集数据时，只需要包含 `raw_lidar_imu_rosbag2/`、`images/` 和 `rgb_frames.csv`。即便采集包中仍带有开发板旧的标定快照，程序默认也会以本地 `calibration/current/` 为准，无需手动删除或替换。
- 若需回溯不同安装结构的老数据并强行使用采集目录内自带的旧标定，可显式加上 `--capture-camera-extrinsics`；若需临时指定其他标定文件，可加 `--camera-extrinsics <path>`。

---

## 3. 快速使用流程 (Quick Start)

### 第一步：放置采集数据
将从开发板下载的采集目录放到 `data\captures\` 下，例如：
`data\captures\offline_19\`

### 第二步：一键运行重建与赋色
在工程根目录执行（直接传采集文件夹名即可，输出自动写入 `outputs\offline_19\`）：

```bat
run_cpp.bat offline_19
```

常用参数：
- **关闭实时预览窗口**（后台静默跑完）：
  ```bat
  run_cpp.bat offline_19 --no-preview
  ```
- **仅重跑 RGB 赋色**（跳过 LiDAR SLAM，直接复用已有结果目录中的 `lidar_registered.ply` 与 `camera_poses.csv`，输出到新目录避免覆盖）：
  ```bat
  run_cpp.bat offline_19 outputs\offline_19_recolored\rgb_registered.ply --no-preview --recolor-from outputs\offline_19
  ```
- **指定 5 mm 体素采样 / 纯激光建图**：追加 `--lidar-map-voxel 0.005 --map-voxel 0.005` 或 `--lidar-only`。
- **回退旧版直赋模式**：追加 `--rgb-direct-color`。

---

## 4. 核心算法管线 (Core Pipeline)

1. **紧耦合激光-惯性里程计与回环优化**：基于 Mid-360 `CustomMsg.timebase` 统一硬件时钟、200 Hz IMU 预积分逐点运动去畸变、静止启动锁定、BTC 全局回环检测与 Ceres SE(3) 位姿图优化。
2. **多尺度鲁棒表面重建**：基于磁盘分块的流式体素融合、观测加权曲面重构与细小特征保护。
3. **高精度真彩色 RGB 赋色（默认开启）**：
   - **防穿模遮挡保护**：距离自适应 Z-buffer 闭孔撒点 + `±5 px` 前景深度跳变轮廓保护带，阻断近景设备/支架颜色溢涂到背景墙面与地面；
   - **全局几何与色温精修**：滑动窗口多帧几何位姿微调 + 共享镜头径向暗角（$v_1 r^2 + v_2 r^4$）联合标定补偿 + 全局零均值分通道曝光/白平衡一致化；
   - **图割选帧与 3-DoF 接缝对齐**：局部梯度清晰度（GMI）+ 跨视角离群惩罚 + Boykov-Veksler-Zabih 图割 α-Expansion 单视角选帧（保持文字 100% 锐利无模糊）+ 3D 切平面尺度不变多线程 3-DoF ZNCC 消除跨帧断层；
   - **无 LiDAR 前景视差过滤与接缝平滑**：同尺度多视角视差遮挡剔除（消除无 LiDAR 回波的细金属杆/玻璃投印）+ 全局 3D 拉普拉斯零均值接缝色差平滑。

---

## 5. 编译与单元测试 (Build & Tests)

环境要求：Visual Studio 2022 C++ Build Tools、CMake 3.24+、Ninja，以及 Qt 5.15 / PCL 1.13 / Eigen / SQLite 依赖包（默认路径 `D:\desk_file\point\tools\cpp_env\Library`，可通过 `CPP_DEPS_ROOT` 覆盖；第三方源码获取说明见 `THIRD_PARTY_NOTICES.md`）。

```bat
build_msvc.bat
```

运行单元测试：

```bat
cmake --build build --target surface_reconstruction_test intensity_display_test rgb_projection_test rgb_refinement_test --parallel
build\rgb_projection_test.exe
build\rgb_refinement_test.exe
```
