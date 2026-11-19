# Offline reconstruction

Windows C++17 offline reconstruction for Livox MID-360, IMU and RealSense D435 captures. The program reads ROS 2 bag SQLite/CDR records directly; ROS 2 is not required on the PC.

## Current pipeline

- FAST-LIO-style tightly coupled LiDAR/IMU estimation, validated startup stationary locking and per-point motion deskew.
- BTC place recognition, geometric loop validation and Ceres SE3 pose-graph optimization.
- Disk-backed fusion, observation-weighted multiscale robust surface reconstruction, fine-feature protection and small-scale curved surfaces.
- Direct RGB projection onto finalized LiDAR geometry; reflectivity display for the pure LiDAR product.
- Interactive preview, PLY export, trajectory and quality statistics.

The experimental opposing-view layer branch is disabled by default (`--surface-layers` enables it). Corner mixture, local multi-scan and spatial bundle experiments are also disabled by default. The default map voxels are 10 mm; voxel size is not an accuracy specification.

## Input capture

Keep the original capture directory intact:

```text
capture/
  raw_lidar_imu_rosbag2/       # metadata.yaml and SQLite .db3 files
  images/                    # original JPEG frames
  rgb_frames.csv             # image timing and indexing
  mid360.yaml
  camera_pinhole.yaml
  imu_initialization.yaml
```

## Dependencies and build

Requires Visual Studio 2022 C++ Build Tools, CMake 3.24+, Ninja, and Qt 5.15, PCL 1.13, Eigen and SQLite development libraries. The existing local dependency bundle defaults to `D:\desk_file\point\tools\cpp_env\Library`; set `CPP_DEPS_ROOT` for another location. Preview requires Python with the dependencies imported by `preview_viewer.py`.

External libraries and their compiled binaries are not committed. Before building:

1. Obtain Ceres Solver 2.2.0 source archive from its official repository, save it as `ceres-2.2.0.zip` at the project root. `build_msvc.bat` invokes `build_ceres_msvc.bat` when the private Ceres installation is absent.
2. Obtain `https://github.com/hku-mars/btc_descriptor` separately under `_deps/btc_descriptor`, including `src/btc.cpp` and `include/btc.h`. Run `python scripts/prepare_btc_standalone.py` to add explicit Windows declarations. Local no-ROS shims are committed under `_deps/btc_standalone`. See `THIRD_PARTY_NOTICES.md` for the upstream licensing status.
3. The optional `balm_replay` target requires a separate upstream `https://github.com/hku-mars/BALM` checkout under `_deps/BALM-official`. It is not needed for the default executable.

```bat
build_msvc.bat
```

## Run with preview

```bat
run_cpp.bat "D:\captures\scan01" "D:\results\scan01\rgb_registered.ply"
```

The launcher selects `calibration/current` camera extrinsics by default. Use matching sensor mounting. For historical data recorded with a different mounting, explicitly use its capture calibration:

```bat
run_cpp.bat "D:\captures\scan01" "D:\results\scan01_original\rgb_registered.ply" --capture-camera-extrinsics
```

Use a new output directory for each comparison. `--no-preview` disables the viewer; `--lidar-only` skips RGB; `--lidar-map-voxel 0.005 --map-voxel 0.005` requests 5 mm output sampling. `build\offline_reconstruct_cpp.exe --help` lists options.

Outputs include `lidar_registered.ply`, `rgb_registered.ply`, trajectory files, `stats.json`, `fusion_stats.json`, and preview snapshots. Original photos remain in the capture; optional `--export-rgb-keyframes` copies only contributing photos.

## Checks

```bat
cmake --build build --target surface_reconstruction_test intensity_display_test rgb_projection_test
build\surface_reconstruction_test.exe fixture.csv features
build\intensity_display_test.exe
build\rgb_projection_test.exe
```

`features` runs experimental-layer/corner regressions as well as the production geometry checks. Analytic-fixture surface errors and local P05-P95 widths are not absolute scanner accuracy. No universal sub-10-mm guarantee is made.

## Repository contents

Source, tests, analysis tools, current calibration and build scripts are versioned. Raw captures, generated clouds, experiment backups, external dependencies and build outputs remain local and are ignored. `scripts/download_board_capture.py` is a local helper containing device credentials and is deliberately excluded.
