# 纯激光强度显示

默认入口仍是 `run_cpp.bat`，带实时预览。

```powershell
.\run_cpp.bat ".\offline_18" ".\reconstruction_new\rgb_registered.ply"
```

纯激光 `lidar_registered.ply` 使用 Blue → Green → Yellow → Red 强度伪色。
这是显示颜色，不是物体类别，也不是相机拍到的 RGB。相机产品
`rgb_registered.ply` 仍使用照片取色。

旧版按 0–255 映射；offline18 的约 94.5% 点强度低于 40，导致大面积蓝色。
新版默认统计最终整张地图的 P02–P98 强度范围，统一归一化并对两端饱和。
原始 `scalar_Intensity` 不变，不删除低/高强度点；最小显示跨度为 8，
避免把均匀材料上的极小数值差异放大成强烈颜色差异。

预览在第一个至少有 2000 个有效强度点的快照锁定范围，运行时不逐帧跳变。
最终文件按完整地图重算统一范围；因此完成时预览可能有一次颜色调整。
实际范围和有效强度数量写入 `stats.json`、`fusion_stats.json`。

## 查看软件

选择 **RGB / Colors** 可直接看到文件写入的强度伪色。若在 CloudCompare 等软件中
选择 **Intensity 标量场**，软件会重新应用自己的色标和范围；请按报告中的
`intensity_display_min` / `intensity_display_max` 设置饱和显示范围。
例如本次 offline18 使用约 0.1–47.4。不同扫描分别自动取范围，
不同地图中的同一颜色不一定代表相同的绝对强度。

## 固定范围比较多次扫描

```powershell
.\run_cpp.bat ".\offline_18" ".\reconstruction_fixed\rgb_registered.ply" --intensity-min 0 --intensity-max 50
```

指定任意手动边界会关闭自动范围。`--intensity-auto` 可再次启用自动范围；
参数按命令行顺序生效。`--intensity-fixed` 使用给定边界，默认边界 0–255。
`--intensity-palette gray` 是可选灰度，默认仍是彩色 `bgyr`。

## 旧文件只改显示，不重算几何

```powershell
.\build\intensity_recolor.exe INPUT.ply NEW_OUTPUT.ply
.\build\intensity_recolor.exe INPUT.ply NEW_OUTPUT.ply bgyr 0 50
```

输出必须是新路径。工具逐字节保留非 RGB 属性，包括坐标、原始强度、法向和顺序；
支持二进制小端、仅顶点的 PLY，带 uchar RGB 和 float `scalar_Intensity`。
旁边的 `.intensity.json` 记录显示范围。

## 开源依据

- CloudCompare 的 BGYR 色标：
  https://github.com/CloudCompare/CloudCompare/blob/master/libs/qCC_db/src/ccColorScalesManager.cpp
- CloudCompare 的显示/饱和范围：
  https://github.com/CloudCompare/CloudCompare/blob/master/libs/qCC_db/src/ccScalarField.cpp
- RViz2 默认开启自动强度边界，支持 rainbow：
  https://github.com/ros2/rviz/blob/rolling/rviz_default_plugins/src/rviz_default_plugins/displays/pointcloud/transformers/intensity_pc_transformer.cpp

P02–P98 是本项目用于抑制少量极端反射值的显示策略，并非声称商用扫描仪内部均采用该参数。
