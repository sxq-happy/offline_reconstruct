"""Verify completed LiDAR/RGB exports and shared finalized geometry."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from compare_surface_reconstruction import read_ply


def run(a):
    root = a.directory
    if int((root / 'exit_code.txt').read_text().strip()) != 0:
        raise ValueError('Mapper did not finish successfully')
    report = {'exit_code': 0, 'files': {}}
    xyz = {}
    for name in ('lidar_registered.ply', 'rgb_registered.ply'):
        path = root / name
        cloud = read_ply(path)
        # The two products have no trailing elements; catches partial writes.
        if path.stat().st_size != cloud.offset + cloud.dtype.itemsize * len(cloud):
            raise ValueError(f'PLY payload size mismatch: {path}')
        points = np.column_stack([cloud[k] for k in ('x', 'y', 'z')])
        if not len(points) or not np.isfinite(points).all():
            raise ValueError(f'Empty or nonfinite point cloud: {path}')
        report['files'][name] = {'points': len(points), 'bytes': path.stat().st_size,
                                'invalid_coordinates': 0, 'properties': list(cloud.dtype.names)}
        xyz[name] = points
    tree = cKDTree(xyz['lidar_registered.ply'])
    maximum = 0.
    for start in range(0, len(xyz['rgb_registered.ply']), 100000):
        distance = tree.query(xyz['rgb_registered.ply'][start:start + 100000], k=1, workers=2)[0]
        maximum = max(maximum, float(distance.max()))
    report['rgb_to_final_lidar_maximum_distance_m'] = maximum
    if maximum > 1e-6:
        raise ValueError(f'RGB geometry differs from finalized LiDAR geometry: {maximum} m')
    stats = json.loads((root / 'stats.json').read_text())
    for key in ('failed_scans', 'fusion_failures', 'surface_mode', 'surface_wide_support', 'surface_multiscale',
                'rgb_direct_color', 'rgb_occlusion_check', 'image_time_offset_s',
                'surface_no_support', 'surface_normal_conflict', 'surface_depth_conflict',
                'surface_structure_protected', 'surface_displacement_limited'):
        report[key] = stats.get(key)
    if stats['failed_scans'] or stats['fusion_failures']:
        raise ValueError('Mapper reported scan/fusion failures')
    a.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    run(parser.parse_args())
