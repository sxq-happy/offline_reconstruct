"""Thickness on fixed original vertices, centers and normals at 120 mm.

Independent of candidate planarity/point selection. All original regions stay
in the audit, including regions where the candidate makes no improvement.
This measures consistency rather than absolute geometric accuracy.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from compare_surface_reconstruction import read_ply
from audit_surface_products import quantiles


def run(a):
    original = read_ply(a.baseline)
    p = np.column_stack([original[k] for k in ('x', 'y', 'z')]).astype(np.float64)
    path = a.candidate / 'aligned_xyz.bin'
    if path.stat().st_size != len(p) * 12:
        raise ValueError('Candidate must preserve original vertices in order')
    q = np.memmap(path, dtype='<f4', mode='r').reshape(-1, 3)
    if not np.isfinite(q).all():
        raise ValueError('Nonfinite candidate geometry')
    tree = cKDTree(p)
    patches = json.loads(a.patches.read_text())
    rows = []
    for i, patch in enumerate(patches):
        ids = tree.query_ball_point(patch['query'], .12)
        normal, center = np.array(patch['normal']), np.array(patch['center'])
        before = (p[ids] - center) @ normal
        after = (q[ids].astype(np.float64) - center) @ normal
        widths = [float(np.ptp(np.percentile(r, [5, 95])) * 1000) for r in (before, after)]
        rows.append({'patch': i, 'vertices': len(ids), 'before_mm': widths[0], 'after_mm': widths[1],
                     'center_shift_mm': float(np.median(after - before) * 1000)})
    before, after = np.array([[r['before_mm'], r['after_mm']] for r in rows]).T
    displacement = np.linalg.norm(q.astype(np.float64) - p, axis=1) * 1000
    report = {'metric': 'Fixed original vertices, centers and normals; 120 mm radius; P05-P95 width',
              'baseline': str(a.baseline), 'candidate': str(a.candidate), 'patches': len(rows),
              'input_points': len(p), 'output_points': len(q), 'no_vertices_deleted': True,
              'before_mm': quantiles(before), 'after_mm': quantiles(after),
              'change_mm': quantiles(after - before),
              'improved_over_1mm': int(np.sum(after < before - 1)),
              'worsened_over_1mm': int(np.sum(after > before + 1)),
              'regions_below_10mm': int(np.sum(after < 10)),
              'absolute_center_shift_mm': quantiles(np.abs([r['center_shift_mm'] for r in rows])),
              'displacement_mm': quantiles(displacement),
              'limitation': 'Local consistency is not absolute accuracy; some patches contain multiple surfaces.'}
    a.output.write_text(json.dumps({'summary': report, 'regions': rows}, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('patches', type=Path)
    parser.add_argument('output', type=Path)
    run(parser.parse_args())
