"""Compare identical exported vertices before/after surface reconstruction.

Patch centers/normals come from the earlier raw-return comparison, independent
of this candidate. These are descriptive consistency metrics, not metrology:
some patches contain curved surfaces or multiple physical objects.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_ply(path):
    types = {'float': '<f4', 'uchar': 'u1', 'uint': '<u4', 'double': '<f8'}
    fields = []
    with path.open('rb') as f:
        count = None
        vertex = False
        while True:
            line = f.readline().decode('ascii').strip()
            if not line:
                raise ValueError('Incomplete PLY header')
            row = line.split()
            if row[0] == 'format' and row[1] != 'binary_little_endian':
                raise ValueError('Expected binary little-endian PLY')
            if row[0] == 'element':
                vertex = row[1] == 'vertex'
                if vertex:
                    count = int(row[2])
            if row[0] == 'property' and vertex:
                fields.append((row[2], types[row[1]]))
            if line == 'end_header':
                offset = f.tell()
                break
    return np.memmap(path, dtype=np.dtype(fields), offset=offset, shape=(count,), mode='r')


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    original = read_ply(a.baseline)
    candidate = np.memmap(a.candidate / 'aligned_xyz.bin', dtype='<f4', mode='r').reshape(-1, 3)
    if len(original) != len(candidate):
        raise ValueError('Candidate must preserve every input vertex in order')
    ix = np.arange(0, len(original), a.stride)
    p = np.column_stack([original[k][ix] for k in ('x', 'y', 'z')]).astype(np.float64)
    q = np.asarray(candidate[ix], dtype=np.float64)
    if not np.isfinite(q).all():
        raise ValueError('Invalid candidate coordinates')
    tree = cKDTree(p)
    patches = json.loads(a.patches.read_text())
    rows, samples = [], []
    for k, patch in enumerate(patches):
        center, normal = np.array(patch['center']), np.array(patch['normal'])
        ids = np.asarray(tree.query_ball_point(center, .28), dtype=int)
        if len(ids) < 50:
            continue
        # Membership is fixed exclusively by the original cloud.
        d = p[ids] - center
        residual = d @ normal
        keep = abs(residual) < .10
        ids, d, residual = ids[keep], d[keep], residual[keep]
        if len(ids) < 50:
            continue
        t = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
        t /= np.linalg.norm(t)
        v = np.cross(normal, t)
        xy = np.column_stack((d @ t, d @ v))
        # Fit only a baseline affine trend, shared by both measurements.
        design = np.column_stack((np.ones(len(ids)), xy))
        beta = np.linalg.lstsq(design, residual, rcond=None)[0]
        for _ in range(4):
            error = residual - design @ beta
            w = np.minimum(1., .015 / np.maximum(abs(error), 1e-9))
            beta = np.linalg.lstsq(design * np.sqrt(w[:, None]), residual * np.sqrt(w), rcond=None)[0]
        r = np.column_stack((residual, (q[ids] - center) @ normal)) - (design @ beta)[:, None]
        width = np.ptp(np.percentile(r, [5, 95], axis=0), axis=0) * 1000
        shift = float(np.median((q[ids] - p[ids]) @ normal) * 1000)
        rows.append({'patch': k, 'points': len(ids), 'center': center.tolist(),
                     'width_before_mm': float(width[0]), 'width_after_mm': float(width[1]),
                     'center_shift_mm': shift})
        samples.append((xy, r, ids))
    before = np.array([r['width_before_mm'] for r in rows])
    after = np.array([r['width_after_mm'] for r in rows])
    change = after - before
    displacement = np.linalg.norm(q - p, axis=1) * 1000
    result = {'input_points': len(original), 'output_points': len(candidate),
              'sampled_same_vertices': len(ix), 'fixed_patches': len(rows),
              'width_p05_p95_median_before_after_mm': [float(np.median(before)), float(np.median(after))],
              'median_width_change_mm': float(np.median(change)),
              'improved_over_1mm': int((change < -1).sum()), 'worsened_over_1mm': int((change > 1).sum()),
              'unchanged_within_1mm': int((abs(change) <= 1).sum()),
              'absolute_patch_center_shift_p50_p95_mm': np.percentile(np.abs([r['center_shift_mm'] for r in rows]), [50, 95]).tolist(),
              'point_displacement_p50_p95_max_mm': np.r_[np.percentile(displacement, [50, 95]), displacement.max()].tolist(),
              'no_vertices_deleted': True, 'ground_truth_available': False,
              'caution': 'Fixed local widths describe consistency; shrinking them does not establish true accuracy.'}
    (a.output / 'report.json').write_text(json.dumps(result, indent=2))
    (a.output / 'patches.json').write_text(json.dumps(rows, indent=2))
    selected = [int(np.argmin(abs(change - np.median(change)))), int(np.argmin(change)), int(np.argmax(change))]
    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    for row, k in enumerate(selected):
        xy, residual, ids = samples[k]
        cut = abs(xy[:, 1]) < .025
        for j, (label, color) in enumerate((('Before', '#3275a8'), ('Surface candidate', '#df8030'))):
            axes[row, j].scatter(xy[cut, 0] * 1000, residual[cut, j] * 1000, s=3, alpha=.45, color=color, rasterized=True)
            axes[row, j].set(xlim=(-280, 280), ylim=(-100, 100), xlabel='Tangent / mm', ylabel='Normal residual / mm',
                             title=f"{label}: patch {rows[k]['patch']}, width {[before[k], after[k]][j]:.1f} mm")
            axes[row, j].grid(alpha=.2)
    fig.suptitle('Same points, fixed baseline regions/normals: typical, most improved, most worsened')
    fig.tight_layout()
    fig.savefig(a.output / 'fixed_slice_comparison.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(before, after, c=np.clip(change, -15, 15), cmap='coolwarm', s=18)
    limit = max(before.max(), after.max()) * 1.03
    ax.plot([0, limit], [0, limit], 'k--', lw=.8)
    ax.set(xlabel='Before width / mm', ylabel='After width / mm', title=f'All {len(rows)} fixed regions', xlim=(0, limit), ylim=(0, limit))
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(a.output / 'all_patch_widths.png', dpi=160)
    plt.close(fig)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('patches', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--stride', type=int, default=3)
    run(parser.parse_args())
