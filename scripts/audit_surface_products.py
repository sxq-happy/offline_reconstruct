"""Same 120 mm neighbourhood metric as commercial_audit.py, plus fixed patches.

Independent-scene thickness distributions are descriptive, not absolute sensor
accuracy. The paired comparison fixes centers/normals from the baseline only.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.spatial import cKDTree
from compare_surface_reconstruction import read_ply


def quantiles(a):
    if not len(a):
        return None
    return dict(zip(('p05', 'p25', 'median', 'p75', 'p95'), np.percentile(a, [5, 25, 50, 75, 95]).tolist()))


def audit(path):
    data = read_ply(path)
    full = np.column_stack([data[k] for k in ('x', 'y', 'z')]).astype(np.float64)
    if not np.isfinite(full).all():
        raise ValueError(f'Nonfinite vertices in {path}')
    tree = cKDTree(full)
    rng = np.random.default_rng(20261115)
    ids = rng.choice(len(full), min(60000, len(full)), replace=False)
    widths, counts, patches = [], [], []
    for i in ids[:6000]:
        group = tree.query_ball_point(full[i], .12)
        if len(group) < 25:
            continue
        cloud = full[group]
        if len(cloud) > 500:
            cloud = cloud[rng.choice(len(cloud), 500, replace=False)]
        mean = cloud.mean(0)
        d = cloud - mean
        values, vectors = np.linalg.eigh(d.T @ d / len(cloud))
        if values[1] < .00008 or values[0] > .12 * values[1] or values[1] < .08 * values[2]:
            continue
        normal = vectors[:, 0]
        width = float(np.ptp(np.percentile(d @ normal, [5, 95])) * 1000)
        widths.append(width)
        counts.append(len(group))
        full_residual = (full[group] - mean) @ normal
        patches.append({'query': full[i].tolist(), 'center': mean.tolist(), 'normal': normal.tolist(), 'width_mm': width,
                        'full_width_mm': float(np.ptp(np.percentile(full_residual, [5, 95])) * 1000)})
    result = {'path': str(path), 'points': len(full), 'query_count': min(6000, len(ids)),
              'radius_m': .12, 'accepted_patches': len(widths), 'local_planar_p05_p95_width_mm': quantiles(widths),
              'patch_support': quantiles(counts)}
    return result, patches, full, tree


def paired(patches, candidate, tree):
    rows = []
    for patch in patches:
        ids = tree.query_ball_point(patch['query'], .12)
        before = patch['full_width_mm']
        if len(ids) < 25:
            rows.append({'before_mm': before, 'after_mm': None, 'support': len(ids)})
            continue
        residual = (candidate[ids] - patch['center']) @ np.array(patch['normal'])
        rows.append({'before_mm': before, 'after_mm': float(np.ptp(np.percentile(residual, [5, 95])) * 1000),
                     'support': len(ids), 'center_shift_mm': float(np.median(residual) * 1000)})
    valid = [r for r in rows if r['after_mm'] is not None]
    change = np.array([r['after_mm'] - r['before_mm'] for r in valid])
    return {'baseline_regions': len(patches), 'supported_candidate_regions': len(valid),
            'before_mm': quantiles([r['before_mm'] for r in valid]),
            'after_mm': quantiles([r['after_mm'] for r in valid]),
            'paired_width_change_mm': quantiles(change),
            'improved_over_1mm': int((change < -1).sum()), 'worsened_over_1mm': int((change > 1).sum())}, rows


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    report = {'metric': '120 mm physical radius; local PCA; P05-P95 normal width',
              'limitation': 'Different scenes and no ground truth: width is not absolute accuracy.', 'products': {}}
    baseline = None
    for spec in a.products:
        name, filename = spec.split('=', 1)
        result, patches, full, tree = audit(Path(filename))
        report['products'][name] = result
        if name == 'baseline':
            baseline = patches
        elif baseline is not None and name != 'commercial':
            result['paired_fixed_baseline'], rows = paired(baseline, full, tree)
            (a.output / f'{name}_paired.json').write_text(json.dumps(rows, indent=2))
        (a.output / f'{name}_patches.json').write_text(json.dumps(patches, indent=2))
        (a.output / 'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps({name: result}, indent=2), flush=True)
        del full, tree


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('products', nargs='+', help='name=file.ply; list baseline before candidates')
    run(parser.parse_args())
