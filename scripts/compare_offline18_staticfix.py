"""Fixed-return, bounded-memory thickness comparison for offline_18.

Uses deterministic samples of identical observations. Patch selection uses
baseline geometry only, and the physical static interval ends at scan 750.
No filtering, pose fitting or smoothing is applied to either cloud.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_raw_geometry import DTYPE


def frame_spans(records):
    cuts = np.r_[0, np.flatnonzero(records['id'][1:] != records['id'][:-1]) + 1, len(records)]
    return {int(records['id'][lo]): (lo, hi) for lo, hi in zip(cuts[:-1], cuts[1:])}


def keys(records):
    dtype = np.dtype([('offset', '<u4'), ('flags', '<u4'), ('range', '<f4'), ('occurrence', '<u4')])
    key = np.zeros(len(records), dtype=dtype)
    for name in ('offset', 'flags', 'range'):
        key[name] = records[name]
    order = np.argsort(key, kind='stable')
    change = np.r_[True, key[order][1:] != key[order][:-1]]
    starts = np.maximum.accumulate(np.where(change, np.arange(len(order)), 0))
    key['occurrence'][order] = np.arange(len(order)) - starts
    return key


def metric(local, ids):
    residual = local[:, 0]
    rows = []
    for scan in np.unique(ids):
        group = residual[ids == scan]
        if len(group) >= 3:
            rows.append((int(scan), np.median(group), np.std(group)))
    rows = np.asarray(rows).reshape(-1, 3)
    width = lambda values: float(np.ptp(np.percentile(values, [5, 95])) * 1000) if len(values) >= 8 else None
    phases = {'startup': rows[:, 0] < 100, 'static': (rows[:, 0] >= 100) & (rows[:, 0] < 750),
              'moving': rows[:, 0] >= 750}
    result = {'thickness_mm': width(residual), 'within_scan_sigma_mm': float(np.median(rows[:, 2]) * 1000) if len(rows) else None,
              'between_scan_width_mm': width(rows[:, 1]), 'scan_count': len(rows)}
    for phase, mask in phases.items():
        result[phase + '_scan_count'] = int(mask.sum())
        result[phase + '_between_scan_width_mm'] = width(rows[mask, 1])
        result[phase + '_thickness_mm'] = width(residual[np.isin(ids, rows[mask, 0])])
    a, b = rows[phases['static'], 1], rows[phases['moving'], 1]
    result['moving_minus_static_median_mm'] = float((np.median(b) - np.median(a)) * 1000) if len(a) >= 8 and len(b) >= 8 else None
    return result, rows


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    raw = [np.memmap(p / 'observations.bin', mode='r', dtype=DTYPE) for p in (args.baseline, args.candidate)]
    spans = [frame_spans(r) for r in raw]
    arrays = [[], []]
    common = 0
    for scan, (lo, hi) in spans[0].items():
        if scan not in spans[1]:
            continue
        a = raw[0][lo:hi]
        b = raw[1][slice(*spans[1][scan])]
        if len(a) == len(b) and all(np.array_equal(a[k], b[k]) for k in ('offset', 'flags', 'range')):
            common += len(a)
            arrays[0].append(a[::args.stride].copy())
            arrays[1].append(b[::args.stride].copy())
        else:
            _, ia, ib = np.intersect1d(keys(a), keys(b), assume_unique=True, return_indices=True)
            order = np.argsort(ia)
            common += len(ia)
            arrays[0].append(a[ia[order][::args.stride]])
            arrays[1].append(b[ib[order][::args.stride]])
    sampled = [np.concatenate(a) for a in arrays]
    del arrays
    ids = sampled[0]['id']
    points = [np.asarray(s['p'], dtype=np.float64) for s in sampled]
    tree = cKDTree(points[0])
    rng = np.random.default_rng(20261115)
    static = np.flatnonzero((ids >= 100) & (ids < 750))
    queries = rng.choice(static, min(4000, len(static)), replace=False)
    details, centers, examples = [], [], []
    for ix in queries:
        query = points[0][ix]
        if any(np.linalg.norm(query - c) < .4 for c in centers):
            continue
        indices = np.asarray(tree.query_ball_point(query, .32))
        phase = ids[indices]
        q = points[0][indices][(phase >= 100) & (phase < 750)]
        if len(q) < 80:
            continue
        center = q.mean(0)
        values, basis = np.linalg.eigh(np.cov(q.T))
        if values[1] < .002 or values[0] > .06 * values[1] or values[1] < .12 * values[2]:
            continue
        local = [(p[indices] - center) @ basis for p in points]
        a, ar = metric(local[0], phase)
        if a['static_scan_count'] < 20 or a['moving_scan_count'] < 12:
            continue
        b, br = metric(local[1], phase)
        centers.append(center)
        details.append({'center': center.tolist(), 'normal': basis[:, 0].tolist(),
                        'sampled_returns': len(indices), 'baseline': a, 'candidate': b})
        examples.append((local, phase, (ar, br)))
        if len(details) >= 160:
            break
    if len(details) < 10:
        raise ValueError(f'Only {len(details)} well-observed physical patches')
    result = {'input_returns': [len(r) for r in raw], 'common_returns': common,
              'unmatched_returns': [len(r) - common for r in raw], 'stride': args.stride,
              'identical_sampled_returns': len(sampled[0]), 'patches': len(details),
              'moving_start_scan': 750, 'no_geometry_modification': True}
    for name in details[0]['baseline']:
        if name.endswith('count'):
            continue
        values = np.array([[d[v][name] for v in ('baseline', 'candidate')] for d in details
                           if all(d[v][name] is not None for v in ('baseline', 'candidate'))])
        result[name] = {'median_before_after': np.median(values, axis=0).tolist(),
                        'median_change_mm': float(np.median(values[:, 1] - values[:, 0])),
                        'improved_over_1mm': int(np.count_nonzero(values[:, 1] < values[:, 0] - 1)),
                        'worsened_over_1mm': int(np.count_nonzero(values[:, 1] > values[:, 0] + 1))}
    for filename, content in (('summary.json', result), ('patches.json', details)):
        (args.output / filename).write_text(json.dumps(content, indent=2), encoding='utf-8')
    widths = np.array([d['baseline']['thickness_mm'] for d in details])
    changes = np.array([d['candidate']['thickness_mm'] - d['baseline']['thickness_mm'] for d in details])
    selected = [int(np.argmin(abs(widths - np.median(widths)))), int(np.argmin(changes)), int(np.argmax(changes))]
    fig, axes = plt.subplots(3, 2, figsize=(13, 11))
    for row, i in enumerate(selected):
        local, phase, per_scan = examples[i]
        for j, (label, color) in enumerate((('baseline', '#287aaf'), ('static-lock fix', '#e18732'))):
            r = per_scan[j]
            axes[row, 0].plot(r[:, 0], r[:, 1] * 1000, '.', ms=2, alpha=.7, label=label, color=color)
            narrow = abs(local[j][:, 1]) < .02
            axes[row, 1].scatter(local[j][narrow, 2], local[j][narrow, 0] * 1000, s=2,
                                  alpha=.4, color=color, label=label, rasterized=True)
        axes[row, 0].axvline(750, color='gray', ls='--')
        axes[row, 0].set(xlabel='Scan (motion begins around 750)', ylabel='Per-scan median / mm')
        axes[row, 1].set(xlabel='Tangent / m', ylabel='Normal / mm', ylim=(-100, 100))
        for ax in axes[row]:
            ax.grid(alpha=.2)
            ax.legend()
        axes[row, 0].set_title(f"Patch {i}: P05-P95 {widths[i]:.2f} -> {widths[i] + changes[i]:.2f} mm")
    fig.suptitle('Identical sampled raw returns; fixed baseline patches and normals; no filtering')
    fig.tight_layout()
    fig.savefig(args.output / 'fixed_patch_comparison.png', dpi=150)
    plt.close(fig)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--stride', type=int, default=6)
    run(parser.parse_args())
