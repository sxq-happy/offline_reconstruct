"""Real exported geometry, fixed original centers/normals, no refitting."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_surface_reconstruction import read_ply


def run(a):
    patches = json.loads(a.patches.read_text())
    rows = json.loads(a.paired.read_text())
    valid = [i for i, r in enumerate(rows) if r['after_mm'] is not None]
    change = np.array([rows[i]['after_mm'] - rows[i]['before_mm'] for i in valid])
    selected = [valid[int(np.argmin(np.abs(change - np.median(change))))],
                valid[int(np.argmin(change))], valid[int(np.argmax(change))]]
    fig, axes = plt.subplots(3, 2, figsize=(11, 9))
    for column, (path, label, color) in enumerate(((a.baseline, 'Before', '#3275a8'),
                                                 (a.candidate, 'Final export', '#df8030'))):
        data = read_ply(path)
        xyz = np.column_stack([data[k] for k in ('x', 'y', 'z')]).astype(np.float64)
        tree = cKDTree(xyz)
        for row, index in enumerate(selected):
            patch = patches[index]
            normal, center = np.array(patch['normal']), np.array(patch['center'])
            tangent = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
            tangent /= np.linalg.norm(tangent)
            other = np.cross(normal, tangent)
            ids = tree.query_ball_point(patch['query'], .12)
            d = xyz[ids] - center
            keep = np.abs(d @ other) < .03
            width = rows[index]['before_mm' if column == 0 else 'after_mm']
            axes[row, column].scatter((d @ tangent)[keep] * 1000, (d @ normal)[keep] * 1000,
                                      s=3, alpha=.5, color=color, rasterized=True)
            axes[row, column].set(xlim=(-130, 130), ylim=(-80, 80), xlabel='Tangent / mm',
                                  ylabel='Normal residual / mm',
                                  title=f'{label}, patch {index}: {width:.1f} mm')
            axes[row, column].grid(alpha=.2)
        del xyz, tree
    fig.suptitle('Fixed original regions: median improvement, greatest improvement, greatest worsening\n'
                 'Same centers and normals; width is P05-P95 over the full 120 mm neighborhood')
    fig.tight_layout()
    fig.savefig(a.output, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('baseline', 'candidate', 'patches', 'paired', 'output'):
        p.add_argument(name, type=Path)
    run(p.parse_args())
