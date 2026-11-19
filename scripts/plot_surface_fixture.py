"""Draw exported C++ fixture results; explicitly identify synthetic geometry."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
folder = root / '_thickness_rgb_20261115'
with (folder / 'protrusion_fixture.csv').open() as f:
    rows = list(csv.DictReader(f))
wall = np.array([[float(r[k]) for k in ('x_before', 'y_before', 'z_before')] for r in rows if r['kind'] == 'wall']) * 1000
feature = np.array([[float(r[k]) for k in ('x_before', 'y_before', 'z_before')] for r in rows if r['kind'] == 'feature']) * 1000
result = np.array([[float(r[k]) for k in ('x_after', 'y_after', 'z_after')] for r in rows if r['kind'] == 'feature']) * 1000
plt.rcParams['font.family'] = ['Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
for ax, points, title in zip(axes, (feature, result), ('输入：人工生成的墙面＋细线', '当前候选输出：细线仍保留在墙前')):
    near = abs(wall[:, 1]) < 1
    ax.scatter(wall[near, 0], wall[near, 2], color='#5589af', s=23, label='墙面，z = 0 mm')
    ax.scatter(points[:, 0], points[:, 2], color='#d56d26', s=25, label='细线，已知 z = 30 mm')
    ax.annotate('', xy=(215, 30), xytext=(215, 0), arrowprops=dict(arrowstyle='<->', color='#333333', lw=1.3))
    ax.text(228, 15, '30 mm', va='center', fontsize=12)
    ax.set(xlim=(-360, 360), ylim=(-10, 55), xlabel='沿墙方向 x / mm', title=title)
    ax.grid(alpha=.2)
    ax.legend(loc='upper left', fontsize=10)
axes[0].set_ylabel('距墙面的距离 z / mm')
fig.suptitle('人工测试样例——不是 offline_18 的实测结构', fontsize=16, fontweight='bold')
error = np.max(np.abs(result[:, 2] - 30))
fig.text(.5, .025, f'31 个细线点；两图使用同一组点、同一坐标。当前输出最大高度变化 {error:.4f} mm。\n这个样例只验证能否保留已知凸起，不能证明真实扫描中的某个点是真实结构。', ha='center', fontsize=10, color='#444444')
fig.tight_layout(rect=(0, .09, 1, .92))
fig.savefig(folder / 'protrusion_fixture_comparison.png', dpi=160)
print(folder / 'protrusion_fixture_comparison.png')
