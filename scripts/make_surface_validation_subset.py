"""Deterministic real-data cutouts with a read-only 0.8 m support halo.

Core patches retain all original 120 mm neighbours. The halo exceeds the
0.234 m prediction reach plus the 0.36 m largest fitting radius. This is
a geometry ablation, not a replacement for complete raw-bag validation.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from compare_surface_reconstruction import read_ply

p=argparse.ArgumentParser()
p.add_argument('source',type=Path)
p.add_argument('patches',type=Path)
p.add_argument('output',type=Path)
p.add_argument('--count',type=int,default=32)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
data=read_ply(a.source)
xyz=np.column_stack([data[k] for k in ('x','y','z')]).astype(np.float64)
tree=cKDTree(xyz)
patches=json.loads(a.patches.read_text())
ids=np.random.default_rng(20261116).choice(len(patches),min(a.count,len(patches)),replace=False)
selected=[dict(patches[int(i)],original_patch_id=int(i)) for i in ids]
keep=np.zeros(len(data),dtype=bool)
for patch in selected:
    keep[tree.query_ball_point(patch['query'],.8)]=True
with a.source.open('rb') as f:
    header=[]
    while True:
        line=f.readline()
        if not line:raise ValueError('missing PLY header')
        if line.startswith(b'element vertex '):line=f'element vertex {int(keep.sum())}\n'.encode()
        header.append(line)
        if line.strip()==b'end_header':break
with (a.output/'input.ply').open('wb') as f:
    f.write(b''.join(header));data[keep].tofile(f)
(a.output/'patches.json').write_text(json.dumps(selected,indent=2))
(a.output/'selection.json').write_text(json.dumps(dict(source=str(a.source),points=int(keep.sum()),
    source_points=len(data),seed=20261116,halo_m=.8,patches=len(selected)),indent=2))
print(f'{len(data)} -> {int(keep.sum())} points, {len(selected)} fixed patches',flush=True)
