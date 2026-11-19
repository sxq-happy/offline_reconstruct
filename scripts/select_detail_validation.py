"""Select fixed complex neighbourhoods independently of any candidate.

These are shape-complex regions, not semantic object detections or GT.
The complete 0.8 m halos are retained for the production support radii.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from compare_surface_reconstruction import read_ply

p=argparse.ArgumentParser()
p.add_argument('source',type=Path)
p.add_argument('output',type=Path)
p.add_argument('--count',type=int,default=8)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
data=read_ply(a.source)
xyz=np.column_stack([data[k] for k in ('x','y','z')]).astype(np.float64)
tree=cKDTree(xyz)
rng=np.random.default_rng(20261116)
queries=rng.choice(len(xyz),min(2400,len(xyz)),replace=False)
candidates=[]
for index in queries:
    ids=tree.query_ball_point(xyz[index],.12)
    if len(ids)<80:continue
    sample=xyz[ids[::max(1,len(ids)//400)]]
    d=sample-sample.mean(0)
    values,vectors=np.linalg.eigh(d.T@d/len(d))
    ratio=values[0]/max(1e-12,values[1])
    if not .12<ratio<.85 or values[1]<.00015:continue
    small=tree.query_ball_point(xyz[index],.035)
    if len(small)<16:continue
    q=xyz[small]-xyz[small].mean(0)
    local=np.linalg.eigvalsh(q.T@q/len(q))
    if local[1]<.000015:continue
    candidates.append((ratio,int(index),values.tolist(),vectors[:,0].tolist()))
selected=[]
for ratio,index,values,normal in sorted(candidates,reverse=True):
    if any(np.linalg.norm(xyz[index]-np.array(p['query']))<.65 for p in selected):continue
    selected.append(dict(query=xyz[index].tolist(),center=xyz[index].tolist(),normal=normal,
                         complexity_ratio=ratio,eigenvalues=values))
    if len(selected)==a.count:break
if not selected:raise ValueError('No supported complex regions')
keep=np.zeros(len(data),dtype=bool)
for patch in selected:keep[tree.query_ball_point(patch['query'],.8)]=True
with a.source.open('rb') as f:
    header=[]
    while True:
        line=f.readline()
        if not line:raise ValueError('incomplete header')
        if line.startswith(b'element vertex '):line=f'element vertex {int(keep.sum())}\n'.encode()
        header.append(line)
        if line.strip()==b'end_header':break
with (a.output/'input.ply').open('wb') as f:
    f.write(b''.join(header));data[keep].tofile(f)
(a.output/'patches.json').write_text(json.dumps(selected,indent=2))
(a.output/'selection.json').write_text(json.dumps(dict(source=str(a.source),source_points=len(data),
    points=int(keep.sum()),selected_regions=len(selected),halo_m=.8,
    limitation='Complex geometry regions, not semantic object labels or ground truth.'),indent=2))
print(f'{len(data)} -> {int(keep.sum())} vertices, {len(selected)} fixed complex regions',flush=True)
