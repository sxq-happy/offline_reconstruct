"""Fixed input memberships/normals; inspect small-scale surfaces and cutouts.

Complex whole-object spread is not surface thickness. Only input-selected,
locally supported sheets enter the residual-width statistic. No GT claims.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_surface_reconstruction import read_ply

p=argparse.ArgumentParser()
p.add_argument('folder',type=Path)
a=p.parse_args()
data=read_ply(a.folder/'input.ply')
xyz=np.column_stack([data[k] for k in ('x','y','z')]).astype(np.float64)
control=np.memmap(a.folder/'control/aligned_xyz.bin',dtype='<f4',mode='r').reshape(-1,3)
candidate=np.memmap(a.folder/'candidate/aligned_xyz.bin',dtype='<f4',mode='r').reshape(-1,3)
assert len(xyz)==len(control)==len(candidate)
for name,q in [('control',control),('candidate',candidate)]:
    assert np.isfinite(q).all()
    out=read_ply(a.folder/name/'surface_registered.ply')
    for key in ('red','green','blue','scalar_Intensity'):
        assert np.array_equal(data[key],out[key],equal_nan=True),key
tree=cKDTree(xyz)
patches=json.loads((a.folder/'patches.json').read_text())
rng=np.random.default_rng(20261116)
rows=[]
fig,axes=plt.subplots(len(patches),3,figsize=(12,len(patches)*2.7),squeeze=False,layout='constrained')
for region,patch in enumerate(patches):
    center=np.array(patch['query'])
    ids=np.array(tree.query_ball_point(center,.20))
    d=xyz[ids]-center
    _,axes3=np.linalg.eigh(d.T@d/len(d))
    # Show both broad tangent directions against the smallest PCA direction.
    for column,(label,q) in enumerate((('Input',xyz),('Control',control),('Small-scale candidate',candidate))):
        local=(q[ids]-center)@axes3
        axes[region,column].scatter(local[:,2]*1000,local[:,0]*1000,s=.6,alpha=.4,rasterized=True)
        axes[region,column].set(title=f'{label}, region {region}',xlim=(-200,200),ylim=(-200,200),aspect='equal')
        axes[region,column].grid(alpha=.2)
    for index in rng.choice(ids,min(180,len(ids)),replace=False):
        for radius in (.025,.04):
            group=tree.query_ball_point(xyz[index],radius)
            if len(group)<24:continue
            cloud=xyz[group];mean=cloud.mean(0);offset=cloud-mean
            values,vectors=np.linalg.eigh(offset.T@offset/len(offset))
            if values[1]<radius*radius*.025 or values[1]<.12*values[2] or values[0]>.12*values[1]:continue
            n=vectors[:,0]
            widths=[]
            for q in (xyz,control,candidate):
                residual=(q[group]-mean)@n
                widths.append(float(np.ptp(np.percentile(residual,[5,95]))*1000))
            rows.append(dict(region=region,radius_m=radius,count=len(group),
                             input_mm=widths[0],control_mm=widths[1],candidate_mm=widths[2]))
            break
fig.suptitle('Complex real regions: identical input vertices, view and scale; no object ground truth')
fig.savefig(a.folder/'detail_regions.png',dpi=150);plt.close(fig)
values=np.array([[r[k] for k in ('input_mm','control_mm','candidate_mm')] for r in rows])
report=dict(points=len(xyz),fixed_local_patches=len(rows),no_vertices_deleted=True,
            non_geometry_attributes_identical=True,
            local_width_mm={name:dict(zip(('median','p75','p95'),np.percentile(values[:,i],[50,75,95]).tolist()))
                            for i,name in enumerate(('input','control','candidate'))},
            candidate_vs_control_improved_05mm=int(np.sum(values[:,2]<values[:,1]-.5)),
            candidate_vs_control_worsened_05mm=int(np.sum(values[:,2]>values[:,1]+.5)),
            limitation='Fixed input local PCA residual widths, not absolute dimensional accuracy or semantic object proof.')
(a.folder/'detail_audit.json').write_text(json.dumps(dict(summary=report,patches=rows),indent=2))
print(json.dumps(report,indent=2),flush=True)
