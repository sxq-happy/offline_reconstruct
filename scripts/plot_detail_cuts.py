"""Fixed input thin cuts; all validation patches retained in the audit JSON."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_surface_reconstruction import read_ply
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args()
d=read_ply(a.folder/'input.ply');x=np.column_stack([d[k] for k in ('x','y','z')]).astype(float)
y=np.memmap(a.folder/'control/aligned_xyz.bin',dtype='<f4',mode='r').reshape(-1,3)
z=np.memmap(a.folder/'candidate/aligned_xyz.bin',dtype='<f4',mode='r').reshape(-1,3)
tree=cKDTree(x);rng=np.random.default_rng(20261116);rows=[]
for region,patch in enumerate(json.loads((a.folder/'patches.json').read_text())):
    ids=np.array(tree.query_ball_point(patch['query'],.20))
    for index in rng.choice(ids,min(180,len(ids)),replace=False):
        for radius in (.025,.04):
            group=tree.query_ball_point(x[index],radius)
            if len(group)<24:continue
            cloud=x[group];mean=cloud.mean(0);off=cloud-mean
            v,b=np.linalg.eigh(off.T@off/len(off))
            if v[1]<radius*radius*.025 or v[1]<.12*v[2] or v[0]>.12*v[1]:continue
            widths=[float(np.ptp(np.percentile((q[group]-mean)@b[:,0],[5,95]))*1000) for q in (x,y,z)]
            rows.append(dict(index=int(index),radius=radius,mean=mean,basis=b,widths=widths,region=region));break
# Show spread rather than just best examples: 25/50/75th improvement and worst.
order=sorted(range(len(rows)),key=lambda i:rows[i]['widths'][1]-rows[i]['widths'][2])
chosen=[order[int((len(order)-1)*p)] for p in (.25,.5,.75,0)]
fig,axes=plt.subplots(4,3,figsize=(12,10),layout='constrained');meta=[]
for r,k in enumerate(chosen):
    patch=rows[k];mean=patch['mean'];b=patch['basis'];radius=patch['radius']
    ids=np.array(tree.query_ball_point(mean,radius*1.4));local=(x[ids]-mean)@b
    # Fixed 10 mm slab (same input membership in every column).
    ids=ids[np.abs(local[:,1])<.005]
    meta.append(dict(selection=['25th','median','75th','worst'][r],region=patch['region'],input_index=patch['index'],widths_mm=patch['widths'],slab_points=len(ids)))
    for c,(label,q) in enumerate((('Input',x),('Previous guarded',y),('Small-scale',z))):
        v=(q[ids]-mean)@b*1000
        axes[r,c].scatter(v[:,2],v[:,0],s=10,alpha=.7)
        axes[r,c].set(xlim=(-radius*1400,radius*1400),ylim=(-30,30),title=f'{label}: local width {patch["widths"][c]:.2f} mm')
        axes[r,c].grid(alpha=.25);axes[r,c].set_xlabel('Tangent (mm)');axes[r,c].set_ylabel('Normal (mm)')
fig.suptitle('Real data: fixed 10 mm cuts; widths use full original local patches\nRows: 25/50/75th improvement and worst regression; no dimensional ground truth')
fig.savefig(a.folder/'thin_cuts.png',dpi=150)
(a.folder/'thin_cuts.json').write_text(json.dumps(meta,indent=2))
print(meta)
