"""Verify a display-only rewrite and render identical-view comparisons."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from compare_surface_reconstruction import read_ply

root=Path(__file__).resolve().parents[1]
out=root/'_thickness_rgb_20261115/intensity_research_20261116'
records=[]
fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
palette=LinearSegmentedColormap.from_list('bgyr', ['#0000ff','#00ff00','#ffff00','#ff0000'])
for row,name in enumerate(('18','14')):
    folder=root/f'reconstruction_offline{name}_multiscale_20261116'
    if name=='14':
        original=read_ply(root/'_thickness_rgb_20261115/crossdata_20261116/guarded_intensity_fixed.ply')
        candidate=read_ply(root/'reconstruction_offline14_guarded_20261116/lidar_registered.ply')
    else:
        original=read_ply(folder/'lidar_registered.ply')
        candidate=read_ply(folder/'lidar_intensity_auto.ply')
    if len(original)!=len(candidate) or original.dtype!=candidate.dtype:
        raise ValueError('Point count/layout changed')
    for field in original.dtype.names:
        if field not in ('red','green','blue') and not np.array_equal(original[field],candidate[field],equal_nan=True):
            raise ValueError('Non-RGB field changed: '+field)
    ix=np.arange(0,len(original),max(1,len(original)//500000))
    p=np.column_stack([original[k][ix] for k in ('x','y','z')]).astype(float)
    p-=np.median(p,axis=0)
    yaw,pitch=np.deg2rad([-35,25])
    right=np.array([np.cos(yaw),-np.sin(yaw),0.])
    forward=np.array([np.sin(yaw),np.cos(yaw),0.])
    up=np.cos(pitch)*np.array([0.,0.,1.])-np.sin(pitch)*forward
    depth=np.sin(pitch)*np.array([0.,0.,1.])+np.cos(pitch)*forward
    view=np.column_stack((p@right,p@up,p@depth))
    lo,hi=np.percentile(view[:,:2],[.2,99.8],axis=0)
    scale=min(950/(hi[0]-lo[0]),600/(hi[1]-lo[1]))
    uv=((view[:,:2]-(lo+hi)/2)*scale+np.array([500,325])).astype(int)
    keep=(uv[:,0]>=1)&(uv[:,0]<999)&(uv[:,1]>=1)&(uv[:,1]<649)
    ids=np.flatnonzero(keep);ids=ids[np.argsort(view[ids,2])[::-1]]
    limits=json.loads((folder/'lidar_intensity_auto.ply.intensity.json').read_text())
    if name=='14':
        stats=json.loads((root/'reconstruction_offline14_guarded_20261116/stats.json').read_text())
        limits={'display_min':stats['intensity_display_min'],'display_max':stats['intensity_display_max']}
    record={'dataset':'offline'+name,'points':len(original),'geometry_and_intensity_exactly_preserved':True,
            'display_min':limits['display_min'],'display_max':limits['display_max']}
    for column,data in enumerate((original,candidate)):
        rgb=np.column_stack([data[k][ix] for k in ('red','green','blue')])
        image=np.full((650,1000,3),[22,28,36],dtype=np.uint8)
        for dx,dy in ((0,0),(0,1),(1,0)):
            image[649-uv[ids,1]-dy,uv[ids,0]+dx]=rgb[ids]
        label='Fixed 0..255' if column==0 else f"Global P02-P98: {limits['display_min']:.1f}..{limits['display_max']:.1f}"
        axes[row,column].imshow(image);axes[row,column].axis('off')
        axes[row,column].set_title(f'offline{name}: {label}')
        fraction=float(np.mean((rgb[:,2]>rgb[:,0])&(rgb[:,2]>rgb[:,1])))
        record['blue_dominant_fraction_before' if column==0 else 'blue_dominant_fraction_after']=fraction
    records.append(record)
    fig.colorbar(ScalarMappable(norm=Normalize(limits['display_min'],limits['display_max']),cmap=palette),
                 ax=axes[row,1],fraction=.028,pad=.02,label='Original intensity')
fig.suptitle('Same geometry, original measured intensity, same camera: display range only')
fig.savefig(out/'intensity_before_after.png',dpi=150);plt.close(fig)
(out/'color_verification.json').write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
