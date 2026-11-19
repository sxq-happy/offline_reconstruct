"""Read-only PLY colour/geometry audit; preserves the full input files."""
from pathlib import Path
import json, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'_commercial_compare_20261115'
OUT.mkdir(exist_ok=True)
TYPES={'float':'<f4','float32':'<f4','double':'<f8','float64':'<f8','uchar':'u1','uint8':'u1',
       'int':'<i4','uint':'<u4','short':'<i2','ushort':'<u2','char':'i1'}
def load(path):
    fields=[];vertex=False;count=0
    with path.open('rb') as f:
        while True:
            line=f.readline().decode('ascii').strip();s=line.split()
            if s[:1]==['format'] and s[1]!='binary_little_endian':raise ValueError(line)
            if s[:1]==['element']:
                vertex=s[1]=='vertex'
                if vertex:count=int(s[2])
            if s[:1]==['property'] and vertex:fields.append((s[2],TYPES[s[1]]))
            if line=='end_header':break
        offset=f.tell()
    dtype=np.dtype(fields);assert path.stat().st_size==offset+dtype.itemsize*count
    return np.memmap(path,dtype=dtype,mode='r',offset=offset,shape=(count,))
def xyz(p):return np.column_stack([p[k] for k in ('x','y','z')]).astype(np.float64)
def colors(p):return np.column_stack([p[k] for k in ('red','green','blue')])
def quantile(p):return dict(zip(('p05','p25','median','p75','p95'),np.quantile(p,[.05,.25,.5,.75,.95]).tolist()))
def render(points,rgb,axes,slab,title,path):
    fig,ax=plt.subplots(figsize=(11,8),dpi=130)
    keep=np.isfinite(points).all(axis=1)
    if slab:
        axis,coordinate,half=slab;keep&=np.abs(points[:,axis]-coordinate)<half
    ids=np.flatnonzero(keep)
    if len(ids)>700000:ids=ids[::int(np.ceil(len(ids)/700000))]
    if len(ids):
        ax.scatter(points[ids,axes[0]],points[ids,axes[1]],s=.15,c=rgb[ids]/255.,rasterized=True,linewidths=0)
        lo,hi=np.quantile(points[ids][:,axes],[.002,.998],axis=0);pad=(hi-lo)*.025
        ax.set_xlim(lo[0]-pad[0],hi[0]+pad[0]);ax.set_ylim(lo[1]-pad[1],hi[1]+pad[1])
    ax.set_aspect('equal');ax.set_facecolor('#18212a');ax.set_title(title);ax.set_xlabel('XYZ'[axes[0]]+' (m)');ax.set_ylabel('XYZ'[axes[1]]+' (m)')
    fig.tight_layout();fig.savefig(path);plt.close(fig)
def audit(name,path):
    start=time.time();p=load(path);step=max(1,len(p)//250000);s=p[::step];a=xyz(s);rgb=colors(s)
    good=np.isfinite(a).all(axis=1);a=a[good];rgb=rgb[good]
    col,cnt=np.unique(rgb,axis=0,return_counts=True);order=np.argsort(cnt)[-12:][::-1]
    result={'path':str(path),'count':len(p),'sample_count':len(a),'bbox_m':np.ptp(a,axis=0).tolist(),
        'xyz_quantiles':np.quantile(a,[.01,.5,.99],axis=0).tolist(),'sample_unique_colors':len(col),
        'top_colors':[{'rgb':c.tolist(),'fraction':float(n/len(a))} for c,n in zip(col[order],cnt[order])]}
    if 'scalar_Intensity' in s.dtype.names:
        intensity=s['scalar_Intensity'][good];result['intensity_quantiles']=np.quantile(intensity,[0,.01,.1,.5,.9,.99,1]).tolist()
        result['intensity_rgb_rank_correlation']=spearmanr(intensity,rgb).statistic[0,1:].tolist()
        result['z_rgb_rank_correlation']=spearmanr(a[:,2],rgb).statistic[0,1:].tolist()
        unique=np.unique(intensity);result['intensity_to_rgb']=[]
        for v in unique[::max(1,len(unique)//32)]:
            c=rgb[intensity==v];result['intensity_to_rgb'].append({'intensity':float(v),'median_rgb':np.median(c,axis=0).tolist(),'count':len(c),'spread':np.ptp(c,axis=0).tolist()})
        table=[]
        for v in unique:
            c=rgb[intensity==v]
            table.append([float(v),*np.median(c,axis=0).tolist(),len(c),float(np.max(np.ptp(c,axis=0)))])
        np.savetxt(OUT/'reference_intensity_rgb.csv',table,delimiter=',',header='intensity,r,g,b,count,max_spread',comments='')
        hist=plt.figure(figsize=(12,4));ax=hist.subplots(1,2)
        ids=np.arange(0,len(a),max(1,len(a)//12000))
        for k,label in enumerate('RGB'):ax[0].scatter(intensity[ids],rgb[ids,k],s=1,label=label)
        ax[0].legend();ax[0].set_xlabel('Stored intensity');ax[0].set_ylabel('Colour channel')
        ax[1].scatter(a[ids,2],rgb[ids,1],s=1);ax[1].set_xlabel('Z (m)');ax[1].set_ylabel('Green')
        hist.tight_layout();hist.savefig(OUT/'reference_color_logic.png',dpi=130);plt.close(hist)
    # Use complete XYZ for nearest neighbours; subsampling only queries avoids
    # incorrectly reporting sample spacing as original point spacing.
    full=xyz(p);finite=np.isfinite(full).all(axis=1);full=full[finite];tree=cKDTree(full)
    rng=np.random.default_rng(20261115);ids=rng.choice(len(full),min(60000,len(full)),replace=False)
    distances,neighbours=tree.query(full[ids],k=2,workers=2);result['nearest_neighbor_mm']=quantile(distances[:,1]*1000)
    # Fixed physical-radius local geometry, not fixed K across different densities.
    queries=full[ids[:6000]];groups=tree.query_ball_point(queries,.12,workers=2)
    widths=[];sigmas=[];planarity=[];localcounts=[];examples=[]
    for i,group in enumerate(groups):
        if len(group)<25:continue
        cloud=full[group]
        if len(cloud)>500:cloud=cloud[rng.choice(len(cloud),500,replace=False)]
        mean=cloud.mean(axis=0);d=cloud-mean;val,vec=np.linalg.eigh(d.T@d/len(cloud))
        if val[1]<.00008 or val[0]>.12*val[1] or val[1]<.08*val[2]:continue
        r=d@vec[:,0];width=(np.quantile(r,.95)-np.quantile(r,.05))*1000
        widths.append(width);sigmas.append(np.sqrt(val[0])*1000);localcounts.append(len(group));planarity.append(val[0]/val[1])
        if len(examples)<12 and 4<width<100:examples.append({'center':mean.tolist(),'normal':vec[:,0].tolist(),'width_mm':float(width),'count':len(group)})
    result['planar_patch_count']=len(widths);result['local_planar_p05_p95_width_mm']=quantile(widths) if widths else None
    result['local_planar_rms_mm']=quantile(sigmas) if widths else None;result['patch_support']=quantile(localcounts) if widths else None
    result['examples']=examples
    # Bound display only; all geometry statistics above use full input XYZ.
    ids=rng.choice(len(p),min(900000,len(p)),replace=False);display=xyz(p[ids]);c=colors(p[ids])
    render(display,c,(0,1),None,name+' XY',OUT/(name+'_top.png'))
    render(display,c,(0,2),None,name+' XZ',OUT/(name+'_side.png'))
    z=float(np.quantile(display[:,2],.5));render(full,colors(p)[finite],(0,1),(2,z,.025),name+f' horizontal slice Z={z:.2f}, 50 mm',OUT/(name+'_slice.png'))
    result['elapsed_s']=time.time()-start
    (OUT/(name+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)
    return result
if __name__=='__main__':
    results={}
    for name,path in [('commercial',ROOT/'2000.ply'),('offline17',ROOT/'reconstruction_new2/lidar_registered.ply')]:
        print('Auditing '+str(path),flush=True);results[name]=audit(name,path)
    results['limits']='Different scenes, unaligned captures: density and local thickness distributions are descriptive, not an absolute accuracy comparison. No point additions or geometry modifications.'
    (OUT/'comparison.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
