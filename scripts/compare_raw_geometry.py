"""Compare the same unfiltered returns in fixed physical patches.

No point removal, smoothing or palette enters these geometry measurements.
Patch centres, normals and selection bounds are frozen from the baseline.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DTYPE=np.dtype([('id','<u4'),('p','<f4',(3,)),('offset','<u4'),('range','<f4'),('flags','<u4')])

def align_observations(records):
    """Match a multiset, retaining repeated identical packet observations."""
    fields=('offset','flags','range')
    identity_type=np.dtype([(k,records[0].dtype[k]) for k in fields]+[('occurrence','<u4')])
    boundaries=[]
    for r in records:
        cuts=np.r_[0,np.flatnonzero(r['id'][1:]!=r['id'][:-1])+1,len(r)]
        boundaries.append({int(r['id'][lo]):(lo,hi) for lo,hi in zip(cuts[:-1],cuts[1:])})
    pairs=[[],[]]
    for frame,(lo,hi) in boundaries[0].items():
        if frame not in boundaries[1]:continue
        spans=[(lo,hi),boundaries[1][frame]]
        keys=[]
        for r,(start,end) in zip(records,spans):
            key=np.zeros(end-start,dtype=identity_type)
            for field in fields:key[field]=r[field][start:end]
            order=np.argsort(key,order=fields,kind='stable')
            changed=np.r_[True,key[order][1:]!=key[order][:-1]]
            run_start=np.maximum.accumulate(np.where(changed,np.arange(len(order)),0))
            key['occurrence'][order]=np.arange(len(order))-run_start
            keys.append(key)
        _,a,b=np.intersect1d(keys[0],keys[1],return_indices=True,assume_unique=True)
        order=np.argsort(a)
        pairs[0].append(a[order]+spans[0][0]);pairs[1].append(b[order]+spans[1][0])
    indices=[np.concatenate(group) for group in pairs]
    if len(indices[0])<max(map(len,records))*.999:
        raise ValueError(f'Too many unmatched returns for a fair comparison: {[len(r) for r in records]}, common={len(indices[0])}')
    return [r[i] for r,i in zip(records,indices)]

def compare(baseline,candidate,output):
    output.mkdir(parents=True,exist_ok=False)
    records=[np.memmap(p/'observations.bin',mode='r',dtype=DTYPE) for p in (baseline,candidate)]
    input_counts=[len(r) for r in records]
    identities=('id','offset','flags','range')
    if input_counts[0]!=input_counts[1] or any(not np.array_equal(records[0][k],records[1][k]) for k in identities):
        # A point crossing a range boundary is accounted for explicitly. Do
        # not compare different observations or hide losses in a new crop.
        records=align_observations(records)
    points=[np.array(r['p'],dtype=np.float64) for r in records]
    trees=[cKDTree(points[0])]
    print(f'Comparing {len(records[0]):,} identical observations',flush=True)
    ids=records[0]['id']
    rng=np.random.default_rng(20261115)
    patches=[]
    # Fixed queries selected independently of whether the candidate improves.
    for index in rng.choice(len(points[0]),min(2500,len(points[0])),replace=False):
        near=trees[0].query_ball_point(points[0][index],.32)
        if len(near)<300:continue
        q=points[0][near];center=q.mean(0);d=q-center
        vals,basis=np.linalg.eigh(d.T@d/len(q))
        if vals[1]<.003 or vals[0]>.07*vals[1] or vals[1]<.12*vals[2]:continue
        # Require repeated observations at a well-supported planar patch.
        unique,counts=np.unique(ids[near],return_counts=True)
        if np.count_nonzero(counts>=7)<12:continue
        patches.append((center,basis,np.asarray(near)))
        if len(patches)>=350:break
    print(f'Evaluating {len(patches)} fixed patches',flush=True)
    details=[];examples=[]
    for center,basis,indices in patches:
        # Identity selection prevents a correction from losing hard returns.
        both=[]
        for p in points:
            local=(p[indices]-center)@basis
            residual=local[:,0]
            means=[]
            for frame in np.unique(ids[indices]):
                group=residual[ids[indices]==frame]
                if len(group)>=7:means.append((int(frame),float(np.median(group)),float(np.std(group))))
            means=np.array(means)
            moving=means[:,0]>=100;static=means[:,0]<100
            m={
                'p05_p95_mm':float(np.ptp(np.percentile(residual,[5,95]))*1000),
                'within_frame_sigma_mm':float(np.median(means[:,2])*1000),
                'between_frame_width_mm':float(np.ptp(np.percentile(means[:,1],[5,95]))*1000),
                'center_mm':float(np.median(residual)*1000),
                'motion_frame_width_mm':float(np.ptp(np.percentile(means[moving,1],[5,95]))*1000) if moving.sum()>=7 else None,
                'static_frame_width_mm':float(np.ptp(np.percentile(means[static,1],[5,95]))*1000) if static.sum()>=7 else None}
            both.append((m,means,local))
        details.append({'center':center.tolist(),'normal':basis[:,0].tolist(),'points':len(indices),
                        'baseline':both[0][0],'candidate':both[1][0]})
        examples.append(both)
    result={'patches':len(patches),'returns':len(records[0]),'input_returns':input_counts,
            'unmatched_returns':[n-len(records[0]) for n in input_counts],'same_observation_identities':True,
            'baseline':str(baseline),'candidate':str(candidate)}
    for name in ('p05_p95_mm','within_frame_sigma_mm','between_frame_width_mm','motion_frame_width_mm','static_frame_width_mm'):
        a=np.array([[d[v][name] for v in ('baseline','candidate')] for d in details if d['baseline'][name] is not None and d['candidate'][name] is not None])
        result[name]={'patches':len(a),'median_before_after':np.median(a,axis=0).tolist(),
                      'improved_over_1mm':int(np.count_nonzero(a[:,1]<a[:,0]-1)),
                      'worsened_over_1mm':int(np.count_nonzero(a[:,1]>a[:,0]+1)),
                      'median_change_mm':float(np.median(a[:,1]-a[:,0]))}
    shifts=np.array([abs(d['candidate']['center_mm']-d['baseline']['center_mm']) for d in details])
    result['center_shift_mm_p50_p95_max']=np.percentile(shifts,[50,95,100]).tolist()
    (output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (output/'patches.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
    # Median change, a baseline-median patch, and worst degradation: all three
    # use precisely the same normal and individual raw-return identities.
    widths=np.array([[d[v]['p05_p95_mm'] for v in ('baseline','candidate')] for d in details])
    change=widths[:,1]-widths[:,0]
    choices=[int(np.argmin(abs(change-np.median(change)))),
             int(np.argmin(abs(widths[:,0]-np.median(widths[:,0])))),int(np.argmax(change))]
    fig,axes=plt.subplots(3,2,figsize=(13,11))
    for row,index in enumerate(choices):
        both=examples[index]
        for j,(label,color) in enumerate((('baseline','#2570ad'),('candidate','#e67e22'))):
            _,g,local=both[j]
            axes[row,0].plot(g[:,0],g[:,1]*1000,'.',ms=2,label=label,color=color,alpha=.7)
            # 2D section, 20 mm in the second tangent direction. Normal bound
            # is deliberately broad so double walls/tails remain visible.
            s=local[(abs(local[:,1])<.01)&(abs(local[:,0])<.15)]
            axes[row,1].scatter(s[:,2],s[:,0]*1000,s=1,color=color,label=label,alpha=.5,rasterized=True)
        axes[row,0].axvspan(0,99,color='green',alpha=.08)
        axes[row,0].set_xlabel('Scan index');axes[row,0].set_ylabel('Per-scan median residual / mm')
        axes[row,1].set_xlabel('Within-plane distance / m');axes[row,1].set_ylabel('Normal distance / mm')
        axes[row,1].set_ylim(-100,100)
        for ax in axes[row]:ax.grid(alpha=.2);ax.legend()
        axes[row,0].set_title(f"Patch {index}, thickness {widths[index,0]:.2f} -> {widths[index,1]:.2f} mm")
    fig.suptitle('Identical raw returns and fixed patches; no smoothing or filtering')
    fig.tight_layout();fig.savefig(output/'fixed_patch_comparison.png',dpi=150);plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('baseline',type=Path);parser.add_argument('candidate',type=Path);parser.add_argument('output',type=Path)
    a=parser.parse_args();compare(a.baseline,a.candidate,a.output)
