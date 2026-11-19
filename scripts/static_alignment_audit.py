"""Diagnostic rigid-scan alignment to held-out startup static surfaces.

All raw returns are preserved. This is an offline diagnostic, not a production
mapper: static geometry cannot cover an unrestricted moving capture.
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from compare_raw_geometry import DTYPE


def reference_surfaces(points, cell_size=.35):
    keys=np.floor(points/cell_size).astype(np.int64)
    unique,groups=np.unique(keys,axis=0,return_inverse=True)
    order=np.argsort(groups,kind='stable')
    cuts=np.r_[0,np.flatnonzero(np.diff(groups[order]))+1,len(order)]
    centers=[];normals=[];radii=[];heldout=[]
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        q=points[order[lo:hi]]
        if len(q)<40:continue
        center=np.mean(q,axis=0);d=q-center
        values,basis=np.linalg.eigh(d.T@d/len(q))
        if values[1]<.0007 or values[0]>.04*values[1] or values[0]>.015**2 or values[1]<.10*values[2]:continue
        normal=basis[:,0]
        key=unique[groups[order[lo]]]
        # Whole physical cells withheld from fitting in every scan.
        hold=(int(key[0])*73856093 ^ int(key[1])*19349663 ^ int(key[2])*83492791)%5
        centers.append(center);normals.append(normal)
        radii.append(min(.35,2.5*np.sqrt(values[2])+.035));heldout.append(hold)
    return np.array(centers),np.array(normals),np.array(radii),np.array(heldout)


def associations(points, centers, normals, radii, tree):
    distances,indices=tree.query(points,k=min(8,len(centers)))
    d=points[:,None,:]-centers[indices]
    residual=np.einsum('nki,nki->nk',d,normals[indices])
    tangent2=np.sum(d*d,axis=2)-residual**2
    valid=(np.abs(residual)<.10)&(tangent2<radii[indices]**2)&(distances<.5)
    # Physical proximity matters as well as normal distance: selecting only
    # the smallest normal residual can switch to the wrong neighbouring face.
    score=np.where(valid,residual**2+.05*tangent2,np.inf)
    selected=np.argmin(score,axis=1)
    row=np.arange(len(points));plane=indices[row,selected]
    return plane,np.isfinite(score[row,selected])


def run(a):
    a.output.mkdir(parents=True,exist_ok=False)
    raw=np.memmap(a.input/'observations.bin',mode='r',dtype=DTYPE)
    poses=np.genfromtxt(a.input/'poses.csv',delimiter=',',names=True)
    locked=poses['id'][poses['locked']==1].astype(int)
    static=np.isin(raw['id'],locked)
    # Spatial cells retain abundant returns from the entire static window.
    static_points=np.array(raw['p'][static][::3],dtype=np.float64)
    c,n,r,hold=reference_surfaces(static_points)
    tree=cKDTree(c)
    print(f'Reference planes: {len(c)}, validation: {(hold==0).sum()}, test: {(hold==1).sum()}',flush=True)
    if len(c)<40 or (hold==0).sum()<10 or (hold==1).sum()<10:raise ValueError('Insufficient independent static reference surfaces')
    poses_by_id={int(p['id']):p for p in poses}
    cuts=np.r_[0,np.flatnonzero(raw['id'][1:]!=raw['id'][:-1])+1,len(raw)]
    reports=[];corrections={}
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        frame=int(raw['id'][lo])
        if frame in locked:continue
        p=np.array(raw['p'][lo:hi:3],dtype=np.float64)
        origin=np.array([poses_by_id[frame][f't{k}'] for k in 'xyz'])
        plane,valid=associations(p,c,n,r,tree)
        indices=np.flatnonzero(valid)
        if len(indices)<200:continue
        # Freeze associations before correction. Validation cannot silently
        # lose observations when a proposed correction makes them worse.
        target=c[plane[indices]];normal=n[plane[indices]]
        q=p[indices];split=hold[plane[indices]]
        train=split>=2;validation=split==0;test=split==1
        if train.sum()<150 or validation.sum()<50 or test.sum()<50:continue
        rot=np.eye(3);translation=np.zeros(3)
        for iteration in range(7):
            v=(q-origin)@rot.T
            residual=np.einsum('ij,ij->i',normal,v+origin+translation-target)
            j=np.column_stack([np.cross(v,normal),normal])
            jt=j[train];rt=residual[train]
            weight=np.minimum(1,.015/np.maximum(np.abs(rt),1e-9))
            # Millimetre residual units. Mild physically bounded priors on
            # the total correction prevent unconstrained single-wall sliding.
            prior=np.diag([1/.02**2]*3+[1/.08**2]*3)
            total=np.r_[Rotation.from_matrix(rot).as_rotvec(),translation]
            information=jt.T@(weight[:,None]*jt)/.012**2
            step=np.linalg.solve(information+prior,-jt.T@(weight*rt)/.012**2-prior@total)
            rot=Rotation.from_rotvec(step[:3]).as_matrix()@rot
            translation+=step[3:]
            if np.linalg.norm(step)<1e-6:break
        before=np.einsum('ij,ij->i',normal,q-target)
        after=np.einsum('ij,ij->i',normal,(q-origin)@rot.T+origin+translation-target)
        eigen=np.linalg.eigvalsh(information)
        bounded=np.linalg.norm(translation)<.12 and Rotation.from_matrix(rot).magnitude()<.035
        good=bounded and np.mean(after[validation]**2)<np.mean(before[validation]**2)*.98
        reports.append({'frame':frame,'n_train':int(train.sum()),'n_heldout':int(test.sum()),
                        'before_mm':float(np.sqrt(np.mean(before[test]**2))*1000),
                        'after_mm':float(np.sqrt(np.mean(after[test]**2))*1000),
                        'translation_mm':(translation*1000).tolist(),
                        'rotation_deg':np.degrees(Rotation.from_matrix(rot).as_rotvec()).tolist(),
                        'observability_min_max':eigen[[0,-1]].tolist(),'accepted':bool(good)})
        if good:corrections[frame]=(origin,rot,translation)
        if frame%50==0:print(f'Scan {frame}: withheld {reports[-1]["before_mm"]:.2f} -> {reports[-1]["after_mm"]:.2f} mm, accepted={good}',flush=True)
    output=np.memmap(a.output/'observations.bin',mode='w+',dtype=DTYPE,shape=raw.shape)
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        output[lo:hi]=raw[lo:hi]
        frame=int(raw['id'][lo])
        if frame in corrections:
            origin,rot,t=corrections[frame]
            output['p'][lo:hi]=(np.array(raw['p'][lo:hi],dtype=np.float64)-origin)@rot.T+origin+t
    output.flush()
    # Export corrected poses consistently with the unchanged scan-local data.
    with (a.input/'poses.csv').open(newline='') as source:
        reader=csv.DictReader(source);columns=reader.fieldnames;updated=list(reader)
    for row in updated:
        frame=int(row['id'])
        if frame not in corrections:continue
        origin,rot,t=corrections[frame]
        q0=np.array([float(row[k]) for k in ('qx','qy','qz','qw')])
        q1=(Rotation.from_matrix(rot)*Rotation.from_quat(q0)).as_quat()
        for k,v in zip(('qx','qy','qz','qw'),q1):row[k]=v
        for k,v in zip(('tx','ty','tz'),origin+t):row[k]=v
    with (a.output/'poses.csv').open('w',newline='') as destination:
        writer=csv.DictWriter(destination,fieldnames=columns);writer.writeheader();writer.writerows(updated)
    total_before=sum(x['before_mm']**2*x['n_heldout'] for x in reports)
    total_after=sum((x['after_mm'] if x['accepted'] else x['before_mm'])**2*x['n_heldout'] for x in reports)
    count=sum(x['n_heldout'] for x in reports)
    summary={'diagnostic_only':True,'reference_planes':len(c),'validation_planes':int((hold==0).sum()),'test_planes':int((hold==1).sum()),
             'raw_returns':len(raw),'aligned_frames':len(corrections),'evaluated_frames':len(reports),
             'withheld_rms_before_after_mm':[float(np.sqrt(total_before/count)),float(np.sqrt(total_after/count))],
             'frames':reports}
    (a.output/'report.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='frames'},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('input',type=Path);parser.add_argument('output',type=Path)
    run(parser.parse_args())
