"""Experimental trajectory correction against startup macro-surfaces.

Reference geometry uses only the validated stationary interval. Nearby planar
patches are connected only if both their normals and offsets agree. The fit
never projects individual output points onto planes. All observations and
identities are retained. Spatial training/validation/test regions are fixed
before optimization; only validation selects the correction.
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy import sparse
from scipy.sparse.linalg import spsolve
from static_alignment_audit import reference_surfaces
from compare_raw_geometry import DTYPE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def macro_surfaces(points):
    centers,normals,radii,_=reference_surfaces(points)
    tree=cKDTree(centers)
    parent=np.arange(len(centers))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,j in sorted(tree.query_pairs(.65)):
        d=centers[i]-centers[j]
        if abs(normals[i]@normals[j])<np.cos(np.deg2rad(3)):continue
        if max(abs(d@normals[i]),abs(d@normals[j]))>.012:continue
        a,b=root(i),root(j)
        if a!=b:parent[b]=a
    groups={}
    for i in range(len(centers)):groups.setdefault(root(i),[]).append(i)
    point_tree=cKDTree(points)
    models=[];patches=[];mapping=[]
    for group in groups.values():
        if len(group)<8:continue
        local=centers[group];center=np.mean(local,axis=0)
        _,basis=np.linalg.eigh((local-center).T@(local-center))
        # A large strip cannot constrain its plane tilt reliably.
        extent=np.ptp((local-center)@basis[:,1:],axis=0)
        if min(extent)<.45 or np.prod(extent)<.6:continue
        indices=np.unique(np.concatenate(point_tree.query_ball_point(local,.24)))
        q=points[indices]
        normal=normals[group[0]].copy()
        for _ in range(5):
            e=(q-center)@normal
            keep=abs(e)<.015
            if keep.sum()<500:break
            t=q[keep];center=t.mean(0)
            _,axes=np.linalg.eigh((t-center).T@(t-center)/len(t))
            normal=axes[:,0]
        if keep.sum()<500:continue
        error=(q[keep]-center)@normal
        if np.std(error)>.008:continue
        m=len(models);models.append((center,normal,len(group),float(np.std(error))))
        patches.extend(local);mapping.extend([m]*len(group))
    if len(models)<3:raise ValueError(f'Only {len(models)} trustworthy macro-surfaces')
    return np.asarray(patches),np.asarray(mapping),models


def associate(points,patches,mapping,models):
    distances,nearest=cKDTree(patches).query(points,k=min(8,len(patches)))
    model=mapping[nearest]
    c=np.array([x[0] for x in models]);n=np.array([x[1] for x in models])
    e=np.einsum('nki,nki->nk',points[:,None,:]-c[model],n[model])
    score=np.where((abs(e)<.10)&(distances<.30),e*e+.03*distances*distances,np.inf)
    best=score.argmin(1);row=np.arange(len(points))
    chosen=model[row,best];valid=np.isfinite(score[row,best])
    return chosen,valid


def fit_trajectory(j,residual,point_frame,phase,split,frames,mode):
    # Smooth corrections at 0.5 s knots. The static boundary is an exact zero
    # anchor. Each point's own offset interpolates the continuous-time mode.
    first=100;last=int(max(frames));knots=np.arange(first-1,last+6,5)
    times=point_frame.astype(float)+(phase if mode=='continuous' else 1)-1
    left=np.clip(np.searchsorted(knots,times,side='right')-1,0,len(knots)-2)
    alpha=np.clip((times-knots[left])/5,0,1)
    count=len(residual);row=np.repeat(np.arange(count),6)
    cols=(left[:,None]*6+np.arange(6)).ravel()
    a=sparse.coo_matrix(((j*(1-alpha[:,None])).ravel(),(row,cols)),shape=(count,len(knots)*6)).tocsr()
    cols=((left[:,None]+1)*6+np.arange(6)).ravel()
    a+=sparse.coo_matrix(((j*alpha[:,None]).ravel(),(row,cols)),shape=a.shape).tocsr()
    train=split>=2
    # Weak absolute priors, a second difference in the correction only, and
    # an exact startup anchor. Measured rapid motion is not smoothed away.
    sigmas=np.tile([.02]*3+[.08]*3,len(knots))
    prior=sparse.diags(1/sigmas**2,format='csr')
    smooth=sparse.kron(sparse.diags([np.ones(len(knots)-2),-2*np.ones(len(knots)-2),np.ones(len(knots)-2)],[0,1,2],shape=(len(knots)-2,len(knots))),sparse.diags([1/.008]*3+[1/.03]*3),format='csr')
    prior+=smooth.T@smooth
    anchor=sparse.coo_matrix((np.full(6,1e16),(np.arange(6),np.arange(6))),shape=prior.shape).tocsr()
    prior+=anchor
    delta=np.zeros(a.shape[1]);at=a[train]
    for _ in range(7):
        e=residual+ a@delta
        w=np.minimum(1,.012/np.maximum(abs(e[train]),1e-10))/.012**2
        delta=spsolve(at.T@at.multiply(w[:,None])+prior,-at.T@(w*residual[train]))
    return knots,delta.reshape(-1,6),a@delta


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    raw=np.memmap(args.input/'observations.bin',dtype=DTYPE,mode='r')
    with (args.input/'poses.csv').open(newline='') as stream:
        reader=csv.DictReader(stream);columns=reader.fieldnames;poses=list(reader)
    byid={int(x['id']):x for x in poses};locked={int(x['id']) for x in poses if x['locked']=='1'}
    static=np.isin(raw['id'],list(locked))
    points=np.array(raw['p'][static][::3],dtype=np.float64)
    patches,mapping,models=macro_surfaces(points)
    print(f'Macro-surfaces={len(models)}, supporting patches={len(patches)}',flush=True)
    # Repeated static returns are never fitted as movable observations.
    ix=np.flatnonzero(~static)[::4]
    p=np.array(raw['p'][ix],dtype=float)
    model,valid=associate(p,patches,mapping,models)
    ix=ix[valid];p=p[valid];model=model[valid]
    frame=raw['id'][ix].astype(int)
    origin=np.array([[float(byid[int(f)]['t'+k]) for k in 'xyz'] for f in frame])
    c=np.array([x[0] for x in models]);n=np.array([x[1] for x in models]);normal=n[model]
    residual=np.einsum('ij,ij->i',p-c[model],normal)
    j=np.column_stack([np.cross(p-origin,normal),normal])
    key=np.floor(p/.5).astype(np.int64)
    split=np.mod(key[:,0]*73856093 ^ key[:,1]*19349663 ^ key[:,2]*83492791,5)
    phase=raw['offset'][ix].astype(float)/1e8
    if min((split==s).sum() for s in range(5))<1000:raise ValueError('Insufficient disjoint spatial support')
    trials=[];best=None;bestval=float(np.mean(residual[split==0]**2))
    for mode in ('rigid','continuous'):
        knots,correction,fitted=fit_trajectory(j,residual,frame,phase,split,np.unique(frame),mode)
        for scale in (1,.5,.25):
            d=correction*scale
            bounded=np.max(np.linalg.norm(d[:,:3],axis=1))<.035 and np.max(np.linalg.norm(d[:,3:],axis=1))<.12
            after=residual+fitted*scale
            scores={name:float(np.sqrt(np.mean(after[mask]**2))*1000) for name,mask in [('train',split>=2),('validation',split==0),('test',split==1)]}
            row={'mode':mode,'scale':scale,'bounded':bool(bounded),'rms_after_mm':scores}
            trials.append(row);print(json.dumps(row),flush=True)
            if bounded and scores['validation']**2/1e6<bestval*.98:
                bestval=scores['validation']**2/1e6;best=(mode,knots,d)
    report={'diagnostic_only':True,'raw_returns':len(raw),'reference_surfaces':[{'center':x[0].tolist(),'normal':x[1].tolist(),'patches':x[2],'sigma_mm':x[3]*1000} for x in models],
            'matched_returns':len(p),'before_rms_mm':{name:float(np.sqrt(np.mean(residual[mask]**2))*1000) for name,mask in [('train',split>=2),('validation',split==0),('test',split==1)]},'trials':trials,'selected_mode':best[0] if best else None}
    output=np.memmap(args.output/'observations.bin',mode='w+',dtype=DTYPE,shape=raw.shape)
    output[:]=raw
    if best:
        mode,knots,d=best
        cuts=np.r_[0,np.flatnonzero(raw['id'][1:]!=raw['id'][:-1])+1,len(raw)]
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            f=int(raw['id'][lo])
            if f in locked:continue
            time=f+raw['offset'][lo:hi].astype(float)/1e8-1 if mode=='continuous' else np.full(hi-lo,float(f))
            correction=np.column_stack([np.interp(time,knots,d[:,k]) for k in range(6)])
            o=np.array([float(byid[f]['t'+k]) for k in 'xyz'])
            output['p'][lo:hi]=Rotation.from_rotvec(correction[:,:3]).apply(np.array(raw['p'][lo:hi],dtype=float)-o)+o+correction[:,3:]
        report['max_rotation_deg']=float(np.degrees(np.max(np.linalg.norm(d[:,:3],axis=1))))
        report['max_translation_mm']=float(np.max(np.linalg.norm(d[:,3:],axis=1))*1000)
        for row in poses:
            f=int(row['id'])
            if f in locked or row['usable']!='1':continue
            v=np.array([np.interp(f,knots,d[:,k]) for k in range(6)])
            q=(Rotation.from_rotvec(v[:3])*Rotation.from_quat([float(row['q'+k]) for k in 'xyzw'])).as_quat()
            for k,value in zip('xyzw',q):row['q'+k]=value
            for k,value in zip('xyz',v[3:]):row['t'+k]=float(row['t'+k])+value
    output.flush()
    with (args.output/'poses.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(poses)
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('trials','reference_surfaces')},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path)
    run(p.parse_args())
