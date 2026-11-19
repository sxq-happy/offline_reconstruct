"""Bounded, nonlinear-validated trajectory experiment; never edits production.

Unlike the first macroplane diagnostic this fits an actual smooth world-frame
SE(3) correction field, constrains every coordinate during the solve, and
evaluates the exact rotation on unchanged spatial validation/test matches.
Points are never projected to a plane and all raw observation identities stay.
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from compare_raw_geometry import DTYPE
from macroplane_refine import macro_surfaces, associate


def design(j, times, knots):
    left=np.clip(np.searchsorted(knots,times,side='right')-1,0,len(knots)-2)
    alpha=np.clip((times-knots[left])/np.diff(knots)[left],0,1)
    rows=np.repeat(np.arange(len(times)),6)
    cols=(left[:,None]*6+np.arange(6)).ravel()
    a=sparse.coo_matrix(((j*(1-alpha[:,None])).ravel(),(rows,cols)),shape=(len(times),6*len(knots))).tocsr()
    cols=((left[:,None]+1)*6+np.arange(6)).ravel()
    return a+sparse.coo_matrix(((j*alpha[:,None]).ravel(),(rows,cols)),shape=a.shape).tocsr()


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    raw=np.memmap(args.input/'observations.bin',dtype=DTYPE,mode='r')
    with (args.input/'poses.csv').open(newline='') as stream:
        reader=csv.DictReader(stream);columns=reader.fieldnames;poses=list(reader)
    byid={int(x['id']):x for x in poses}
    locked={int(x['id']) for x in poses if x['locked']=='1'}
    static=np.isin(raw['id'],list(locked))
    patches,mapping,models=macro_surfaces(np.array(raw['p'][static][::3],dtype=float))
    ix=np.flatnonzero(~static)[::4];p=np.array(raw['p'][ix],dtype=float)
    model,valid=associate(p,patches,mapping,models)
    ix=ix[valid];p=p[valid];model=model[valid]
    c=np.array([x[0] for x in models]);n=np.array([x[1] for x in models])
    normal=n[model];target=c[model]
    frames=raw['id'][ix].astype(int)
    origins=np.array([[float(byid[int(f)]['t'+k]) for k in 'xyz'] for f in frames])
    # One smooth rigid correction at each sensor time, not an independent
    # rotation about each scan's different origin.
    anchor=np.array([float(byid[min(locked)]['t'+k]) for k in 'xyz'])
    local=p-anchor
    residual=np.einsum('ij,ij->i',p-target,normal)
    j=np.column_stack([np.cross(local,normal),normal])
    key=np.floor(p/.5).astype(np.int64)
    split=np.mod(key[:,0]*73856093 ^ key[:,1]*19349663 ^ key[:,2]*83492791,5)
    train=split>=2
    first=min(f for f in byid if f not in locked and byid[f]['usable']=='1')
    knots=np.arange(first-1,max(byid)+6,5,dtype=float)
    times=frames.astype(float)
    a=design(j,times,knots);at=a[train]
    # Balance frame/surface support using training observations only.
    labels=frames*len(models)+model
    _,inv,counts=np.unique(labels[train],return_inverse=True,return_counts=True)
    balance=np.minimum(1,100/np.maximum(counts[inv],1))
    difference=sparse.diags([-np.ones(len(knots)-1),np.ones(len(knots)-1)],
                            [0,1],shape=(len(knots)-1,len(knots)),format='csr')
    before={name:float(np.sqrt(np.mean(residual[mask]**2))*1000) for name,mask in
            [('train',train),('validation',split==0),('test',split==1)]}
    report={'experimental_only':True,'point_projection':False,'reference_surfaces':len(models),
            'matched_returns':len(ix),'raw_returns':len(raw),'before_rms_mm':before,'trials':[]}
    best=None;bestval=before['validation']
    # Four predeclared physical priors, always selected on validation only.
    for pos_sigma,relative in ((.01,.002),(.025,.002),(.01,.006),(.025,.006)):
        sigma=np.tile([.004]*3+[pos_sigma]*3,len(knots))
        prior=sparse.diags(1/sigma**2,format='csr')
        smooth=sparse.kron(difference,sparse.diags([1/.0006]*3+[1/relative]*3),format='csr')
        prior=prior+smooth.T@smooth
        bounds=[(-.012,.012)]*3+[(-.05,.05)]*3
        bounds=bounds*len(knots);bounds[:6]=[(-1e-16,1e-16)]*6
        d=np.zeros(a.shape[1])
        for _ in range(7):
            error=residual[train]+at@d
            w=balance*np.minimum(1,.012/np.maximum(abs(error),1e-10))/.012**2
            h=at.T@at.multiply(w[:,None])+prior
            g=np.asarray(at.T@(w*residual[train])).ravel()
            diagonal=np.sqrt(np.maximum(h.diagonal(),1))
            invdiag=1/diagonal
            h=sparse.diags(invdiag)@h@sparse.diags(invdiag);g*=invdiag
            result=minimize(lambda x:(float(.5*x@(h@x)+g@x),np.asarray(h@x+g)),
                            d*diagonal,jac=True,method='L-BFGS-B',
                            bounds=[(lo*s,hi*s) for (lo,hi),s in zip(bounds,diagonal)],
                            options={'maxiter':450,'ftol':1e-12,'gtol':1e-6})
            d=result.x*invdiag
        dc=d.reshape(-1,6)
        correction=np.column_stack([np.interp(times,knots,dc[:,k]) for k in range(6)])
        corrected=Rotation.from_rotvec(correction[:,:3]).apply(local)+anchor+correction[:,3:]
        exact=np.einsum('ij,ij->i',corrected-target,normal)
        scores={name:float(np.sqrt(np.mean(exact[mask]**2))*1000) for name,mask in
                [('train',train),('validation',split==0),('test',split==1)]}
        row={'position_prior_m':pos_sigma,'relative_prior_m':relative,'rms_mm':scores,
             'max_rotation_deg':float(np.degrees(np.linalg.norm(dc[:,:3],axis=1).max())),
             'max_translation_mm':float(np.linalg.norm(dc[:,3:],axis=1).max()*1000),
             'linearization_rms_error_mm':float(np.sqrt(np.mean((exact-residual-a@d)**2))*1000)}
        report['trials'].append(row);print(json.dumps(row),flush=True)
        if scores['validation']<bestval:
            bestval=scores['validation'];best=(dc,row)
    accepted=bestval<before['validation']*.98
    report['accepted_by_validation']=accepted
    report['selected']=best[1] if accepted else None
    np.savez(args.output/'fixed_evaluation.npz',indices=ix,target=target,normal=normal,split=split)
    output=np.memmap(args.output/'observations.bin',mode='w+',dtype=DTYPE,shape=raw.shape)
    output[:]=raw
    if accepted:
        dc=best[0];np.savez(args.output/'corrections.npz',knots=knots,delta=dc,anchor=anchor)
        cuts=np.r_[0,np.flatnonzero(raw['id'][1:]!=raw['id'][:-1])+1,len(raw)]
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            f=int(raw['id'][lo])
            if f in locked:continue
            v=np.array([np.interp(f,knots,dc[:,k]) for k in range(6)])
            rot=Rotation.from_rotvec(v[:3]);q=np.array(raw['p'][lo:hi],dtype=float)
            output['p'][lo:hi]=rot.apply(q-anchor)+anchor+v[3:]
            row=byid[f]
            origin=np.array([float(row['t'+k]) for k in 'xyz'])
            position=rot.apply(origin-anchor)+anchor+v[3:]
            quaternion=(rot*Rotation.from_quat([float(row['q'+k]) for k in 'xyzw'])).as_quat()
            for k,value in zip('xyz',position):row['t'+k]=value
            for k,value in zip('xyzw',quaternion):row['q'+k]=value
    output.flush()
    with (args.output/'poses.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(poses)
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('accepted_by_validation='+str(accepted),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('input',type=Path);parser.add_argument('output',type=Path)
    run(parser.parse_args())
