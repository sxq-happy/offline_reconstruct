"""Separate rigid pose error, intra-scan motion and return-dependent bias.

Each model is fitted on the same physical training surfaces and evaluated on
disjoint surfaces. This reports evidence only; it changes no map or settings.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from static_alignment_audit import reference_surfaces, associations
from compare_raw_geometry import DTYPE


def fit_model(j, residual, train, sigma):
    delta=np.zeros(j.shape[1]);prior=np.diag(1/np.square(sigma))
    for _ in range(6):
        error=residual+j@delta
        w=np.minimum(1,.015/np.maximum(abs(error[train]),1e-9))/.012**2
        delta=np.linalg.solve(j[train].T@(w[:,None]*j[train])+prior,-j[train].T@(w*residual[train]))
    return residual+j@delta,delta


def run(args):
    args.output.mkdir(exist_ok=False,parents=True)
    raw=np.memmap(args.input/'observations.bin',dtype=DTYPE,mode='r')
    poses=np.genfromtxt(args.input/'poses.csv',delimiter=',',names=True)
    locked=poses['id'][poses['locked']==1].astype(int)
    static=np.isin(raw['id'],locked)
    c,n,r,split=reference_surfaces(np.array(raw['p'][static][::3],dtype=np.float64))
    tree=cKDTree(c);byid={int(p['id']):p for p in poses}
    print(f'{len(c)} reference planes',flush=True)
    cuts=np.r_[0,np.flatnonzero(raw['id'][1:]!=raw['id'][:-1])+1,len(raw)]
    rows=[];all_features=[];all_residual=[];all_split=[];all_ids=[]
    names=('baseline','rigid','motion','line_bias','range_bias')
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        frame=int(raw['id'][lo])
        if frame in locked:continue
        rec=raw[lo:hi:3];p=np.array(rec['p'],dtype=np.float64)
        pose=byid[frame];origin=np.array([pose[f't{k}'] for k in 'xyz'])
        rot=Rotation.from_quat([pose[f'q{k}'] for k in ('x','y','z','w')]).as_matrix()
        plane,valid=associations(p,c,n,r,tree);ix=np.flatnonzero(valid)
        target=c[plane[ix]];normal=n[plane[ix]];p=p[ix];rec=rec[ix]
        train=split[plane[ix]]>=2;test=split[plane[ix]]==1
        if train.sum()<150 or test.sum()<50:continue
        residual=np.einsum('ij,ij->i',normal,p-target)
        v=p-origin
        j=np.column_stack([np.cross(v,normal),normal])
        phase=rec['offset'].astype(float)/1e8-.5
        ray=v/np.linalg.norm(v,axis=1,keepdims=True)
        incidence=np.einsum('ij,ij->i',ray,normal)
        line=(rec['flags']&255).astype(int)
        line_j=np.column_stack([incidence*(line==k) for k in range(4)])
        range_j=np.column_stack([incidence,incidence*np.minimum(rec['range'],15)/5])
        matrices={'rigid':j,'motion':np.column_stack([j,j*phase[:,None]]),
                  'line_bias':np.column_stack([j,line_j]),'range_bias':np.column_stack([j,range_j])}
        sigmas={'rigid':[.02]*3+[.08]*3,'motion':[.02]*3+[.08]*3+[.02]*3+[.05]*3,
                'line_bias':[.02]*3+[.08]*3+[.03]*4,'range_bias':[.02]*3+[.08]*3+[.03]*2}
        row={'frame':frame,'test_n':int(test.sum()),'baseline':float(np.mean(residual[test]**2))}
        for name in matrices:
            corrected,delta=fit_model(matrices[name],residual,train,sigmas[name])
            row[name]=float(np.mean(corrected[test]**2))
        rows.append(row)
        # Estimate one globally shared directional/range error, not a separate
        # sensor correction for each sweep. Never apply this fit to output.
        local_ray=ray@rot
        features=np.column_stack([line_j,incidence*np.minimum(rec['range'],15)/5,
                                  incidence[:,None]*local_ray,incidence[:,None]*local_ray**2])
        all_features.append(features);all_residual.append(residual)
        all_split.append(split[plane[ix]]);all_ids.append(np.full(len(ix),frame))
    features=np.concatenate(all_features);residual=np.concatenate(all_residual)
    split_all=np.concatenate(all_split);ids=np.concatenate(all_ids)
    train=(split_all>=2)&(ids%2==0);test=(split_all==1)&(ids%2==1)
    global_residual,delta=fit_model(features,residual,train,[.03]*features.shape[1])
    summary={'diagnostic_only':True,'scans':len(rows),'reference_planes':len(c),
             'test_rms_mm':{k:float(np.sqrt(sum(x[k]*x['test_n'] for x in rows)/sum(x['test_n'] for x in rows))*1000) for k in names},
             'global_directional_bias_test_mm':[float(np.std(residual[test])*1000),float(np.std(global_residual[test])*1000)],
             'global_bias_coefficients_m':delta.tolist(),'frames':rows}
    (args.output/'report.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='frames'},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('input',type=Path);parser.add_argument('output',type=Path)
    run(parser.parse_args())
