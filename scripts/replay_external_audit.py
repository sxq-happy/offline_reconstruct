"""Replay an external IMU trajectory on exactly the baseline raw returns.

One rigid gauge transform is anchored at the first baseline usable scan-end
pose. No map fitting, point removal, denoising or surface projection is used.
"""
from pathlib import Path
import argparse
import csv
import json
import struct
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from compare_raw_geometry import DTYPE

RAW=np.dtype([('p','<f4',(3,)),('offset','<u4'),('flags','<u4')])
KEY=np.dtype([('offset','<u4'),('flags','<u4'),('range','<f4'),('occurrence','<u4')])


def keys(offset,flags,ranges):
    k=np.zeros(len(offset),dtype=KEY)
    k['offset']=offset;k['flags']=flags;k['range']=ranges
    order=np.argsort(k,order=['offset','flags','range'],kind='stable')
    changed=np.r_[True,k[order][1:]!=k[order][:-1]]
    starts=np.maximum.accumulate(np.where(changed,np.arange(len(order)),0))
    k['occurrence'][order]=np.arange(len(order))-starts
    return k


def run(a):
    a.output.mkdir(parents=True,exist_ok=False)
    base=np.memmap(a.baseline/'observations.bin',dtype=DTYPE,mode='r')
    with (a.baseline/'poses.csv').open(newline='') as stream:
        reader=csv.DictReader(stream);columns=reader.fieldnames;rows=list(reader)
    byid={int(r['id']):r for r in rows};first=min(int(r['id']) for r in rows if r['usable']=='1')
    source=np.loadtxt(a.trajectory)
    times=np.rint(source[:,0]*1e9).astype(np.int64)
    if np.any(np.diff(times)<=0):raise ValueError('Non-increasing motion timestamps')
    epoch=int(times[0]);relative=(times-epoch)*1e-9
    rotations=Slerp(relative,Rotation.from_quat(source[:,4:8]))
    def at(stamp):
        t=(np.asarray(stamp,dtype=np.int64)-epoch)*1e-9
        if np.min(t)<relative[0]-2e-6 or np.max(t)>relative[-1]+2e-6:
            raise ValueError('Missing external trajectory coverage')
        t=np.clip(t,relative[0],relative[-1])
        r=rotations(t)
        p=np.column_stack([np.interp(t,relative,source[:,k]) for k in (1,2,3)])
        return r,p
    cuts=np.r_[0,np.flatnonzero(base['id'][1:]!=base['id'][:-1])+1,len(base)]
    spans={int(base['id'][lo]):(lo,hi) for lo,hi in zip(cuts[:-1],cuts[1:])}
    output=np.memmap(a.output/'observations.bin',dtype=DTYPE,mode='w+',shape=base.shape)
    output[:]=base
    align=None;shift=None;matched=0;max_gap=0
    with a.fixture.open('rb') as stream:
        if stream.read(8)!=b'LIOAUD1\0':raise ValueError('Unknown fixture')
        values=np.array(struct.unpack('<21d',stream.read(168)))
        ril=values[:9].reshape(3,3);til=values[9:12]
        start,end,nimu,nscan=struct.unpack('<qqQQ',stream.read(32))
        stream.seek(nimu*56,1)
        for index in range(nscan):
            frame,stamp,nextstamp,count=struct.unpack('<IqqI',stream.read(24))
            raw=np.frombuffer(stream.read(count*20),dtype=RAW)
            finish=stamp+int(raw['offset'].max())
            if nextstamp>stamp:finish=min(finish,nextstamp)
            if frame not in spans:continue
            if frame==first:
                r0,p0=at([finish]);row=byid[frame]
                rb=Rotation.from_quat([float(row['q'+k]) for k in 'xyzw']).as_matrix()
                tb=np.array([float(row['t'+k]) for k in 'xyz'])
                align=rb@(r0.as_matrix()[0]@ril).T
                shift=tb-align@(r0.apply(til[None,:])[0]+p0[0])
            if align is None:raise ValueError('Missing gauge anchor')
            lo,hi=spans[frame];b=base[lo:hi]
            # Range is computed in double then stored as float by the C++
            # audit. Match the full multiset, including duplicate packets.
            ranges=np.linalg.norm(raw['p'].astype(float),axis=1).astype(np.float32)
            kb=keys(b['offset'],b['flags'],b['range'])
            kr=keys(raw['offset'],raw['flags'],ranges)
            _,ib,ir=np.intersect1d(kb,kr,return_indices=True,assume_unique=True)
            if len(ib)!=len(b):raise ValueError(f'Unmatched baseline identities at frame {frame}: {len(ib)}/{len(b)}')
            order=np.argsort(ib);ir=ir[order]
            pointstamp=np.minimum(stamp+raw['offset'][ir].astype(np.int64),finish)
            r,p=at(pointstamp)
            body=raw['p'][ir].astype(float)@ril.T+til
            world=r.apply(body)+p
            output['p'][lo:hi]=world@align.T+shift
            r1,p1=at([finish]);rl=align@r1.as_matrix()[0]@ril
            tl=align@(r1.apply(til[None,:])[0]+p1[0])+shift
            row=byid[frame]
            for k,v in zip('xyz',tl):row['t'+k]=v
            for k,v in zip('xyzw',Rotation.from_matrix(rl).as_quat()):row['q'+k]=v
            # External solver does not impose the exact startup lock.
            row['locked']='0';row['fitness']='nan';row['rmse']='nan'
            matched+=len(b)
            if frame%100==0:print(f'frame={frame}, matched={matched}',flush=True)
    output.flush()
    if matched!=len(base):raise ValueError('Incomplete replay')
    with (a.output/'poses.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    report={'experimental_only':True,'raw_returns':matched,'identical_observations':True,
            'gauge_anchor_frame':first,'gauge_rotation':align.tolist(),'gauge_translation':shift.tolist(),
            'trajectory':str(a.trajectory),'point_projection':False}
    (a.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('fixture','baseline','trajectory','output'):parser.add_argument(name,type=Path)
    run(parser.parse_args())
