"""Read-only sensor-clock, CDR, duplication and static IMU audit.

Repeated coordinates at DIFFERENT sensor times are independent measurements,
not duplicate packets. Exact overlap requires the absolute point timestamp,
XYZ, laser line, tag and reflectivity all to agree.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sqlite3
import struct
from collections import Counter
import numpy as np
import yaml
from export_frontend_audit import POINT, header_end

IDENTITY=np.dtype([('t','<i8'),('p','<f4',(3,)),('r','u1'),('tag','u1'),('line','u1')])


def quantiles(a):
    a=np.asarray(a,dtype=float)
    if not len(a):return None
    return dict(zip(('min','p01','p50','p99','max'),np.percentile(a,[0,1,50,99,100]).tolist()))


def run(a):
    a.output.mkdir(parents=True,exist_ok=False)
    init=yaml.safe_load((a.capture/'imu_initialization.yaml').read_text())
    stamps=[];headers=[];receives=[];sizes=[];offset_min=[];offset_max=[]
    negative_offsets=0;bad_lengths=[];bad_floats=0;zero=0;near=0;valid=0
    inside_duplicates=0;cross_duplicates=0;duplicate_times=0
    lines=Counter();tags=Counter();ids=Counter();payloads=Counter();imu=[]
    offsets_hist=Counter();scan_rows=[];prev=None;total=0
    for path in sorted((a.capture/'raw_lidar_imu_rosbag2').glob('*.db3')):
        db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
        topics=dict(db.execute('SELECT name,id FROM topics'))
        for mid,receive,blob in db.execute('SELECT id,timestamp,data FROM messages WHERE topic_id=? ORDER BY timestamp,id',(topics['/livox/lidar'],)):
            h=header_end(blob);stamp,count=struct.unpack_from('<QI',blob,h)
            sec,nsec=struct.unpack_from('<iI',blob,4);header=sec*10**9+nsec
            length,=struct.unpack_from('<I',blob,h+16)
            if length!=count or len(blob) not in (h+20+20*count,h+19+20*count):
                bad_lengths.append({'message':mid,'count':count,'length':length,'bytes':len(blob)})
                continue
            if len(blob)==h+19+20*count:blob+=b'\0'
            p=np.frombuffer(blob,dtype=POINT,count=count,offset=h+20)
            stamps.append(stamp);headers.append(header);receives.append(receive);sizes.append(count)
            lo=int(p['offset'].min());hi=int(p['offset'].max());offset_min.append(lo);offset_max.append(hi)
            negative_offsets+=int(np.count_nonzero(np.diff(p['offset'].astype(np.int64))<0))
            ray=p['p'].astype(float);range2=np.einsum('ij,ij->i',ray,ray)
            finite=np.isfinite(ray).all(1)
            bad_floats+=int((~finite).sum());zero+=int((range2<1e-12).sum())
            near+=int(((range2>=1e-12)&(range2<.8**2)).sum())
            valid+=int((finite&(range2>=.8**2)&(range2<=60**2)).sum())
            for name,counter in (('line',lines),('tag',tags)):
                x,n=np.unique(p[name],return_counts=True);counter.update(dict(zip(map(int,x),map(int,n))))
            ids[int(blob[h+12])]+=1
            payloads[hashlib.sha256(p.tobytes()).hexdigest()]+=1
            key=np.empty(count,dtype=IDENTITY);key['t']=stamp+p['offset'].astype(np.int64)
            key['p']=p['p'];key['r']=p['reflectivity'];key['tag']=p['tag'];key['line']=p['line']
            unique=np.unique(key);duplicates=count-len(unique);inside_duplicates+=duplicates
            cross=0
            if prev is not None:
                tail=prev[prev['t']>=stamp+lo]
                head=unique[unique['t']<=prev['t'].max()]
                if len(tail) and len(head):cross=len(np.intersect1d(tail,head,assume_unique=True))
            cross_duplicates+=cross;prev=unique
            ut=np.unique(p['offset'].astype(np.int64));diff=np.diff(ut)
            x,n=np.unique(diff,return_counts=True);offsets_hist.update(dict(zip(map(int,x),map(int,n))))
            scan_rows.append((stamp,lo,hi,count,duplicates,cross,int((range2<1e-12).sum())))
            total+=count
            if len(stamps)%500==0:print(f'scans={len(stamps)}, points={total:,}',flush=True)
        for receive,blob in db.execute('SELECT timestamp,data FROM messages WHERE topic_id=? ORDER BY timestamp,id',(topics['/livox/imu'],)):
            sec,nsec=struct.unpack_from('<iI',blob,4);h=header_end(blob)
            imu.append((sec*10**9+nsec,receive,*struct.unpack_from('<3d',blob,h+104),*struct.unpack_from('<3d',blob,h+200)))
        db.close()
    stamps=np.array(stamps,dtype=np.int64);headers=np.array(headers,dtype=np.int64)
    receives=np.array(receives,dtype=np.int64);sizes=np.array(sizes)
    dt=np.diff(stamps);overlap=stamps[:-1]+np.array(offset_max[:-1])-stamps[1:]
    im=np.asarray(imu);it=np.array([x[0] for x in imu],dtype=np.int64)
    static=(it>=init['start_stamp_ns'])&(it<=init['end_stamp_ns'])
    gyro=im[static,2:5];accel=im[static,5:8]*init['accel_scale_to_m_s2']
    gyro_detrended=gyro-gyro.mean(0);accel_detrended=accel-accel.mean(0)
    i_dt=np.diff(it)
    summary={'capture':str(a.capture),'source':'original ROS2 CDR, no mapper/deskew/filter',
             'lidar':{'scans':len(stamps),'points':int(total),'duration_s':float((stamps[-1]-stamps[0])*1e-9),
                      'measured_hz':float((len(stamps)-1)*1e9/(stamps[-1]-stamps[0])),
                      'points_per_scan':quantiles(sizes),'timestamp_step_ms':quantiles(dt*1e-6),
                      'nonpositive_frame_steps':int((dt<=0).sum()),'steps_over_150ms':int((dt>150_000_000).sum()),
                      'point_offset_min_ms':quantiles(np.array(offset_min)*1e-6),
                      'point_offset_max_ms':quantiles(np.array(offset_max)*1e-6),
                      'point_offset_backward_steps':negative_offsets,
                      'adjacent_frame_overlap_ms':quantiles(overlap*1e-6),
                      'timebase_minus_header_ms':quantiles((stamps-headers)*1e-6),
                      'bag_receipt_minus_timebase_ms':quantiles((receives-stamps)*1e-6),
                      'line_counts':dict(lines),'tag_counts':dict(tags),'lidar_ids':dict(ids),
                      'invalid_CDR_messages':bad_lengths,'nonfinite_points':bad_floats,'zero_range_points':zero,
                      'nonzero_points_below_0_8m':near,'points_0_8_to_60m':valid,
                      'identical_whole_scan_payload_extra_copies':sum(v-1 for v in payloads.values()),
                      'exact_duplicate_observations_within_scan':inside_duplicates,
                      'exact_duplicate_observations_across_adjacent_scans':cross_duplicates,
                      'point_time_step_ns_top':offsets_hist.most_common(12)},
             'imu':{'samples':len(it),'measured_hz':float((len(it)-1)*1e9/(it[-1]-it[0])),
                    'timestamp_step_ms':quantiles(i_dt*1e-6),'nonpositive_steps':int((i_dt<=0).sum()),
                    'steps_over_10ms':int((i_dt>10_000_000).sum()),'nonfinite_values':int((~np.isfinite(im[:,2:])).sum()),
                    'static_samples':int(static.sum()),'static_gyro_bias_rad_s':gyro.mean(0).tolist(),
                    'static_gyro_std_rad_s':gyro.std(0).tolist(),'static_gyro_std_norm_rad_s':float(np.linalg.norm(gyro.std(0))),
                    'static_accel_std_m_s2':accel.std(0).tolist(),'static_accel_std_norm_m_s2':float(np.linalg.norm(accel.std(0))),
                    'static_gyro_first_half_minus_last_half_rad_s':(gyro[:len(gyro)//2].mean(0)-gyro[len(gyro)//2:].mean(0)).tolist()},
             'limits':['No UDP packet sequence is stored: missing packets inside a ROS frame cannot be ruled out.',
                       'Stable timestamps do not prove correct LiDAR-IMU spatial/temporal calibration.',
                       'Static flat target and independent length/pose reference are required to establish sensor accuracy.']}
    (a.output/'report.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    np.savez(a.output/'timing.npz',lidar_stamp_ns=stamps,lidar_header_ns=headers,bag_receipt_ns=receives,
             scan_points=sizes,offset_max_ns=offset_max,imu_stamp_ns=it,
             static_gyro=gyro_detrended,static_accel=accel_detrended)
    np.savetxt(a.output/'scan_integrity.csv',np.array(scan_rows,dtype=np.int64),delimiter=',',fmt='%d',
               header='timebase_ns,offset_min_ns,offset_max_ns,points,within_duplicates,adjacent_duplicates,zero_range_points',comments='')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('output',type=Path)
    run(p.parse_args())
