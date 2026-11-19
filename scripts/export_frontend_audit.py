"""Export a small lossless front-end replay fixture from ROS2 CDR messages."""
from pathlib import Path
import argparse
import json
import sqlite3
import struct
import numpy as np
import yaml

POINT=np.dtype([('offset','<u4'),('p','<f4',(3,)),('reflectivity','u1'),('tag','u1'),('line','u1'),('padding','u1')])

def header_end(blob):
    length=struct.unpack_from('<I',blob,12)[0]
    return (16+length+3)&~3

def export(a):
    if a.output.exists():raise ValueError('Choose a new fixture file')
    config=yaml.safe_load((a.capture/'mid360.yaml').read_text())['/**']['ros__parameters']
    init=yaml.safe_load((a.capture/'imu_initialization.yaml').read_text())
    extrinsic=config['extrin_calib'];imu=[];scans=[]
    for path in sorted((a.capture/'raw_lidar_imu_rosbag2').glob('*.db3')):
        db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
        topics=dict(db.execute('SELECT name,id FROM topics'))
        for blob, in db.execute('SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp,id',(topics['/livox/imu'],)):
            sec,nsec=struct.unpack_from('<iI',blob,4);base=header_end(blob)
            gyro=struct.unpack_from('<3d',blob,base+104)
            accel=struct.unpack_from('<3d',blob,base+200)
            imu.append((sec*10**9+nsec,*gyro,*accel))
        for message_id,blob in db.execute('SELECT id,data FROM messages WHERE topic_id=? ORDER BY timestamp,id',(topics['/livox/lidar'],)):
            base=header_end(blob);stamp,count=struct.unpack_from('<QI',blob,base)
            offset=base+20
            sequence,=struct.unpack_from('<I',blob,base+16)
            if sequence!=count:raise ValueError('Invalid CustomMsg length')
            scans.append((stamp,message_id,path,offset,count))
        db.close()
    imu.sort();scans.sort(key=lambda x:x[0]);scans=scans[:a.scans+1]
    imu=[x for x in imu if scans[0][0]-10**8<=x[0]<=scans[-1][0]+2*10**8]
    # Keep exactly the recorded initialization interval and sensor-time offset.
    imu_offset=round(config['time_offset']['imu_time_offset']*1e9)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    databases={}
    with a.output.open('xb') as out:
        out.write(b'LIOAUD1\0')
        values=extrinsic['extrinsic_R']+extrinsic['extrinsic_T']+init['gyro_bias_rad_s']+init['accel_mean_m_s2']
        values += [init['accel_scale_to_m_s2'],config['lio']['voxel_size'],config['lio']['min_eigen_value']]
        out.write(struct.pack('<21d',*values))
        out.write(struct.pack('<qqQQ',init['start_stamp_ns']-imu_offset,init['end_stamp_ns']-imu_offset,len(imu),len(scans)-1))
        for stamp,*values in imu:out.write(struct.pack('<q6d',stamp-imu_offset,*values))
        for index,(stamp,message_id,path,offset,count) in enumerate(scans[:-1]):
            if path not in databases:databases[path]=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
            blob=databases[path].execute('SELECT data FROM messages WHERE id=?',(message_id,)).fetchone()[0]
            # CDR aligns between sequence elements but may omit the final
            # structure's unused trailing padding byte.
            expected=offset+count*POINT.itemsize
            if len(blob)==expected-1:blob+=b'\0'
            p=np.frombuffer(blob,dtype=POINT,count=count,offset=offset)
            packed=np.empty(count,dtype=[('p','<f4',(3,)),('offset','<u4'),('flags','<u4')])
            packed['p']=p['p'];packed['offset']=p['offset']
            packed['flags']=p['line'].astype(np.uint32)|(p['tag'].astype(np.uint32)<<8)|(p['reflectivity'].astype(np.uint32)<<16)
            out.write(struct.pack('<IqqI',index,stamp,scans[index+1][0],count));out.write(packed.tobytes())
    for db in databases.values():db.close()
    print(json.dumps({'capture':str(a.capture),'fixture':str(a.output),'scans':len(scans)-1,'imu':len(imu),'bytes':a.output.stat().st_size},indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('capture',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--scans',type=int,default=500)
    export(parser.parse_args())
