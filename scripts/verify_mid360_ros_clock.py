"""Record published sampling timestamps and payload identities for UDP comparison."""
import argparse
import csv
import hashlib
import json
import struct
import time
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from livox_ros_driver2.msg import CustomMsg
from sensor_msgs.msg import Imu

POINT = np.dtype([('offset','<u4'), ('p','<f4',(3,)),
                  ('reflectivity','u1'), ('tag','u1'), ('line','u1'), ('pad','u1')])
RAW = np.dtype([('xyz','<i4',(3,)), ('reflectivity','u1'), ('tag','u1')])


def header_end(blob):
    length, = struct.unpack_from('<I', blob, 12)
    return (16 + length + 3) & ~3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds',type=float,default=15)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rclpy.init()
    node = Node('mid360_sample_clock_verification')
    qos = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT,
                     history=HistoryPolicy.KEEP_LAST)
    handles = [(args.output/name).open('x', newline='') for name in
               ('ros_packets.csv','ros_scans.csv','ros_imu.csv')]
    packets, scans, imu = [csv.writer(f) for f in handles]
    packets.writerow(['stamp_ns','payload_hash','points'])
    scans.writerow(['stamp_ns','points','min_offset_ns','max_offset_ns','backward_steps'])
    imu.writerow(['stamp_ns','payload_hash'])
    counts = {'scans':0,'imu':0,'unaligned_scans':0}

    def lidar_callback(blob):
        h = header_end(blob)
        stamp, count = struct.unpack_from('<QI',blob,h)
        if len(blob) == h+20+count*20-1:
            blob += b'\0'
        p = np.frombuffer(blob,dtype=POINT,count=count,offset=h+20)
        offsets = p['offset'].astype(np.int64)
        scans.writerow([stamp,count,int(offsets.min()),int(offsets.max()),
                        int(np.count_nonzero(np.diff(offsets)<0))])
        counts['scans'] += 1
        if count % 96:
            counts['unaligned_scans'] += 1
            return
        raw = np.empty(count,dtype=RAW)
        raw['xyz'] = np.rint(p['p'].astype(float)*1000).astype(np.int32)
        raw['reflectivity'] = p['reflectivity']
        raw['tag'] = p['tag']
        for start in range(0,count,96):
            key = hashlib.blake2b(raw[start:start+96].tobytes(),digest_size=8).hexdigest()
            packets.writerow([stamp+int(offsets[start]),key,96])

    def imu_callback(blob):
        sec, ns = struct.unpack_from('<iI',blob,4)
        h = header_end(blob)
        gyro = struct.unpack_from('<3d',blob,h+104)
        accel = struct.unpack_from('<3d',blob,h+200)
        key = hashlib.blake2b(struct.pack('<6f',*(gyro+accel)),digest_size=8).hexdigest()
        imu.writerow([sec*10**9+ns,key])
        counts['imu'] += 1

    node.create_subscription(CustomMsg,'/livox/lidar',lidar_callback,qos,raw=True)
    node.create_subscription(Imu,'/livox/imu',imu_callback,qos,raw=True)
    end = time.monotonic()+args.seconds
    while time.monotonic()<end:
        rclpy.spin_once(node,timeout_sec=.1)
    for f in handles:
        f.close()
    node.destroy_node()
    rclpy.shutdown()
    (args.output/'summary.json').write_text(json.dumps(counts,indent=2))
    print(json.dumps(counts,indent=2),flush=True)


if __name__ == '__main__':
    main()
