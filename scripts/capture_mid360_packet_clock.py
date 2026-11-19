"""Passive Linux packet-header capture; no UDP port binding or driver changes."""
import argparse
import csv
import hashlib
import json
import select
import socket
import struct
import time
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--interface', default='eth0')
    parser.add_argument('--lidar-ip', default='192.168.1.161')
    parser.add_argument('--seconds', type=float, default=12)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source_ip = socket.inet_aton(args.lidar_ip)
    sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(3))
    sock.bind((args.interface, 0))
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    timestamp_option = getattr(socket, 'SO_TIMESTAMPNS', 35)
    sock.setsockopt(socket.SOL_SOCKET, timestamp_option, 1)
    counts = Counter()
    types = Counter()
    started = time.monotonic()
    with (args.output / 'packets.csv').open('x', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['kernel_receive_ns', 'userspace_receive_ns', 'device_ns',
                         'udp_count', 'frame_count', 'data_type', 'time_type',
                         'points', 'time_interval_100ns', 'udp_source_port',
                         'udp_destination_port', 'payload_bytes', 'payload_hash'])
        while time.monotonic() - started < args.seconds:
            if not select.select([sock], [], [], .25)[0]:
                continue
            frame, ancillary, flags, address = sock.recvmsg(65536, 128)
            user_ns = time.time_ns()
            if len(frame) < 42 or frame[12:14] != b'\x08\x00':
                continue
            ip = 14
            ihl = (frame[ip] & 15) * 4
            if frame[ip + 9] != 17 or frame[ip + 12:ip + 16] != source_ip:
                continue
            udp = ip + ihl
            sport, dport, length = struct.unpack_from('!HHH', frame, udp)
            if dport not in (56301, 56401):
                continue
            data = frame[udp + 8:udp + length]
            if len(data) < 36:
                counts['short_packets'] += 1
                continue
            version, length, interval, points, sequence, frame_id, dtype, ttype = struct.unpack_from('<BHHHHBBB', data)
            if length != len(data):
                counts['length_mismatches'] += 1
                continue
            device_ns, = struct.unpack_from('<Q', data, 28)
            kernel_ns = 0
            for level, kind, value in ancillary:
                if level == socket.SOL_SOCKET and kind == timestamp_option:
                    sec, ns = struct.unpack_from('ll', value)
                    kernel_ns = sec * 10**9 + ns
            writer.writerow([kernel_ns, user_ns, device_ns, sequence, frame_id,
                             dtype, ttype, points, interval, sport, dport, len(data),
                             hashlib.blake2b(data[36:], digest_size=8).hexdigest()])
            counts[str(dtype)] += 1
            types[str((dtype, ttype))] += 1
    sock.close()
    summary = {'elapsed_s': time.monotonic() - started,
               'interface': args.interface, 'lidar_ip': args.lidar_ip,
               'packets_by_data_type': dict(counts), 'data_and_time_types': dict(types),
               'scope': 'passive UDP packet headers, no changes to driver or timestamps'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
