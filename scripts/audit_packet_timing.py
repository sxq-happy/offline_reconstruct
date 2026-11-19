"""Read-only diagnostic of Livox packet clock structure in recorded CustomMsg.

The bag omits UDP sequence, time_type and the original hardware timestamp.
Packet boundaries are inferred from 96-return blocks and validated, rather
than treating the point timestamps as uniformly spaced across a whole scan.
No timestamps or measurements are changed.
"""
from pathlib import Path
import argparse
import json
import sqlite3
import struct
import numpy as np
from export_frontend_audit import POINT, header_end


def quantiles(values):
    return dict(zip(('min', 'p01', 'p50', 'p95', 'p99', 'max'),
                    np.percentile(values, [0, 1, 50, 95, 99, 100]).tolist()))


def run(capture, output):
    starts = []
    point_steps = []
    local_residuals = []
    blocks = 0
    inconsistent_blocks = 0
    unaligned = 0
    scans = 0
    block_size = 96
    for path in sorted((capture / 'raw_lidar_imu_rosbag2').glob('*.db3')):
        db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
        topic = db.execute("SELECT id FROM topics WHERE name='/livox/lidar'").fetchone()[0]
        for blob, in db.execute('SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp,id', (topic,)):
            h = header_end(blob)
            stamp, count = struct.unpack_from('<QI', blob, h)
            if count % block_size:
                unaligned += 1
                continue
            if len(blob) == h + 20 + count * 20 - 1:
                blob += b'\0'
            p = np.frombuffer(blob, dtype=POINT, count=count, offset=h + 20)
            offsets = p['offset'].astype(np.int64).reshape(-1, block_size)
            differences = np.diff(offsets, axis=1)
            inconsistent_blocks += int(np.count_nonzero(np.any(differences != differences[:, :1], axis=1)))
            point_steps.append(differences[:, 0])
            packet = stamp + offsets[:, 0]
            starts.append(packet)
            # A local straight-line clock fit measures variation over ~100 ms.
            # It cannot recover missing UDP sequence numbers or true time.
            t = (packet - packet[0]).astype(float) * 1e-6
            index = np.arange(len(t), dtype=float)
            slope = np.cov(index, t, bias=True)[0, 1] / np.var(index)
            residual = t - (t.mean() + slope * (index - index.mean()))
            local_residuals.append(residual)
            blocks += len(packet)
            scans += 1
        db.close()
    packet = np.concatenate(starts)
    differences = np.diff(packet) * 1e-6
    within = np.concatenate(point_steps)
    residual = np.concatenate(local_residuals)
    step, counts = np.unique(within, return_counts=True)
    report = {
        'capture': str(capture), 'scans': scans, 'inferred_packet_size': block_size,
        'inferred_packets': blocks, 'scans_not_aligned_to_96_points': unaligned,
        'blocks_with_nonuniform_internal_point_steps': inconsistent_blocks,
        'within_packet_point_steps_ns': dict(zip(map(str, step.tolist()), counts.tolist())),
        'packet_start_interval_ms': quantiles(differences),
        'nonpositive_packet_start_steps': int(np.count_nonzero(differences <= 0)),
        'packet_clock_local_line_residual_ms': quantiles(residual),
        'packet_clock_local_line_absolute_residual_ms': quantiles(np.abs(residual)),
        'packet_clock_local_line_residual_std_ms': float(residual.std()),
        'limits': [
            'Packet boundaries are inferred; UDP headers and sequence numbers were not stored.',
            'Irregular packet timestamps support a timing-path investigation, not a hardware-failure verdict.',
            'The local clock-fit residual is not measured LiDAR-IMU synchronization error.',
            'Uniform resampling would assume no lost packets; no correction is applied.'
        ]
    }
    output.write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('capture', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.capture, args.output)
