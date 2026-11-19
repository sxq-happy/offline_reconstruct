"""Match recorded UDP payloads to ROS messages using integer nanoseconds."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(newline='') as source:
        return list(csv.DictReader(source))


def analyze(root, udp_name, ros_name):
    udp = read_csv(root / udp_name / 'packets.csv')
    result = {}
    for name, dtype, filename in [('lidar', 1, 'ros_packets.csv'),
                                  ('imu', 0, 'ros_imu.csv')]:
        packets = [r for r in udp if int(r['data_type']) == dtype]
        by_payload = defaultdict(list)
        for row in packets:
            by_payload[row['payload_hash']].append(int(row['device_ns']))
        unique = {key: values[0] for key, values in by_payload.items()
                  if len(values) == 1}
        published = read_csv(root / ros_name / filename)
        offsets = Counter(int(row['stamp_ns']) - unique[row['payload_hash']]
                          for row in published if row['payload_hash'] in unique)
        stamps = [int(row['stamp_ns']) for row in published]
        sequences = [int(row['udp_count']) for row in packets]
        result[name] = {
            'ros_samples': len(stamps),
            'matched_unique_payloads': sum(offsets.values()),
            'offset_ns_values': {str(k): v for k, v in offsets.items()},
            'nonpositive_steps': sum(b <= a for a, b in zip(stamps, stamps[1:])),
            'measured_hz': ((len(stamps)-1)*1e9/(stamps[-1]-stamps[0])
                            if len(stamps) > 1 else None),
            'udp_sequence_discontinuities': sum((b-a) % 65536 != 1
                                               for a, b in zip(sequences, sequences[1:])),
        }
    scans = read_csv(root / ros_name / 'ros_scans.csv')
    stamps = [int(row['stamp_ns']) for row in scans]
    result['scans'] = {
        'count': len(scans),
        'measured_hz': ((len(stamps)-1)*1e9/(stamps[-1]-stamps[0])
                        if len(stamps) > 1 else None),
        'nonpositive_steps': sum(b <= a for a, b in zip(stamps, stamps[1:])),
        'point_time_backward_steps': sum(int(r['backward_steps']) for r in scans),
    }
    offsets = [result[k]['offset_ns_values'] for k in ('lidar', 'imu')]
    result['passed_shared_clock_mapping'] = (
        all(len(o) == 1 for o in offsets) and set(offsets[0]) == set(offsets[1])
        and all(result[k]['matched_unique_payloads'] >= 100 for k in ('lidar', 'imu'))
        and all(result[k]['nonpositive_steps'] == 0 for k in ('lidar', 'imu', 'scans'))
        and result['scans']['point_time_backward_steps'] == 0
    )
    result['limits'] = [
        'This verifies preservation of the common device clock, not absolute physical sensor synchronization.',
        'Initial host epoch includes the first packet latency; host/camera oscillator drift is not corrected.',
        'Point cloud geometry and moving repeat-scan quality still require a new capture.'
    ]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--udp', default='udp_after')
    parser.add_argument('--ros', default='ros_after')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root, args.udp, args.ros)
    args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps(result, indent=2), flush=True)
    if not result['passed_shared_clock_mapping']:
        raise SystemExit('Clock mapping verification failed')
