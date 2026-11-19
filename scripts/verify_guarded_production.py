"""Check final guarded production geometry, intensity export and preview."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from compare_surface_reconstruction import read_ply

p=argparse.ArgumentParser()
p.add_argument('folder',type=Path)
p.add_argument('control',type=Path)
p.add_argument('expected',type=Path)
a=p.parse_args()
s=json.loads((a.folder/'stats.json').read_text())
f=json.loads((a.folder/'fusion_stats.json').read_text())
assert (a.folder/'exit_code.txt').read_text().strip()=='0'
assert s['surface_fine_guard'] and f['surface_fine_guard'] and s['intensity_auto_range']
assert s['failed_scans']==s['fusion_failures']==0
source=a.folder/'lidar_registered.ply'
x=read_ply(source)
q=read_ply(a.expected)
assert len(x)==s['lidar_points_after_surface']==s['intensity_valid_points']==f['intensity_valid_points']
assert x.dtype==q.dtype and len(x)==len(q)
for key in x.dtype.names:
    assert np.array_equal(x[key],q[key],equal_nan=True),key
for key in ('x','y','z'):
    assert np.isfinite(x[key]).all(),key
with source.open('rb') as h:
    while h.readline().strip()!=b'end_header':pass
    assert source.stat().st_size==h.tell()+len(x)*x.dtype.itemsize
state=json.loads((a.folder/'preview/preview_state.json').read_text())
assert state['phase']=='complete'
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(a.folder/'trajectory_se3.csv')==sha(a.control/'trajectory_se3.csv')
report=dict(exit_code=0,frames=s['unique_scans'],points=len(x),failed_scans=0,fusion_failures=0,
    fine_guard_enabled=True,auto_intensity_enabled=True,finite_xyz=True,complete_ply_payload=True,
    colours_match_independent_recolourer=True,preview_complete=True,trajectory_identical_to_control=True,
    display_min=s['intensity_display_min'],display_max=s['intensity_display_max'])
(a.folder/'VERIFIED.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
