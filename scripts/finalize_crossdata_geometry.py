"""Validate a completed geometry-only replay and make a display-only copy."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from compare_surface_reconstruction import read_ply

p=argparse.ArgumentParser()
p.add_argument('folder',type=Path)
p.add_argument('--audit-output',type=Path)
a=p.parse_args()
root=Path(__file__).resolve().parents[1]
# The parent shell publishes its exit code just after the mapper process
# exits. Avoid racing that final status publication in the completion hook.
for _ in range(100):
    if (a.folder/'exit_code.txt').exists():break
    time.sleep(.1)
stats=json.loads((a.folder/'stats.json').read_text())
assert int((a.folder/'exit_code.txt').read_text().strip())==0
assert stats['failed_scans']==stats['fusion_failures']==0
source=a.folder/'lidar_registered.ply'
target=a.folder/'lidar_intensity_auto.ply'
data=read_ply(source)
assert len(data)==stats['lidar_points_after_surface']>0
for key in ('x','y','z'):
    assert np.isfinite(data[key]).all(),key
with source.open('rb') as f:
    while f.readline().strip()!=b'end_header':pass
    assert source.stat().st_size==f.tell()+len(data)*data.dtype.itemsize
if not target.exists():
    subprocess.run([str(root/'build/intensity_recolor.exe'),str(source),str(target)],check=True)
coloured=read_ply(target)
assert data.dtype==coloured.dtype and len(data)==len(coloured)
for key in data.dtype.names:
    if key not in ('red','green','blue'):
        assert np.array_equal(data[key],coloured[key],equal_nan=True),key
report=dict(frames=stats['unique_scans'],accepted_scans=stats['accepted_scans'],points=len(data),
    exit_code=0,failed_scans=0,fusion_failures=0,finite_xyz=True,complete_ply_payload=True,
    recolour_changes_only_rgb=True,surface_multiscale=stats.get('surface_multiscale',False),
    surface_fine_guard=stats.get('surface_fine_guard',False))
(a.folder/'VERIFIED.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
if a.audit_output:
    del data,coloured
    subprocess.run([sys.executable,str(root/'scripts/audit_surface_products.py'),
                    str(a.audit_output),'multiscale='+str(source)],check=True)
