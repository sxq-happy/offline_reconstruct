"""Compare two complete short production runs and the independent recolourer."""
import json
from pathlib import Path
import numpy as np
from compare_surface_reconstruction import read_ply

root=Path(__file__).resolve().parents[1]
base=root/'_thickness_rgb_20261115/crossdata_20261116'
auto_dir=base/'intensity_integration_auto'
fixed_dir=base/'intensity_integration_fixed'
auto=read_ply(auto_dir/'lidar_registered.ply')
fixed=read_ply(fixed_dir/'lidar_registered.ply')
expected=read_ply(auto_dir/'expected.ply')
assert len(auto)==len(fixed)>0 and auto.dtype==fixed.dtype==expected.dtype
for field in auto.dtype.names:
    if field not in ('red','green','blue'):
        assert np.array_equal(auto[field],fixed[field],equal_nan=True),field
    assert np.array_equal(auto[field],expected[field],equal_nan=True),field
records={}
for name,folder in (('auto',auto_dir),('fixed',fixed_dir)):
    assert int((folder/'exit_code.txt').read_text().strip())==0
    stats=json.loads((folder/'stats.json').read_text())
    fusion=json.loads((folder/'fusion_stats.json').read_text())
    assert stats['failed_scans']==stats['fusion_failures']==0
    assert stats['intensity_valid_points']==fusion['intensity_valid_points']==len(auto)
    assert stats['intensity_display_min']==fusion['intensity_display_min']
    assert stats['intensity_display_max']==fusion['intensity_display_max']
    records[name]={key:stats[key] for key in ('intensity_auto_range','intensity_display_min',
                                            'intensity_display_max','intensity_valid_points')}
assert records['auto']['intensity_auto_range'] and not records['fixed']['intensity_auto_range']
state=json.loads((auto_dir/'preview/preview_state.json').read_text())
assert state['phase']=='complete'
preview=read_ply(auto_dir/'preview'/state['cloud_file'])
assert len(preview)>2000
blue_fraction=float(np.mean((preview['blue']>preview['red'])&(preview['blue']>preview['green'])))
assert blue_fraction<.75
report={'points':len(auto),'geometry_and_intensity_identical_between_runs':True,
        'production_colours_identical_to_recolourer':True,'valid_count_correct_in_both_modes':True,
        'preview_complete':True,'preview_blue_dominant_fraction':blue_fraction,'display_ranges':records}
(base/'intensity_integration_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
