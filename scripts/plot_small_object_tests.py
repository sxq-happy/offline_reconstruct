"""Known-shape fixture visual checks; synthetic truth, not field accuracy."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('_corner_refine_20261116')
d=np.genfromtxt(root/'production_fixture.csv.objects.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
fig,axes=plt.subplots(4,2,figsize=(10,14),layout='constrained')
for r,(kind,title) in enumerate([('pipe36','36 mm pipe'),('pipe90','90 mm pipe'),('block80','80 x 60 x 70 mm block'),('plate8','8 mm two-sided plate')]):
    q=d[d['kind']==kind];yb=q['y_before'];slab=np.abs(yb)<.006
    for c,stage in enumerate(('before','after')):
        x=q['x_'+stage][slab]*1000;z=q['z_'+stage][slab]*1000
        axes[r,c].scatter(x,z,s=3,alpha=.45)
        if kind.startswith('pipe'):
            radius=18 if kind=='pipe36' else 45;t=np.linspace(0,2*np.pi,500)
            axes[r,c].plot(radius*np.cos(t),radius*np.sin(t),'r--',lw=1)
            lim=radius+12;axes[r,c].set(xlim=(-lim,lim),ylim=(-lim,lim))
        elif kind=='plate8':
            axes[r,c].axhline(4,color='r',ls='--',lw=1);axes[r,c].axhline(-4,color='r',ls='--',lw=1)
            axes[r,c].set(xlim=(-55,55),ylim=(-18,18))
        else:
            axes[r,c].plot([-40,40,40], [35,35,-35], 'r--',lw=1);axes[r,c].set(xlim=(-50,50),ylim=(-45,45))
        rms=np.sqrt(np.mean(q['error_'+stage]**2))*1000
        axes[r,c].set_title(f'{title}, {stage}: RMS {rms:.2f} mm')
        axes[r,c].set_aspect('equal');axes[r,c].grid(alpha=.25);axes[r,c].set_xlabel('X (mm)');axes[r,c].set_ylabel('Z (mm)')
fig.suptitle('Synthetic known-size objects: fixed 12 mm cuts; dashed red = true surface\nSame original vertices; no deleted points; plate intentionally unchanged')
fig.savefig(root/'small_object_tests.png',dpi=140)
