"""Render shared-coordinate raw-cloud sections and repeated-surface evidence."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from compare_raw_geometry import DTYPE

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'_commercial_compare_20261115/raw_sensor_integrity'
OUT.mkdir(exist_ok=True)
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams['axes.unicode_minus']=False
folders=[ROOT/'_commercial_compare_20261115/raw500',
         ROOT/'_commercial_compare_20261115/glim_offline17/audit_gicp',
         ROOT/'_commercial_compare_20261115/glim_offline17/audit_vgicp']
labels=['原方案','GLIM · GICP','GLIM · VGICP']
records=[np.memmap(x/'observations.bin',dtype=DTYPE,mode='r') for x in folders]
assert all(len(x)==len(records[0]) and np.array_equal(x['id'],records[0]['id']) for x in records)
up=np.array([-3.84216845788,-.408189864478,9.01340705828]);up/=np.linalg.norm(up)
forward=np.array([1.,0,0]);forward-=up*forward.dot(up);forward/=np.linalg.norm(forward)
axes=np.column_stack([forward,np.cross(up,forward),up])
world=[np.array(x['p'],dtype=float) for x in records]
level=[p@axes for p in world]
height=2.61
# Freeze baseline point identities and display density across all candidates.
ix=np.flatnonzero(abs(level[0][:,2]-height)<.025)
ix=ix[::max(1,int(np.ceil(len(ix)/400000)))]
limits=np.percentile(level[0][ix,:2],[.5,99.5],axis=0)
fig,axs=plt.subplots(1,3,figsize=(17,5),facecolor='white')
color=np.where(records[0]['id'][ix]<100,'#40c8f4','#f4b653')
for ax,p,label in zip(axs,level,labels):
    ax.set_facecolor('#14212c')
    ax.scatter(p[ix,0],p[ix,1],c=color,s=.35,alpha=.55,linewidths=0,rasterized=True)
    ax.set(xlim=(limits[0,0]-.1,limits[1,0]+.1),ylim=(limits[0,1]-.1,limits[1,1]+.1),
           xlabel='X / m',ylabel='Y / m',title=label)
    ax.set_aspect('equal');ax.grid(alpha=.12)
fig.suptitle('offline_17 前 500 帧：同一批原始点、50 mm 水平切片\n蓝色：启动静止阶段；橙色：后续扫描。未做平滑或删点。',fontsize=14)
fig.tight_layout(rect=(0,0,1,.93));fig.savefig(OUT/'same_slice_three_methods.png',dpi=160);plt.close(fig)
print('Saved same_slice_three_methods.png',flush=True)

tree=cKDTree(world[0])
noise=json.loads((ROOT/'_commercial_compare_20261115/noise_decomposition.json').read_text())['patches']
eligible=[p for p in noise if p.get('static_frame_width_mm',1e9)<10 and
          sum(g[0]<100 for g in p['frame_medians'])>=25 and
          sum(g[0]>=300 for g in p['frame_medians'])>=25 and p['within_frame_sigma_mm']<12]
# Pick near median baseline thickness among valid revisited stable patches;
# candidate results do not participate in choosing the displayed region.
eligible.sort(key=lambda x:x['raw_width_mm'])
chosen=eligible[len(eligible)//2]
center=np.array(chosen['center']);ix=np.array(tree.query_ball_point(center,.32))
ids=records[0]['id'][ix]
static=world[0][ix][ids<100]
center=static.mean(0);_,basis=np.linalg.eigh(np.cov(static.T))
normal=basis[:,0];u=basis[:,2];v=basis[:,1]
projected=[];summaries=[]
for points,label in zip(world,labels):
    d=points[ix]-center
    local=np.column_stack([d@u,d@v,d@normal])
    projected.append(local)
    groups=[]
    for frame in np.unique(ids):
        r=local[ids==frame,2]
        if len(r)>=7:groups.append((int(frame),float(np.median(r)*1000)))
    g=np.array(groups)
    summaries.append({'method':label,'thickness_90pct_mm':float(np.ptp(np.percentile(local[:,2],[5,95]))*1000),
                      'per_scan':g.tolist()})
fig=plt.figure(figsize=(15,8));grid=fig.add_gridspec(2,3,height_ratios=[1,1.05])
for i,(local,label) in enumerate(zip(projected,labels)):
    ax=fig.add_subplot(grid[0,i]);sl=abs(local[:,1])<.02
    ax.scatter(local[sl,0]*1000,local[sl,2]*1000,c=np.where(ids[sl]<100,'#1581c3','#d77c21'),s=2,alpha=.45,linewidths=0)
    ax.set(xlim=(-330,330),ylim=(-100,100),xlabel='沿表面方向 / mm',ylabel='垂直表面方向 / mm',
           title=f'{label}\n90% 点厚度 {summaries[i]["thickness_90pct_mm"]:.1f} mm')
    ax.grid(alpha=.2)
ax=fig.add_subplot(grid[1,:])
for row,c in zip(summaries,['#1878b4','#df8e25','#8a57b2']):
    g=np.array(row['per_scan']);ax.scatter(g[:,0],g[:,1],s=7,label=row['method'],color=c,alpha=.85)
ax.axvspan(0,99,color='#36a2c9',alpha=.08,label='启动静止区间')
ax.set(xlabel='扫描帧编号（10 帧 ≈ 1 秒）',ylabel='该帧点到静止参考平面的中位距离 / mm',ylim=(-65,65))
ax.grid(alpha=.2);ax.legend(ncol=4)
fig.suptitle('同一返扫区域放大：按原方案预先选取，三个方案保留相同观测点\n上排：40 mm 薄切片；下排：各帧表面位置变化。颜色区分采集阶段，不表示真实 RGB。',fontsize=13)
fig.tight_layout(rect=(0,0,1,.91));fig.savefig(OUT/'revisited_surface_comparison.png',dpi=155);plt.close(fig)
(OUT/'display_patch.json').write_text(json.dumps({'selection':'baseline median among stable revisited patches','baseline_center':chosen['center'],'records':summaries},indent=2,ensure_ascii=False),encoding='utf8')
print('Saved revisited_surface_comparison.png',flush=True)

health=json.loads((OUT/'report.json').read_text());z=np.load(OUT/'timing.npz')
fig,axs=plt.subplots(2,2,figsize=(13,7))
dt=np.diff(z['lidar_stamp_ns'])*1e-6;axs[0,0].plot(dt,lw=.6,color='#1c7ca7')
axs[0,0].set(title='原始雷达帧间隔',xlabel='扫描帧编号',ylabel='ms',ylim=(90,110));axs[0,0].axhline(100,color='gray',ls='--',lw=.7)
axs[0,1].plot(z['scan_points'],lw=.6,color='#1c7ca7');axs[0,1].set(title='每帧原始采样数（包含无回波点）',xlabel='扫描帧编号',ylabel='点数')
idt=np.diff(z['imu_stamp_ns'])*1e-6;axs[1,0].hist(idt,bins=70,color='#4d94ac');axs[1,0].set(title='原始 IMU 帧间隔分布',xlabel='ms',ylabel='次数')
for k,c in enumerate(['#317fb6','#d18e27','#4b9b62']):axs[1,1].plot(np.arange(len(z['static_gyro']))/200,z['static_gyro'][:,k],lw=.5,color=c,label='XYZ'[k],alpha=.7)
axs[1,1].set(title='启动静止区间：去均值后的陀螺仪读数',xlabel='秒',ylabel='rad/s');axs[1,1].legend()
for ax in axs.flat:ax.grid(alpha=.2)
fig.suptitle('offline_17 原始采集检查：雷达 10 Hz、IMU 200 Hz；未发现整帧重复或明显帧间中断\n此图只能检查数据完整性，不能证明雷达绝对精度或雷达与 IMU 同步准确。',fontsize=12)
fig.tight_layout(rect=(0,0,1,.91));fig.savefig(OUT/'raw_timing_and_static_imu.png',dpi=150);plt.close(fig)
print('Saved raw_timing_and_static_imu.png',flush=True)
