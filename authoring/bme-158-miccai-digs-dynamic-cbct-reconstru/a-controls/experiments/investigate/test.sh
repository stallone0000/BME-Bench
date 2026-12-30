#!/bin/bash
set -eu
sed -i '/loss.backward()/i\        if it%50==0 or it==539: print(it, float(loss.detach()),float(dn.max().detach()), float(proj_scale))' cbct4d/reconstruct.py
PYTHONPATH=/tests:/workspace python3 - <<'PY'
from phantom_sim import *
from cbct4d.reconstruct import reconstruct_scan, evaluate_deformation
for i in (0,6,11):
 s=get_12_regime_specs()[i]
 c=generate_hidden_case(s)
 gt=c['gt']
 np.savez('/tmp/c.npz',**c['npz'])
 print('gt',gt['P_clean_train'].max(),gt['P_clean_train'].mean(),gt['gt_vols'].max())
 reconstruct_scan('/tmp/c.npz','/tmp/res',0)
 d=np.load('/tmp/res/deform.npz')
 print('trace',d['t_grid'][:,0])
 m=np.load('/tmp/res/model.npz')
 print('model',m['density'].max(),m['scaling'].mean(),m['xyz'].min(),m['xyz'].max(), (m['density'].ravel()*m['scaling'].prod(1)).sum()*(2*np.pi)**1.5)
 print('gt mass',gt['gt_vols'].mean()*8)
 u,k=evaluate_deformation('/tmp/res',gt['mov_pts_world'][::20],gt['ts_eval'])
 print('gt mean',gt['gt_mov_disp'].mean(axis=1))
 print('mean',u.mean(axis=1))
PY
