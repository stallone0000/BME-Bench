from pathlib import Path
import numpy as np, json,sys
from gait_dynamics.pipeline import run_hybrid_dynamics_pipeline
from gait_dynamics.mot_io import load_grf_mot
for trial in sys.argv[1:]:
 d=Path(trial)
 p=run_hybrid_dynamics_pipeline(str(d/'trial'),'/tmp/out.npz')
 gt=np.load(d/'gt.npz')
 side=json.loads((d/'trial/trial_meta.json').read_text())['eval_leg']
 obs=load_grf_mot(str(d/'trial/ml_grf.mot'))
 m=np.stack([np.interp(p['time'],obs['time'],obs[side.upper()+'_ground_force_v'+axis]) for axis in 'xyz'])
 print(d, 'true/pred/obs GRF | true/pred COP | KAM | MCF')
 for j in range(len(p['time'])):
  if gt['grf_'+side][1,j] > 25:
   print('%2d'%j,*[np.round(a[:,j]).astype(int) for a in [gt['grf_'+side],p['grf_'+side],m,gt['cop_'+side]*100,p['cop_'+side]*100]],*[round(a[j],1) for a in [gt['joint_moments'][3],p['joint_moments'][3],gt['mcf_knee'],p['mcf_knee']]])
