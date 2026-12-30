import numpy as np,sys,time
from hidden_cases import build_six_regimes
from worker import run
from physics_ref import replay_case
for reg,name,c in build_six_regimes():
 if name not in ("r3_a","r5_a"):continue
 t=time.monotonic()
 _,ids,w,doses,_,b=run(c)
 rep=replay_case(c,b,ids,w)
 print(name,round(time.monotonic()-t,2),np.round([rep[m] for m in ['target','motion','distal','interim','heat','max_target_all','max_entrance_all','max_distal_all','min_d95_all','min_v95_all']],4).tolist(),rep['charge_ok'], [float(np.round((c['live']@(w*8*(c['stage']==p))).mean(),1)) for p in range(3)],flush=True)
