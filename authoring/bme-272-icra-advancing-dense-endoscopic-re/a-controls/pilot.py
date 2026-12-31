import time, sys, numpy as np
from engine import reconstruct
from synth_endoscope import generate_burst, REGIMES
from run_grader import score_burst
for j in range(int(sys.argv[1])):
 b=generate_burst(REGIMES[j%12],54327+j)
 begin=time.monotonic()
 P,Z,C,S=reconstruct(b['depth_obs'],b['rgb_obs'],b['K'],b['prior'])
 sc,err=score_burst(P,Z,C,b,S)
 print(j,round(time.monotonic()-begin,2),err or np.round(list(sc.values()),5),flush=True)
