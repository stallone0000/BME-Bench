#!/bin/bash
set -eu
bash /solution/solve.sh
cat >> preprocessing/norm_ss_coregistration.py <<'PY'
PY
cat >/tmp/patient.py <<'PY'
import numpy as np,sys
sys.path[:0]=['/workspace','/tests']
from b_phantom_gen import generate_case
from b_metrics import evaluate_pair
import pipeline
for i,seed in [(17,1545331978),(33,197231767),(1,684127),(26,556419),(15,420785913),(34,684127),(3,684127),(25,197231767),(7,197231767)]:
 c=generate_case('Compound',i,seed)
 d=c['inputs']
 tr=c['truth']
 out=pipeline.evaluate(**d)
 ev=evaluate_pair(out,tr['f_true'],tr['g_true'],tr['plans_true'],d['brain'],tr['post0_pos'],d['follow'],d['spacing'])
 print(seed,i,ev['metrics'],ev['safeguards']['patient_risk'])
 m=d['follow']!=0
 print('spacing',d['spacing'],'cavity',np.sum(d['follow']==4),'err',np.mean((out['g']-tr['g_true'])[m],axis=0), 'max',np.abs((out['g']-tr['g_true'])[m]).max())
PY
python3 /tmp/patient.py
