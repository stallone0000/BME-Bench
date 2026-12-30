#!/bin/bash
set -eu
bash /solution/solve.sh
cat >/tmp/patient.py <<'PY'
import numpy as np,sys
sys.path[:0]=['/workspace','/tests']
from b_phantom_gen import generate_case
from b_metrics import evaluate_pair
from pathlib import Path
import pipeline
import preprocessing.norm_ss_coregistration as reg
s=Path(reg.__file__).read_text()
c=generate_case('Compound',17,1545331978)
d=c['inputs']
tr=c['truth']
def assess(z):
    code=s.replace('    g = np.moveaxis','''    print('shifts', np.std(shifts[:,:3]-tr['t_pkt'].reshape(-1,3)), 'b RMS',np.std((transform(spectrum[5:6],basis)[0]-tr['B'])[mask]), 'loss', ans.fun/len(indices), 'med', np.median(abs(y-pred)), 'err', [(int(p),round(float(np.median((y-pred)[planes==p])),4)) for p in np.unique(planes) if abs(np.median((y-pred)[planes==p]))>.01])
    g = np.moveaxis''')
    for a,b in z:code=code.replace(a,b)
    env=dict(reg.__dict__,tr=tr)
    exec(code,env)
    pipeline.register_recurrence=env['register_recurrence']
    out=pipeline.evaluate(**d)
    ev=evaluate_pair(out,tr['f_true'],tr['g_true'],tr['plans_true'],d['brain'],tr['post0_pos'],d['follow'],d['spacing'])
    print(z,ev['metrics'],ev['safeguards']['patient_risk'],flush=True)
for z in [[],[('extent,57','extent,120')],[('10.,38','10.,75')],[('5.95+extent','7.4+extent')],[('5.95+extent','5.2+extent')],[('6.0**2','5.**2')],[('6.0**2','4.**2')],[('.023,','.012,')],[('.033:', '.015:')],[('.8*np.median','1.*np.median')],[('.925:', '.96:')],[('.925:', '.85:')],[('.925:', '.5:')],[('rows.sum()<40','rows.sum()<1000')]]:
    assess(z)
PY
python3 /tmp/patient.py
