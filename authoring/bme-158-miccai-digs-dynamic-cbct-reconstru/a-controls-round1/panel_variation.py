from dataclasses import replace
import numpy as np
import torch
from phantom_gen import REGIME_SPECS,generate_regime_data
from stream_eval import stream_scan
for seed in [0,333493205,1059498337,115037313,1727411196]:
 spec=REGIME_SPECS[10]
 if seed in [115037313,1727411196]:
    gen={}
    exec(open('/tests/phantom_gen.py').read().replace('rng = np.random.RandomState(spec.seed)','rng = np.random.RandomState(spec.seed + %d)'%seed),gen)
    bundle=gen['generate_regime_data'](spec,torch.device('cuda'))
 else:
    bundle=generate_regime_data(replace(spec,seed=spec.seed+seed),torch.device('cuda'))
 scan=bundle['scan_input']
 mono,shift,live=stream_scan(scan,bundle['gt'])
 gt=bundle['gt']
 s=(gt['shift']/scan['dDetector'])%1
 w=np.sqrt((s**2+(1-s)**2).prod(1))
 err=np.abs(mono-gt['clean'])[:,4:-4,4:-4]
 mask=scan['invalid'][:,4:-4,4:-4]
 print(seed,live,mask.mean(),scan['invalid'].mean(),w.mean(),err.mean(),err[mask].mean(),err[~mask].mean(),gt['clean'].mean())
