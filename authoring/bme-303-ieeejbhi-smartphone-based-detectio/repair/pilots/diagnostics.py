import sys,time
sys.path[:0]=['/workspace','/tests']
from verify_bme303 import score_clip, METRIC_ORDER
import synth_suite as suite, pipeline as p, numpy as np, util.dataset as ds
import torch
torch.set_num_threads(1)
rec=p.Recording()
t=time.time()
def capture(frame,event,arg):
    if event=='return' and frame.f_code.co_name in ('_generate_multipath_contaminant','recover','_generate_ambient_mixture'):
        vals.update(frame.f_locals)
for i in range(12):
    for j in range(int(sys.argv[1])):
        vals={}
        sys.setprofile(capture)
        clip=suite.generate_clip(i,j)
        if len(sys.argv)>2:
            ds.support=lambda *args:(np.array([0]+vals['delays']),np.array([vals['h0'].mean()]+[g.mean() for g in vals['refl_gains']]))
        wave=rec.recover(clip['phone'],clip['scope'])
        sys.setprofile(None)
        tgt=rec.align(clip['clean_phone_48k'][None])[0]
        mask=clip['E']>.6
        error=np.linalg.norm((wave-tgt)[mask])/np.linalg.norm(tgt[mask])
        taps=vals['taps']
        print(f"{i+1:02d} {j:02d} {error:.4f} {set(taps[1:])==set(vals['delays'])} {np.std(vals['r'])/np.std(vals['air']):.0f} {np.std(vals['innovation']):.2f} {vals['leak']-vals['alpha']:.4f}",vals['delays'],taps[1:],flush=True)
