import numpy as np,sys
sys.path[:0]=['/workspace','/tests']
import inference as inf, synth_regimes as gen, run_verifier as ev
old=inf.refine
def reduced(*args,**kw):
    if 'wire' in kw:
        kw['wire']=kw['wire']*scale
    return old(*args,**kw)
inf.refine=reduced
for r,i in [(5,1),(5,1000001),(5,0)]:
    case,gt=gen.generate_study(r,i)
    for scale in [1,.5,0]:
        out=inf.predict_sequence(case)
        print(r,i,scale,'metrics',np.round(list(ev._compute_metrics(case,*out[3:],gt).values()),5))
        print('rel',np.round(out[0]/gt['q']-1,3))
