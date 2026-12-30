import sys
sys.path[:0]=['/workspace','/tests']
import inference as inf, synth_regimes as gen, run_verifier as ev,numpy as np
orig=inf.refine
def hook(case,clean,shifts,transport,raw,rounds,wire=None):
    orig(case,clean,shifts,transport,raw,rounds,wire)
    if wire is not None and rounds==3:
        p=transport.p.copy()
        shift=shifts.copy()
        print('times',np.round(transport.ends@p,3),np.round(transport.ends@np.r_[1/gt["q"][:-3],gt["q"][-3:]],3))
        for update in [0,0.4,0.8,-0.35]:
            transport.p=p.copy()
            transport.p[j]+=update
            shifts[:]=shift
            orig(case,clean,shifts,transport,raw,8,wire)
            err=inf.project(case,transport,shifts,raw[0])-clean
            invvar=1/((128/np.clip(case["cine"]-err,96,255))**1.7+(.14*inf.low(wire,1.1)/case["sigma"])**2)
            score=np.log1p(invvar*(err/(3.6*case['sigma']))**2).sum()*3.6**2
            print(update,'score',round(score,3),'q',transport.params()[7:-3].round(3), 'du',np.linalg.norm((transport.signal()/transport.p[-1]-gt['U'])[:,~np.isin(np.arange(len(case['tree'])),case['parent'])],axis=0).round(3))
        raise StopIteration
inf.refine=hook
for r,i,j in [(1,3000002,14),(5,1,12),(5,2000002,7)]:
    c,gt=gen.generate_study(r,i)
    try: out=inf.predict_sequence(c)
    except StopIteration: pass
