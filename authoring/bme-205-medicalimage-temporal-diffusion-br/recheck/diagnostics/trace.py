import numpy as np, sys
sys.path[:0]=['/workspace','/tests']
import inference as inf, synth_regimes as gen, run_verifier as checker
old=inf.refine
def trace(frame,event,arg):
    if event=='line' and frame.f_code is old.__code__:
        v=frame.f_locals
        if frame.f_lineno==line and v['it'] in (1,v['rounds']-1):
            for i in indices:
                print(i,'pred',v['shifts'][i].round(2),'trend',v['trend'][i].round(2),'truth',gt['shift'][i].round(2),'strength',round(v['strength'][i],1),'gain',round(v['improvement'][i],2),'C',round(inf.cost(v['trial'],*v['args'])[i],1))
    return trace
def refine(*args,**kw):
    sys.settrace(trace)
    old(*args,**kw)
    sys.settrace(None)
    print('time,beta,gain',args[3].p[-3:],'err',np.round(np.linalg.norm(args[2]-gt['shift'],axis=1),1))
inf.refine=refine
line=next(i for i,s in enumerate(open(inf.__file__),1) if 'regularized[(agree' in s)
for r,indices in [(5,[2,3,4]),(9,[4,15,19])]:
    c,gt=gen.generate_study(r,1)
    print(gt['q'])
    out=inf.predict_sequence(c)
    print(checker._compute_metrics(c,*out[3:],gt))
