import sys, numpy as np,json
sys.path[:0]=['/tests','/workspace','/private']
from courses import course
from preexisting.score import evaluate
from engine.factors import split,calibrate
from engine.optimization import Optimization
from copy import deepcopy
ref=json.load(open('/native.json'))
for i in range(12):
    c,A,Ts=course(i)
    b,h,w=c['shape']
    for T in Ts:
        assert (T>=0).all() and ((T>0).sum(0)<=4).all()
        row,col=T.nonzero()
        assert (row//(h*w)==col//(h*w)).all()
        gain=T.sum(0).reshape(b,-1)
        assert np.ptp(gain,axis=1).max()<1e-12 and gain.min()>=.7 and gain.max()<=1.2
    if i not in [6,8,9]:continue
    S,H,W=split(A,c['threshold_perc'],c['rank'])
    S.data,H,W=calibrate(*deepcopy((c,S,H,W,A-S.toarray()-H@W)))
    B=S.toarray()+H@W
    u=c['rx']/len(Ts)
    live=dict(c,**{key:np.zeros(len(A)) for key in ['delivered','squares','predicted','predicted_squares']})
    traj=[]
    for step,T in enumerate(Ts):
        live.update(transfer=T,step=step)
        x=Optimization(deepcopy(live)).plan(*deepcopy((S,H,W)))
        z=T@x
        d=A@z/u
        e=(S@z+H@(W@z))/u
        traj.append((x,z,d,e))
        for key,v in [('delivered',d),('predicted',e),('squares',d*d),('predicted_squares',e*e)]:
            live[key]+=v
    vals,bad=evaluate(c,A,B,*map(np.array,zip(*traj)))
    assert not bad
    for key,v in vals.items():assert abs(v-ref['cases'][i]['metrics'][key])<1e-12
    print(i,vals,'target means',[float(r[2][c['region']==0].mean()) for r in traj])
print('All transfers valid, three native failure rows reproduced')
