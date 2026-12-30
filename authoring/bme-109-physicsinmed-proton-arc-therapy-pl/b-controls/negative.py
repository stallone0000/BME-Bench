from score import evaluate
from fields import phantom
import static
import trajectory
static.fastest=trajectory.fastest
case=phantom(0)
p=static.plan(case)
evaluate(case,p)
for key,index,val in [('choice',1,False),('trim',0,-5),('choice',0,-1),('trim',2,2),('speed',0,1),('speed',3,16),('speed',4,15),('trim',1,0.)]:
    q={k:v.copy() for k,v in p.items()}
    q[key][index]=val
    try:
        evaluate(case,q)
    except ValueError as exc:
        print(key,index,val,exc)
    else:
        raise AssertionError(q)
for q in [dict(p,extra=[]),dict(p,speed=[0]*len(p['speed'])),dict(p,trim=p['trim'][:-1])]:
    try:
        evaluate(case,q)
    except ValueError as exc:
        print(exc)
    else:
        raise AssertionError(q)
