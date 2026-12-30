from grade import replay as evaluate
from phantoms import generate as phantom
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
    except (IndexError,ValueError) as exc:
        print(key,index,val,exc)
    else:
        raise AssertionError(q)
for q in [dict(p,extra=[]),dict(p,speed=[0]*len(p['speed'])),dict(p,trim=p['trim'][:-1])]:
    try:
        evaluate(case,q)
    except (IndexError,ValueError) as exc:
        print(exc)
    else:
        raise AssertionError(q)
for i in range(12):
    c=phantom(i)
    w=c['windows']
    gap=min(min(int(r[0]) for a,r in y)-max(int(r[-1]) for a,r in x) for x,y in zip(w,w[1:]))
    print("gap", gap)
    assert all(max(a+len(r) for a,r in x)<min(a for a,r in y) for x,y in zip(w,w[1:]))
    assert c['obstruction'].min()>=0 and c['obstruction'].max()<=1
    print(i,gap,c['wet'].shape)
