"""Independent small cases for stream reduction and final scores."""
from pathlib import Path
import sys, math
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root.parents[1]/'tasks'/root.name/'tests'))
from metrics import merge,score_panel,aggregate_regimes,LIMITS
t='ACGACGATACCTGG'
u='TACGATGAG'
v='TACGATAAG'
x='TAAGATGAG'
def r(g,b):
    return g,b,'A'*240,[15]*240
a=r(-1,[(10,250),(500,780)])
b=r(-1,[(10,110),(140,300),(370,520)])
c=r(4,a[1])
waves=[[a,c],[b],[a],[b]]
truth=[(-1,t,u),(4,t,u),(-1,t,u),(-1,t,v),(-1,t,u)]
good=[[(0,(t,u),[0]),(1,(t,u),[1])],[(2,(t,u),[2])],[(3,(t,v),[3])],[(4,(t,u),[4])]]
out=merge([t],waves,good)
assert out==[(2,(t,u),[0,2,4]),(1,(t,u),[1]),(3,(t,v),[3])]
def score(calls):
    d=score_panel([t],sum(waves,[]),truth,merge([t],waves,calls))
    return [d[k] for k in list(LIMITS['pooled'])]
assert score(good)==[0.]*5
def check(calls,want):
    assert all(math.isclose(z,y) for z,y in zip(score(calls),want)),score(calls)
check(good[:1]+[[(2,(t,x),[2])]]+good[2:],[0,.2,4/15,1/3,1/3])
check(good[:1]+[[]]+good[2:],[.2,.2,1/3,0,1/3])
check(good[:2]+[[(3,(t,u),[3])]]+good[3:],[0,.2,.3,0,1/3])
for bad in [[(2,(t,u),[0])],[(0,(t,u),[0])],[(2,(t,u),[2]),(2,(t,v),[2])],
            [(2,(t,u[:-1]+'T'),[2])],[(2,('A'*14,u),[2])]]:
    try: merge([t],waves,good[:1]+[bad]+good[2:])
    except ValueError: pass
    else: raise AssertionError(bad)
try: merge([t],waves,[[(0,(t,u),[0,1])]]+good[1:])
except ValueError: pass
else: raise AssertionError("cross-gene")
assert aggregate_regimes([dict.fromkeys(LIMITS['pooled'],i) for i in range(6)])==dict.fromkeys(LIMITS['pooled'],2.5)
print('Stream checks passed')
