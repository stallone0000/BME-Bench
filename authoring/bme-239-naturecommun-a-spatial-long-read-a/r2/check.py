"""Hand-computed mixed authentic/recombinant cases and commitment checks."""
from pathlib import Path
import sys,math
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root.parents[1]/'tasks'/root.name/'tests'))
import grade,sim
b='ACGACGATACCTGG'
u='TACGATGAG'
v='TACGATAAG'
x='TAAGATGAG'
a=[(10,250),(500,780)]
c=[(10,110),(140,300),(370,520)]
d=[(10,110),(140,300),(370,710)]
truth=[(-1,b,u),(4,b,u),(-1,b,u),(-1,b,v),(-1,b,u),(-1,None,None)]
blocks=[a,a,c,a,c,d]
waves=[[(g,z,'A'*240,[15]*240) for (g,_,_),z in zip(truth,blocks)][i:j] for i,j in [(0,2),(2,3),(3,4),(4,6)]]
good=[[(0,(b,u),[0]),(1,(b,u),[1])],[(2,(b,u),[2])],[(3,(b,v),[3])],[(4,(b,u),[4])]]
class Worker:
    def __init__(self,calls):
        self.items=iter(calls)
    def call(self,msg):
        if msg[0]=='push':return next(self.items)
def check(calls,want):
    out,err=grade.validate_and_run_panel(Worker(calls),[b],{},waves)
    assert not err,err
    m=sim.score_panel(truth,blocks,out)
    assert all(math.isclose(m[k],z) for k,z in zip(sim.METRIC_ORDER,want)),m
check(good,[0]*5)
check(good[:1]+[[(2,(b,x),[2])]]+good[2:],[0,4/15,1/3,1/3,0])
check(good[:1]+[[]]+good[2:],[.2,1/3,0,1/3,0])
check(good[:2]+[[(3,(b,u),[3])]]+good[3:],[0,.3,0,1/3,0])
check(good[:3]+[[(5,(b,u),[4,5])]], [0,.15,0,1/3,1])
check(good[:3]+[good[3]+[(5,(b,x),[5])]], [0,0,1/3,0,1])
check([[]]*4,[1,1,0,1,0])
for bad in [[(2,(b,u),[0])],[(0,(b,u),[0])],[(2,(b,u),[2]),(2,(b,v),[2])],
            [(2,(b,u[:-1]+'T'),[2])],[(2,('A'*14,u),[2])],[(3,(b,u),[3])]]:
    assert grade.validate_and_run_panel(Worker(good[:1]+[bad]+good[2:]),[b],{},waves)[1]
assert grade.validate_and_run_panel(Worker([[(0,(b,u),[0,1])]]+good[1:]),[b],{},waves)[1]
print('Seven scoring and seven invalid-output checks passed')
