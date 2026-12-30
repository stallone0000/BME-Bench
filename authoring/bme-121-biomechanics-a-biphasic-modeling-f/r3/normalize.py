import json,sys,wall
from scale import scale
from audit import *
def solve(c,m,P):
    try:
        return wall.sweep(c,m,[P])[-1]
    except ArithmeticError:
        return wall.sweep(c,m,np.linspace(P/8,P,8))[-1]

def material(i,seed):
    r=np.random.default_rng(seed+i)
    u=r.uniform
    j=i%4
    label=['luminal_capture','outer_capture','rapid_fixation','slow_washout'][i//4]
    fast=u(.016,.026,2)
    slow=u(.004,.011,2)
    rates=np.where([i//4 in (0,2),i//4 in (1,2)],fast,slow)
    m=[u(160,245),u(9,19),u(1.2,2.7),u(3.6,6.5),u(.055,.135),u(.345,.47),u(.0022,.0046),j%2,*rates,u(.8,1.55)]
    return np.array(m)
for tag,seed in [('dev',811391),('pilot',502893),('fresh',926043)]:
    table=json.load(open('/out/'+tag+'.json'))
    scales=[]
    for i,(c,target,base) in enumerate(table):
        m=material(i,seed)
        s=scale(c,m,list(map(np.array,target)),base,solve)
        print(tag,i,s,flush=True)
        scales.append(s)
    json.dump(scales,open('/out/'+tag+'.scale','w'))
