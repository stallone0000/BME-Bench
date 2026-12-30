"""Offline fixture generation with an independently built wall library."""
from audit import *
import wall,json

def solve(c,m,P):
    return wall.sweep(c,m,np.linspace(P/8,P,8))[-1]

def create(i):
    r=np.random.default_rng(811391+i)
    u=r.uniform
    j=i%4
    label=['luminal_capture','outer_capture','rapid_fixation','slow_washout'][i//4]
    fast=u(.016,.026,2)
    slow=u(.004,.011,2)
    rates=np.where([i//4 in (0,2),i//4 in (1,2)],fast,slow)
    m=[u(160,245),u(9,19),u(1.2,2.7),u(3.6,6.5),u(.055,.135),u(.345,.47),u(.0022,.0046),j%2,*rates,u(.8,1.55)]
    a=u(.27,.37)
    n=[16,18,20,24][j]
    sigma=[.0004,.00085,.005,.00009,.00043]
    ps=[.04,.065,.085,.1][j]
    c=dict(n=n,a0=a,b0=a+u(.096,.149),sigma=sigma,p_std=ps,regime=label)
    order=[np.arange(15),np.arange(14,-1,-1),r.permutation(15),np.r_[0:15:2,13:0:-2]][j]
    loads=((np.linspace(1.35,18.45,15)+u(-.29,.29,15))*u(.963,1.009))[order]
    ideal=[]
    for P in loads:
        x=solve(c,m[:8],P)
        inspect(c,m[:8],P,x)
        q,a,b,mid=x[-4:]
        ideal.append([np.log(a/c['a0']),np.log((b-a)/(c['b0']-c['a0'])),np.log(-2*pi*q),(x[n//2]-(x[0]+x[n])/2)/(b-a),mid])
    t=np.arange(15)[:,None]
    noise=u(1.38,1.45)*np.sin(u(-pi,pi,6)+(-1)**i*2*pi*t/u(5,11)+u(-.025,.025)*(t-7)**2)+r.normal(0,.00004,(15,6))
    c['pressure']=(loads+ps*noise[:,0].clip(-2.8,2.8)).tolist()
    bad=[np.argsort(loads)[:4],np.argsort(loads)[-4:],r.choice(15,4,False),np.arange(6,10)][j]
    noise[bad,1:]+=u(10,19,(4,5))*r.choice([-1,1],5)
    y=ideal+noise[:,1:]*sigma
    y[:,:2]+=u(-.012,.012)+u(-.010,.010)*(t/7-1)
    c['readings']=y.tolist()
    for h in r.choice(15,5,False):
        c['readings'][h][r.integers(2,5)]=None
    def commands(g):
        return np.column_stack((u(3,21,len(g)),u(22,57,len(g)),g)).tolist()
    c['pulses']=commands([1,.7,0,1,0,0,.9,.5,0,1,1,0,0,.2])
    c['protocol']=commands([[1,1,1,1,0,0,0,0]*2,[0,1]*8,[1]*8+[0]*8,[.3,.6,1,0]*4][j])
    c['protocol'][0][0]=2.
    c['protocol'][3][:2]=[22.,60.]
    c['protocol'][4][:2]=[22.,18.]
    c['protocol'][10][0]=1.5
    assay=np.array(c['pulses'])
    if (i+i//4)%2:
        assay[:,2]=np.r_[0,assay[:-1,2]]
    raw=history(dict(c,pulses=assay),m,solve,True)
    alpha=u(.14,.47)
    for h in range(14):
        raw[h]=(1-alpha)*raw[h]+alpha*(raw[h-1] if h else 0)
    det=raw[[0,2,4,5,7,9,11,13]]+u(-.006,.006,2)+r.normal(0,2e-9,(8,2))
    det[r.choice(8,2,False)]+=u(.014,.035,(2,2))*r.choice([-1,1],(2,2))
    c['detector']=det.tolist()
    target=restrict(history(dict(c,n=2*n),m,solve))
    base=errors(history(c,m,solve),target)
    print(i,base,flush=True)
    return [c,[x.tolist() for x in target],base.tolist()]

if __name__=='__main__':
    records=[create(i) for i in range(16)]
    with open('/tests/cases.json','w') as f:
        json.dump(records,f,allow_nan=False)
