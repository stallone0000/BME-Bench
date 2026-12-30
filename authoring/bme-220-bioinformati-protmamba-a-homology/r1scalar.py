import sys, math, numpy as np
sys.path.insert(0, '/tests')
import verify_hidden as v

def scalar(data,q,moved,ends):
    n=len(data)
    totals={k:0. for k in v.SUITE_CEILINGS}
    sizes=totals.copy()
    def add(key,value,weight=1):
        totals[key]+=value**2 * weight
        sizes[key]+=weight
    peak=0.
    for p in range(6):
        states=[[0.]*3 for _ in range(4)]
        z=0.
        for t in range(n):
            ys=[]
            for s in range(2):
                l=2*p+s
                sample=data[t,l]
                for mode in range(2):
                    source=q[t,l] if mode else math.floor(q[t,l])
                    state=states[2*s+mode]
                    for j in range(3):
                        state[j]=sample[1+j]*state[j]+sample[4+j]*(source-sample[0])
                        add('full' if mode else 'preview',state[j])
                        if t in ends or (t+1)%32==0:
                            if mode: add('switch',state[j]-states[2*s][j])
                ys.append(sum(state[j]*sample[7+j] for j in range(3)))
            z=.985*z+sum(ys)*math.sqrt(.5)
            add('shared',z)
            if t in moved:
                for y in ys: add('moved',y+.65*z)
            values=[z]+sum(states,[])
            peak=max(peak,*map(abs,values))
            remaining=min(e-t for e in ends if e>=t)
            if remaining<=3:
                for val in values: add('handoff',val,4 if not remaining else 1)
    return dict(max_abs_E=peak,**{k:totals[k]/max(sizes[k],1.) for k in totals})
rng=np.random.default_rng(2244)
for n in (2,9,31,32,33,63,64,65,1025):
    for j in range(3):
        data=rng.normal(size=(n,12,10))
        data[...,1:4]=rng.uniform(.8,.999,size=(n,12,3))
        x=data[...,0]
        q=np.rint(x)
        if j:
            q[::9,:j+3]=np.floor(x[::9,:j+3])+.5
        ends=np.unique(np.r_[np.arange(1,n,7+j*8),n-1])
        moved=np.arange(0,n-1,3+j)
        a=scalar(data,q,set(moved),set(ends))
        b=v.evaluate_replay(data,q,moved,ends)
        for key in a:
            assert math.isclose(a[key],b[key],rel_tol=1e-11,abs_tol=1e-12),(n,key,a,b)
print('27 independent scalar comparisons passed for six MSEs and peak')
