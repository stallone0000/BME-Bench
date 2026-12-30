import trajectory as tr
import numpy as np
def plan(c):
    rng=np.random.default_rng(907)
    machines=c['machine']
    grid=tr.linspace(0,machines['v_max'],16)
    durations=.005*c['mu']+.002*(c['spots']-1)
    S=len(c['windows'])
    cache={}
    def edge(a,b):
        if (a,b) not in cache:
            args=([float(durations[a]),float(durations[b])],[c['down'] if b-a==1 else c['up']],[(b-a)*c['pitch']],c['window'],1)
            cache[a,b]=np.array([[tr.calc_time_between_segments(*args,x,y,machines) for y in grid] for x in grid])
        return cache[a,b]
    def solve(picks):
        opts=[w[j] for j,w in zip(picks,c['windows'])]
        angles=[a+i for a,r in opts for i in range(len(r))]
        dp=np.full(16,np.inf)
        dp[0]=0.
        prev=[]
        for a,b in zip(angles,angles[1:]):
            cost=dp[:,None]+edge(a,b)
            prev.append(cost.argmin(axis=0))
            dp=cost.min(axis=0)
        speed=[0]
        for row in reversed(prev):
            speed.append(int(row[speed[-1]]))
        speed.reverse()
        starts=np.cumsum([0.]+[edge(a,b)[x,y] for a,b,x,y in zip(angles,angles[1:],speed,speed[1:])])
        bins=np.floor(8*((starts+durations[angles]/2)/c['period']+c['phase0'])).astype(int)%8
        depth=c['wet'][:,bins,angles].transpose(1,0,2)
        q=c['obstruction'][bins,angles][:,None,:]
        r=np.concatenate([r for a,r in opts])[:,None,None,None]+np.arange(-4,5)[None,:,None,None]
        hits=(depth[:,None]<r)&(depth[:,None]>r-c['band'])
        H=hits*(1-q[:,None])
        B=(hits*q[:,None]**2).mean(axis=(2,3))
        n=len(angles)
        idx=np.full(n,4)
        cov=H[:,4].sum(axis=0)
        burden=B[:,4].sum()
        L=c['limits']
        time=(dp[0]+durations[angles[-1]]-((S-1)*c['up']+S*(7*durations.min()+6*c['down'])))/L[3]
        def objective(C,b):
            low=(np.maximum(0,c['goal']-1-C)**2).mean(axis=(-2,-1))/L[0]
            high=(np.maximum(0,C-c['goal']-1)**2).mean(axis=(-2,-1))/L[1]
            risk=b/L[2]
            return np.maximum(np.maximum(low,high),np.maximum(risk,time))+.08*(low+high+risk+time)+10*np.maximum(0,c['floor']-C.min(axis=(-2,-1)))
        bounds=np.cumsum([0]+[len(r) for a,r in opts])
        blocks=[(a,b) for a,b in zip(bounds,bounds[1:])]
        for sweep in range(3):
            for l,h in rng.permutation(blocks):
                size=h-l
                if sweep:
                    l+=rng.integers(size//2)
                    h-=rng.integers(size//2)
                left=min(idx[l:h])
                right=8-max(idx[l:h])
                if l not in bounds:
                    left=min(left,1+idx[l]-idx[l-1])
                    right=min(right,1+idx[l-1]-idx[l])
                if h not in bounds:
                    left=min(left,1+idx[h-1]-idx[h])
                    right=min(right,1+idx[h]-idx[h-1])
                shift=np.arange(-left,right+1)
                ids=idx[l:h,None]+shift
                rows=np.arange(l,h)[:,None]
                cc=H[rows,ids].sum(axis=0)
                bb=B[rows,ids].sum(axis=0)
                cc=cov+(cc-cc[left])
                bb=burden+(bb-bb[left])
                j=objective(cc,bb).argmin()
                idx[l:h]+=shift[j]
                cov,burden=cc[j],bb[j]
            for i in rng.permutation(n):
                lo,hi=0,8
                if i not in bounds:
                    lo,hi=idx[i-1]-1,idx[i-1]+1
                if i+1 not in bounds:
                    lo,hi=max(lo,idx[i+1]-1),min(hi,idx[i+1]+1)
                lo=max(0,lo)
                cc=cov+(H[i,lo:hi+1]-H[i,idx[i]])
                bb=burden+(B[i,lo:hi+1]-B[i,idx[i]])
                j=objective(cc,bb).argmin()
                idx[i]=lo+j
                cov,burden=cc[j],bb[j]
        return float(objective(cov,burden)),dict(choice=picks,trim=(idx-4).tolist(),speed=speed)
    best=(float('inf'),None)
    for step in range(100):
        if step%25==0:
            picks=[int(rng.integers(len(w))) for w in c['windows']]
        else:
            picks=current[1]['choice'].copy()
            for j in rng.choice(S,1+step%3,replace=False):
                picks[j]=int(rng.integers(len(c['windows'][j])))
        trial=solve(picks)
        if step%25==0 or trial[0]<current[0]:
            current=trial
        if trial[0]<best[0]:
            best=trial
    return best[1]
