import numpy as np

names = ['bridging','transients','outages','delay','bank','rebound','base','dense','eye','muscle','both','combined']
ordinary = [0.0278, 0.045, 0.0083, 0.0000154]
bank = [0.037, 0.071, 0.0083, 0.0000188]
pickup = [0.0255, 0.045, 0.0087, 0.000014]
combined = [0.042, 0.075, 0.0087, 0.000019]
pooled = [0.0267, 0.0449, 0.00685, 0.00001255]
ordinary = [0.0278, 0.045, 0.0083, 0.0000154]
bank = [0.037, 0.071, 0.009, 0.0000188]
pickup = [0.0255, 0.045, 0.0087, 0.000014]
combined = [0.042, 0.075, 0.0087, 0.0000178]
pooled = [0.0267, 0.0449, 0.0068, 0.00001255]
limits = np.array([ordinary]*4 + [bank] + [ordinary]*3 + [pickup]*3 + [combined, pooled])
grid=np.delete(np.arange(21),3)
edges=np.array([u-v for i,u in enumerate(np.eye(20)) for j,v in enumerate(np.eye(20))
                if grid[j]-grid[i]==7 or (grid[j]-grid[i]==1 and grid[j]%7)])
n=np.arange(1024)
t=n/256
B=np.maximum(0,1-abs(2*t-np.arange(9)[:,None]))

def session(i):
    rng=np.random.default_rng(3141593+997*i)
    normal=rng.standard_normal
    uniform=rng.uniform
    modes=np.linalg.qr(np.column_stack([np.ones(20),normal((20,7))]))[0]
    for j in range(6):
        reset=j in (0,2+i%3)
        if reset:
            while True:
                h=uniform(*((.32,.62) if i in (0,7,11) else (.09,.46)),len(edges))
                H=np.linalg.inv(np.eye(20)+(edges.T*h)@edges)
                if 1.5<=np.linalg.cond(H@modes)<=3.5: break
            delay=uniform(.31 if i==3 else .04,.42,(20,1))
            base=uniform(.82,1.23,20) if i==6 else uniform(.9,1.14,20)
            tail=np.zeros((20,1))
            last=base
        f=np.arange(16,161)[:,None]/4
        spec=(normal((8,len(f)))+1j*normal((8,len(f))))*(4/f.T)**.8
        X=modes@np.fft.irfft(np.pad(spec,((0,0),(16,352))))
        X/=X.std()
        for side in [-1,1]:
            drive=np.exp(-.17*(grid%7-3-2*side)**2)[:,None]
            amp=(.25 if (j%2)*2-1==side else (2 if i==5 else .95))
            X+=modes@(modes.T@drive) * amp * (np.sin(2*np.pi*(10+side)*t)+.6*np.sin(2*np.pi*(21+side)*t))
        rms=uniform(3.9,4.1)
        X*=rms/X.std()
        active=reset & (n%512<128)
        pilot=2.8*active*np.sin(128*np.pi*t)
        U=H@(X+pilot+9*active*np.sin(2*np.pi*(76+2*np.arange(20)[:,None])*t))
        eye=normal(1024)*.5+np.sin(3*np.pi*t)+sum(6*np.exp(-((t-k)/.08)**2) for k in uniform(0,4,4))
        muscle=normal(1024)*(1+3*np.exp(-((t-uniform(.4,3.6))/.45)**2))
        aux=np.array([eye*(3 if i in (8,10,11) else 1),muscle*(3 if i>=9 else 1)])
        V=(1-delay)*U+delay*np.hstack([tail,U[:,:-1]])
        tail=U[:, -1:]
        V+=((normal((20,2,9))*(.26 if i>=8 else .16))@B *aux).sum(1)
        knots=[last]
        for q in (V.reshape(20,8,128)**2).mean(2).T:
            last=.42*last+.58*base*(.6+.69/(1+q/36))
            knots.append(last)
        G=np.array(knots).T@B
        # Choose a dispersed quiet subarray to keep all eight modes observable.
        quiet=min((rng.permutation(20) for _ in range(60)),key=lambda p:np.linalg.cond((H@modes)[p[:12]]))
        sigma=rms*uniform(.12,.135,(20,1))
        sigma[quiet[:12]]=rms*uniform(.015,.0165,(12,1))
        y=G*V+sigma*normal(X.shape)
        width=8 if i in (4,11) else 6
        length=8 if i in (2,11) else 6
        for attempt in range(500):
            valid=abs(y)<18
            for k in range(8):
                start=128*k+rng.integers(5,115)
                valid[:,start:start+length]=False
            for k in range(3):
                start=340*k+rng.integers(0,245)
                group=np.r_[rng.choice(quiet[:12],width//2,False),rng.choice(quiet[12:],width//2,False)]
                valid[group,start:start+90]=False
            valid &= rng.random(X.shape)>.062
            changes=np.flatnonzero(np.diff(np.r_[False,~valid.any(0),False]))
            if .18<=1-valid.mean()<=.26 and np.diff(changes.reshape(-1,2)).max()<=8: break
        else: raise ValueError('mask')
        heavy=i in (1,7,11)
        for k in range(42 if heavy else 30):
            start=rng.integers(1000)
            y[rng.integers(20),start:start+18]+=rng.choice([-1,1])*8*np.exp(-np.arange(18)/10)
        idx=rng.choice(y.size,130 if heavy else 35,False)
        y.flat[idx]+=rng.choice([-14,14],len(idx))
        y[~valid]=0
        yield dict(y=y,valid=valid,modes=modes,pilot=pilot,aux=aux,basis=B,sigma=sigma),X,G
