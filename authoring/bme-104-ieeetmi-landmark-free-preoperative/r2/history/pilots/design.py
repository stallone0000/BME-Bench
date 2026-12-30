from pathlib import Path
task=Path('tasks')/Path(__file__).resolve().parents[1].name
base=Path('easy-pool')/(task.name+'__round-1')
s=(base/'tests/views.py').read_text().replace('names =', 'SEED = 947263\nSTEPS = 7\nnames =').replace('e<2','e<3')
s=s[:s.index('def patient(')]
s+="""
def patient(g,j):
    # Rejection uses only physical and acquisition conditions, never an estimator.
    for attempt in range(100):
        series = generate(np.random.default_rng([SEED,g,j,attempt]),g,j)
        if series is not None:
            return series
    raise RuntimeError('no valid series')

def generate(rng,g,j):
"""+(base/'tests/views.py').read_text().split('    rng = np.random.default_rng(718407+113*g+j)\n')[1].split('    G = uniform')[0]
s+="""
    G = uniform(-.70,.70,(6,3))
    phi = uniform(-np.pi,np.pi)
    loads = phi+np.array([0,np.pi/2+uniform(-.22,.22),uniform(-3,3),
                          .6,3.74,-.82,2.84])
    loads = np.column_stack([np.cos(loads),np.sin(loads)])
    loads[2] *= .23
    loads[3:] *= 1.24 if g>=4 else 1.02
    pressure = uniform(-.64,.64,STEPS)
    pressure[:2] *= .25
    pressure[2] = 1.
    k = np.array([[uniform(202,219),0,uniform(85,95)],[0,uniform(202,219),uniform(62,70)],[0,0,1]])
    u,h = (xx-k[0,2])/90,(yy-k[1,2])/66
    b = np.stack([u+.18*np.sin(12*u),h+.18*np.sin(11*h),u*h+.12*np.cos(9*(u-h)),
                  u*u+h*h+.16*np.sin(10*(u+h))],2).reshape(-1,4)
    mem = np.zeros(22)
    drag = np.zeros(3)
    series, probes = [], []
    for e,load in enumerate(loads):
        # Midpoint command, velocity of the bulk modes and delayed shear.
        rate = uniform(-.50,.50,3)
        front = unit(uniform(-1,1,16))*2.05
        if abs(front).max()>1.10:
            return
        drive = np.r_[load,pressure[e]] + .56*rate + .92*drag + .24*np.tanh(front[:3])
        if e<3:
            probes.append(drive)
            if e==2 and np.linalg.svd(probes,compute_uv=False)[-1]<.58:
                return
        force = G@drive + .42*np.tanh(front[3:9]-mem[16:])
        bed = force.copy()
        for _ in range(10):
            bed -= (bed+.24*bed**3-force)/(1+.72*bed**2)
        c = np.r_[front,bed]
        X = v+B@(c+.65*mem)+.055*np.sin(6*m+uniform(-3,3,3))
        mem = a*mem+(1-a)*c
        drag = .74*drag+.26*rate
        r = Rotation.from_euler('ZYX',[uniform(-3.14,3.14),(-1 if e<3 else 1)*uniform(.68,.88),uniform(-.20,.20)]).as_matrix()
        t = np.array([uniform(-12,12),uniform(-10,10),uniform(218,241)])
        if g in (3,5): t[1] += (-1)**e*14
        p = X@r.T+t
        if not geometry(v,p,f,r,edges):
            return
        _,clean_i,clean_w,_ = render(p,f,k)
        omega = unit(rng.normal(size=3))*uniform(.009,.022)
        vel = unit(rng.normal(size=3))*uniform(.85,1.75)
        s = [1.4,.7][e%2] if g in (1,5) else uniform(.72,1.38)
        gamma = uniform(.009,.020)*rng.choice([-1,1])
        polarity = rng.choice([-1,1])
        line = (np.arange(132)%2*2-1)*polarity
        mask = np.zeros_like(xx,bool)
        D = np.zeros_like(xx,float)
        samples,features,records = [],[],[]
        tool_center = uniform(-39,39)
        for tau in (-1,1):
            rt = Rotation.from_rotvec(tau*omega).as_matrix()@r
            pt = (X+tau*(bulk[:,:,:3]@rate))@rt.T+t+tau*vel
            if not geometry(v,pt,f,rt,edges):
                return
            pixel,i,w,depth = render(pt,f,k)
            visible = line[pixel//180]==tau
            if e>=3:
                visible &= (x[i]>=-.42).all(1)
            tool = (pixel%180-90)*.68+pixel//180-66
            visible &= abs(tool-tool_center) > [3,4,12,5,5,9][g]
            mask.flat[pixel[visible]] = True
            keep = np.flatnonzero(visible & (rng.random(len(i))>[.09,.12,.23,.1,.14,.24][g]))
            L = len(keep)
            if L<1600:
                return
            spike = rng.permutation(L)<int(L*[.12,.2,.15,.14,.13,.2][g])
            noise = rng.normal(0,.018,L)
            if abs(noise[~spike].mean())>.002 or abs(noise).max()>.15:
                return
            beta = uniform(-.84,.84,4)
            D.flat[pixel[keep]] = (depth[keep]+b[pixel[keep]]@beta+noise+spike*uniform(-18,18,L))/(s*np.exp(tau*gamma))
            sample = rng.choice(L,400,replace=False)
            hit = keep[sample]
            good = rng.permutation(400)<[308,274,268,286,272,227][g]
            dst = unit(interp(src,i[hit],w[hit]))
            dst[~good] = src[rng.integers(n,size=(~good).sum())]
            features.append(unit(dst+rng.normal(0,.023,dst.shape)))
            samples.append(pixel[hit])
            reliable = hit[good & ~spike[sample]]
            bounds = reference(v,m,B,e,rt,pt,i[reliable],w[reliable],b[pixel[reliable]])
            if len(reliable)<150 or bounds[0]<1.5 or bounds[1]<.0005:
                return
            records.append((pt,rt,beta,len(reliable),bounds))
        order = rng.permutation(800)
        sample = np.searchsorted(np.flatnonzero(D),np.concatenate(samples)[order])
        raw = dict(V=v,material=m,F=f,K=k,mask=mask,depth=D,sample=sample,src=src,dst=np.vstack(features)[order],
                   bulk=bulk,local=local,gate=gate,epoch=np.array(e),load=load,retention=a,
                   pressure=np.array(pressure[e]),line=line)
        diag = (records,c,rate,gamma,r,t,G)
        series.append((raw,(X,p,s,clean_i,clean_w,edges,diag)))
    return series

def errors("""+(base/'tests/views.py').read_text().split('def errors(')[1]
(task/'tests/views.py').write_text(s)
s=(base/'tests/grade.py').read_text().replace('limits, errors','limits, errors, STEPS').replace('range(5)','range(STEPS)').replace('slice(15*g,15*g+15)','slice(3*STEPS*g,3*STEPS*(g+1))').replace('slice(h*5,h*5+5)','slice(h*STEPS,(h+1)*STEPS)')
(task/'tests/grade.py').write_text(s)
s=(base/'tests/worker.py').read_text().replace('range(5)','range(7)')
(task/'tests/worker.py').write_text(s)
