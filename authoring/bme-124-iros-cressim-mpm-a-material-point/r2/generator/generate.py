import os
import math as m, random, subprocess, json
lo=[1]*4+[.1]*2+[1.18]*2+[.025]*2
hi=[4]*4+[.72]*2+[1.98]*2+[.36]*2
def line(a):return ' '.join(map(str,a))+'\n'
def drive(replay):
    n=([36,44,53,62,71,80][g] if replay else T)
    dt=(.046+.004*g if replay else .074)
    text=line([512,24,n,h,dt,tau])+seeds
    for k in range(n):
        u=2*m.pi*k/n
        # Sweep both centerlines across the layered bed.
        y=7.5+.8*m.sin(2*u+i)+.21*m.sin(11*u)
        x=7.4+.8*m.cos(3*u)+.18*m.cos(9*u)
        z=7.6+.85*m.sin(u+.4*i)
        if replay:x,y=15-y,15-x
        for j,center in enumerate(([x-3.15,y,z],[x,15-y,z])):
            mass=(15+5*g if replay else 47+6*m.sin(u+j))
            inertia=(88+29*g if replay else 420)
            def twist(speed):
                a=[(protocol if replay else R).uniform(-1,1)+.45*m.sin(u*(2+c)+i+2*j+c) for c in range(3)]
                if replay:speed*=U(.98,1.02)
                return [speed*v/max(.85,m.hypot(*a)) for v in a]
            text+=line([*(v*h for v in center),mass,inertia,inertia*1.2,inertia*.9,
                        *twist(.77 if replay else 1.01),*twist(.16 if replay else .22)])
        text+=line([3.15*h,-1.34,1.34])
        a=.23*m.sin(u)+(.74 if replay else .12*g)
        for l in range(-2,3):
            text+=line([(x+1.94*l*m.cos(a))*h,(15-y+.32*m.sin(l+u))*h,(z+1.94*l*m.sin(a))*h])
    return text
def run(program,p):
    x=list(map(float,subprocess.check_output(['./bench'],input=(program+line(p)).encode()).split()))
    assert .65<=x[0]<=x[1]<=1.45,(i,x[:2])
    return x
def acquire(raw,optical):
    sigma=([.00027]*3+[.00096]*3)*2+[.00017]*72
    sigma=[s*(.8+.12*r) for s in sigma]
    rows=[raw[2+84*k:86+84*k] for k in range(T)]+[[0]*84]
    for k in range(T):rows[k][12:]=optical[14+84*k:86+84*k]
    for t,b in enumerate(bank):
        rho=[.12,.47][b]
        for c in range(12):rows[t][c]=(1-rho)*rows[t][c]+rho*rows[t-1][c]
    def mix(t,c,f):return (1-f)*rows[t][c]+f*rows[t-1][c]
    data=[[-999]*84 for _ in range(T)]
    delay=[-2,-1,0,1,2][i%5]
    good=[]; bad=set()
    for j,d in enumerate([delay,-delay]):
        length=R.randint(3,7)
        starts=[k for k in range(4,T-9) if not j or set(range(k-d,k-d+length))<=good[0]]
        start=R.choice(starts)
        good.append({t for t in range(T) if 0<=t+d<T and not start<=t+d<start+length})
    assert len(set.union(*good))==T
    for j,d in enumerate([delay,-delay]):
        channels=range(6*j,6*j+6)
        drift=[(U(-7,7),U(-6,6)) for c in channels]
        rank=sorted(((U(.5,1.5)*m.hypot(*(mix(t,c,phase[t])/sigma[c] for c in channels)),t)
                     for t in sorted((good[0]&good[1])-bad)),reverse=True)
        assert len(rank)>=9+r
        bad.update(t for _,t in rank[:9+r])
        for t in sorted(good[j]):
            k=t+d
            corrupt=t in dict((t,1) for _,t in rank[:9+r])
            f,gain,scale=(.5-phase[t],U(.98,.998),U(8,16)) if corrupt else (phase[t],1,0)
            for c,(a,b) in zip(channels,drift):
                data[k][c]=gain*mix(t,c,f)+sigma[c]*(a+b*(2*k/(T-1)-1)+G()+scale*G())
    offset=[0]*3
    for k in range(T):
        offset=[.65*v+(4+3*(i//4))*G() for v in offset]
        locked=R.sample(range(24),5+i//4)
        for j in R.sample(range(24),9-(k+i)%5):
            gain,scale=(U(.2,.65),U(6,21)) if j in locked else (1,0)
            for l in range(3):
                c=12+3*j+l
                data[k][c]=gain*mix(k,c,phase[k])+sigma[c]*(offset[l]+G()+scale*G())
                data[k][c]=(data[k][c]+.0025)%.005-.0025
    return line(sigma)+''.join(map(line,data))
for i in range(12):
    protocol=random.Random(761248+i)
    R=random.Random(int(os.getenv("PANEL_SEED","912806"))+i)
    U=R.uniform
    def G():return R.gauss(0,1)
    T=48+4*(i//4); r=i%4; g=i%6
    h=1.38+.04*g; tau=[.24,.38,.55,.73,.92,1.12][g]
    seedrows=[]; groups=[[] for _ in range(4)]
    for idx in range(512):
        q=[idx%8,idx//8%8,idx//64]
        region=q[g%3]//2
        groups[region].append(idx)
        volume=h**3*protocol.uniform(.92,1.08)*U(.995,1.005)
        seedrows.append(line([*((4+c+protocol.uniform(-.17,.17)+U(-.006,.006))*h for c in q),volume,volume,region]))
    seeds=''.join(seedrows)+line(sum([protocol.sample(group,6) for group in groups],[]))
    target=[a+(b-a)*(protocol.uniform(.19,.81)+U(-.008,.008)) for a,b in zip(lo,hi)]
    factor=.8+.085*(i%6)
    optical=[v+protocol.choice([-1,1])*factor*(b-a)*(.014 if c<6 else .0035)
         for c,(v,a,b) in enumerate(zip(target,lo,hi))]
    cal=[v+R.choice([-1,1])*(b-a)*(.065 if c<6 else .024)
         for c,(v,a,b) in enumerate(zip(optical,lo,hi))]
    assert all(a<=v<=b for p in (target,optical,cal) for a,v,b in zip(lo,p,hi))
    phase=[U(.02,.48) for _ in range(T)]
    bank=[]
    b=R.randrange(2)
    while len(bank)<T:
        n=R.choice([n for n in range(3,9) if T-len(bank)-n not in (1,2) and len(bank)+n<=T])
        bank.extend([b]*n)
        b=1-b
    replay=drive(True)
    fit=drive(False)
    fit+=acquire(run(fit,cal),run(fit,optical))
    mid=run(replay,[(a+b)/2 for a,b in zip(lo,hi)])
    truth=run(replay,target)
    print(i,truth[:2],flush=True)
    with open(os.path.join(os.getenv('OUT','/tests'),'%d.json'%i),'w') as f:
        json.dump(dict(fit=fit,replay=replay,mid=mid,truth=truth,phase=phase,bank=bank,target=target,cal=cal,optical=optical),f,allow_nan=False)
