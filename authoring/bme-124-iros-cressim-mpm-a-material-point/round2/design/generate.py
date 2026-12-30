from pathlib import Path
import numpy as np, subprocess
import sys
out=Path('/study/pool')
out.mkdir(parents=True,exist_ok=True)
def fmt(v):
    return ' '.join('%.9g'%x for x in np.ravel(v))+'\n'
def run(program,params):
    ans=subprocess.check_output(['./solver'],input=(program+fmt(params)).encode())
    return np.fromstring(ans.decode(),sep=' ')
lo=np.array([1]*4+[.10]*2+[1.18]*2+[.025]*2)
hi=np.array([4]*4+[.72]*2+[1.98]*2+[.36]*2)
for index in range(int(sys.argv[1]),int(sys.argv[2])):
    i=index%12
    rng=np.random.default_rng(37940137+index*115)
    h=1.18+.055*(i%6)
    dt=.057+.002*(i%4)
    tau=[.32,.67,1.23,.48][i%4]
    theta=lo+(hi-lo)*rng.uniform(.055,.945,10)
    # Vary contrast, contact and inertia independently
    theta[[i%4,(i+1)%4]]=[1.14+.11*(i%3),3.8-.19*(i%4)]
    theta[8+i%2]=.047+.019*(i%5)
    theta[4+i%2]=.61+.02*(i%5)
    if i in [2,6,10]: theta[6:8]=[1.87,1.89]
    dims=np.array([[10,6,10],[12,6,8],[9,8,10],[11,7,9]][i%4])
    count=int(dims.prod())
    cells=np.indices(dims).reshape(3,-1).T
    x=(cells-(dims-1)/2)*.51+rng.uniform(-.065,.065,(count,3))
    if i%3==1: x[:,1]+=.23*np.cos(1.2*x[:,0])
    if i%3==2: x[:,0]+=.26*x[:,2]
    reg=2*(x[:,0]+.18*x[:,2]*(-1)**i>0)+(x[:,2]+.16*x[:,1]>0)
    mark=np.hstack([rng.choice(np.flatnonzero((reg==k)&(np.abs(x[:,0])<2)),6,replace=False) for k in range(4)])
    m=len(mark)
    center=7.5+rng.uniform(-.32,.32,3)
    vol=(h*.51)**3
    seed=''.join(fmt([*pos,vol*(1+.03*(k-1.5)),vol,k]) for pos,k in zip((x+center)*h,reg))
    def make(test):
        T=(58 if test else 48)+4*(i%3)
        lines=[fmt([count,m,T,h,dt,tau]),seed,fmt(mark)]
        R=(2.85+.17*(i%5))*h
        oc=center*h+np.array([-R+.5*h,(-1)**test*(.33+.17*(i%3))*h,.17*h])
        lc=center*h+np.array([0,(-1)**test*(-.4+.15*(i%4))*h,(-1)**i*.26*h])
        masses=np.array([[28,15],[10,24],[48,9],[17,12],[8,11],[30,42]][i%6])
        phase=rng.uniform(-3,3,(2,6))
        freq=rng.uniform(1,3.6,(2,6))
        drift=0
        for k in range(T):
            u=k/T
            signal=np.sin(phase+2*np.pi*freq*u)+.48*np.cos(phase*2+2*np.pi*u*(freq+3))
            signal+=.5*np.tanh((u-.52)*60)*np.cos(phase)
            speed=(.12+.018*(i%4))*(1.32 if test else 1.)
            v=signal[:,:3]*speed
            w=signal[:,3:]*speed*.21
            for j,c in enumerate([oc,lc]):
                inertia=masses[j]*h**2*(np.array([4,7,4]) if not j else np.array([1,5,5]))
                lines.append(fmt([*c,masses[j],*inertia,*v[j],*w[j]]))
            lines.append(fmt([R,-1.12+.14*np.sin(u*5),1.06+.2*np.cos(u*4)]))
            for b in range(-2,3):
                lines.append(fmt(lc+h*np.array([1.62*b,.38*np.sin(b*1.2+1.4*u+i),.44*np.cos(2*b+drift)+(.45 if test else -.17)*b])))
            oc=oc+v[0]*dt
            lc=lc+v[1]*dt
            drift+=.043
        return ''.join(lines),T
    a,T=make(False)
    b,U=make(True)
    def trace(v,T):
        return v[2:2+T*(12+3*m)].reshape(T,-1)
    raw=run(a,theta)
    forecast=run(b,theta)
    probe=run(b,(lo+hi)*.5)
    y=trace(raw,T)
    # scale in instrument units fixed within acquisition
    sig=np.array(([.009]*3+[.032]*3)*2+[.00085]*(3*m))*(.8+.12*(i%4))
    noise=rng.normal(size=y.shape)
    z=y.copy()
    for j in range(2):
        lag=[-2,1,0,2,-1][(i+3*j)%5]
        g=slice(6*j,6*j+6)
        z[:,g]=np.roll(y[:,g],lag,axis=0)
        if lag: z[:lag if lag>0 else 0,g]=np.nan
        if lag<0: z[lag:,g]=np.nan
        noise[:,g]+=rng.uniform(-7,7,6)+np.linspace(-1,1,T)[:,None]*rng.uniform(-6,6,6)
        start=rng.integers(4,T-9)
        z[start:start+3+i%5,g]=np.nan
        # Gain compression and cross-axis pickup around high loads.
        load=np.linalg.norm(np.nan_to_num(z[:,g])/sig[g],axis=1)
        ranked=np.argsort(load*rng.uniform(.5,1.5,T),kind="stable")
        for k in ranked[-(9+i%4):]:
            z[k,g]*=rng.uniform(.52,.87)
            noise[k,g]+=rng.normal(size=6)*rng.uniform(3,12)
    # registration drift shared by every visible marker
    common=np.zeros(3)
    for k in range(T):
        common=.65*common+rng.normal(size=3)*[4,7,10][i%3]
        noise[k,12:]+=np.tile(common,m)
        lost=rng.choice(m,4+(k+i)%6,replace=False)
        for j in lost: z[k,12+3*j:15+3*j]=np.nan
        # A fraction of patches lock onto slower stationary background.
        for j in rng.choice(m,5+i%3,replace=False):
            z[k,12+3*j:15+3*j]*=rng.uniform(.2,.65)
            noise[k,12+3*j:15+3*j]+=rng.normal(size=3)*rng.uniform(6,21)
    z+=sig*noise
    z[np.isnan(z)]=-999
    (out/f'{index}.fit').write_text(a+fmt(sig)+fmt(z))
    (out/f'{index}.move').write_text(b)
    np.save(out/f'{index}.npy',np.r_[theta,forecast,probe])
    np.save(out/f'{index}.clean',y)
    print(index,theta.round(2),forecast[:2].round(3),np.std(y[:,:12],axis=0).round(3),round(np.std(y[:,12:]),4))
