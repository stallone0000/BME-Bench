from phantom import anatomy
import numpy as np

# view count, sector (deg), blank counts, drift, drift pattern, dead fraction,
# spikes, dropped columns, angle jitter, scatter pedestal (known).
PROTOCOLS=[
(4,180,44000,.88,0,.01,.003,0,3,.01),
(6,180,6500,1.35,1,.02,.005,0,2,.04),
(8,180,16000,1.9,2,.045,.01,1,4,.025),
(5,115,21000,1.55,1,.025,.002,0,3,.055),
(7,145,11500,1.10,3,.04,.018,0,4,.06),
(6,180,33000,1.9,0,.09,.005,2,3,.015),
(4,125,9000,1.25,2,.05,.006,0,2,.04),
(8,120,19000,1.55,3,.025,.004,2,1,.035),
(7,180,12000,1.75,1,.015,.026,0,5,.02),
(5,180,24000,1.65,3,.07,.012,1,4,.045),
(8,180,7200,1.25,2,.035,.013,1,3,.065),
(6,135,16000,1.9,3,.06,.01,1,3,.05)]
def rays(vol,theta):
    y,x=np.mgrid[-11.5:12,-11.5:12].reshape(2,-1)
    out=[]
    for a in theta:
        p=19.5+x*np.cos(a)+y*np.sin(a)
        m=np.maximum(1-abs(np.arange(40)[:,None]-p),0.)
        out.append(vol.reshape(24,-1)@m.T)
    return np.array(out)

def translated(y,d):
    return np.array([[np.interp(np.arange(40)-s,np.arange(40),row,left=0,right=0)
                     for s,row in zip(ss,view)] for ss,view in zip(d,y)])

def sample(seed,k,j):
    r=np.random.default_rng([seed,k,j])
    v,span,dose,amp,mode,dead,spike,cols,jitter,bg=PROTOCOLS[k]
    truth,lung,bone,_=anatomy(r,k+j,(j+3*k)%6)
    ang=np.linspace(0,span,v,endpoint=False)
    ang=np.delete(ang,[0,np.argmin(abs(ang-90))])
    theta=np.deg2rad(np.r_[0.,90.,ang+r.uniform(-jitter,jitter,v-2)]).astype('f')
    d=np.zeros((v,24),'f')
    z=np.linspace(-1,1,24)
    for q in range(2,v):
        row=r.uniform(-.7,.7)+r.uniform(-.6,.6)*z
        if mode!=0: row+=.58*np.sin(z*r.uniform(2.5,5)+r.uniform(-3,3))
        if mode>=2: row+=r.choice([-1.,1.])*.78*(z>r.uniform(-.45,.45))
        if mode==3: row+=.17*np.sin(10*z+r.uniform(-3,3))
        d[q]=amp*row/max(.45,max(abs(row)))
    clean=translated(rays(truth,theta),d)
    I=dose*r.uniform(.72,1.28,(v,24,1))
    I[:2]*=2
    I=I.astype('f')
    g=np.float32(bg)
    counts=r.poisson(I*(np.exp(-.183*clean)+g)).astype('f')
    bad=r.random(clean.shape)<spike
    counts[bad]*=np.exp(r.uniform(-1.8,1.3,bad.sum()))
    counts[r.random(clean.shape)<dead]=-1
    for q in range(2,v):
        if cols: counts[q,:,r.choice(np.arange(10,30),cols,replace=False)]=-1
    return dict(angles=theta,blank=I,counts=counts,scatter=np.array(g)),(truth,lung,bone,d)

def score(ref,vol,d):
    truth,lung,bone,move=ref
    diff=vol.astype(float)-truth
    err=abs(diff)*1000
    return np.array([np.mean(err**2)**.5,err[lung].mean(),err[bone].mean(),
                     np.mean(rays(diff,np.deg2rad([13,52,77,103,127,161]))**2)**.5,
                     np.mean((d[2:].astype(float)-move[2:])**2)**.5])
