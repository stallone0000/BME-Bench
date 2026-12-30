import numpy as np
from wbc.cosserat import CosseratRobot
from wbc.runtime import Frame, RATE, LIMIT, Firmware

families=['slow_servo','reversal','axial_wave','heavy_load','blind_arc','cross_sweep']
cables=[1,2,4,5,7,8]

def route(e,z,m,g,b):
    z=np.clip(z,e-b,e+b)
    m=.86*m+.14*e
    x=e-m
    q=g*(.45*e+.55*z)
    q[cables]-=.145*x[cables]
    q[4:6]-=.21*np.array([-e[2],e[1]])+x[0]*np.array([.027,-.020])
    q[7:]+= .24*np.array([-e[5],e[4]])-.11*e[1:3]-x[3]*np.array([-.025,.028])
    return q,z,m

def gap(p,centers):
    v=np.diff(p,axis=0)
    h=centers[:,None,:]-p[:-1]
    t=np.clip((v*h).sum(-1)/(v*v).sum(-1),0,1)
    return np.linalg.norm(h-v*t[:,:,None],axis=-1).min(1)

def unit(x):
    return x/np.linalg.norm(x)

def simulate(i,exchange):
    rng=np.random.default_rng(319718+713*i)
    j=i%6
    n=18+[60,82,74,90,100,86][j]
    w=.21 if j==3 else rng.uniform(.04,.17)
    r=CosseratRobot.real(tip_load=(0,0,-w))
    fw=Firmware()
    g,b=np.ones(9),np.zeros(9)
    g[cables]=rng.uniform(.91,1.09,6)
    b[cables]=rng.uniform(.06,.27,6)
    if j==1: b[cables]=[.27,.06,.24,.26,.16,.22]
    response=rng.uniform(.4,.8,9)
    if j==0: response[::2]=.4
    else: response[::4]=.8
    bench=rng.uniform(-1,1,(14,9))*np.tile([7,4,4],3)
    u=g*(.45*bench+.55*np.clip(0,bench-b,bench+b))
    xyz=r.shape(u*.001)[:,10::10]*1000+rng.normal(0,.105,(14,3,3))
    phase=rng.uniform(0,6.28,3)
    def solve(q,k):
        a=.11*k+phase[1]
        force=(.012 if j==4 else .018)*np.array([np.cos(a),np.sin(1.3*a)])+.006*(-1)**(k//16)
        r.set_loads((*force,-w),(0,0,-1))
        return r.shape(q*.001)[0]*1000
    p=solve(np.zeros(9),0)
    c=e=z=m=prev=np.zeros(9)
    T=D=np.zeros(2)
    scores=[]
    peaks=np.zeros(5); peaks[4]=-np.inf
    for k in range(n):
        t=k-18
        a=phase[0]+(.163 if j==1 else .139)*t
        scale=min(1,(k+1)/13)
        scale=scale**2*(3-2*scale)
        L=(4.4 if j==2 else 3.65)*np.sin(.119*t+phase[1])
        y=np.sin(a)*(1.24 if j==1 else 1.42)
        x=1.48*np.cos(a)
        target=scale*np.array([L,x,y,-.4*L,.53*y,-.46*x,.67*L,-.56*x,.62*y])
        ref=solve(target,0)
        axis=unit(ref[30]-ref[25])
        centers=[]
        for h in range(2):
            v=.065*k+phase[2]+h*np.pi
            s=int(16+(5 if j==5 else 2)*np.sin(v))
            normal=unit(np.cross(ref[s+1]-ref[s-1],[np.cos(v),np.sin(v),0]))
            centers.append(ref[s]+(16.4+.55*np.sin(v*2))*normal)
        centers=np.array(centers)
        zones=np.c_[centers,gap(ref,centers)-9.15-.6*np.cos([v,v+np.pi])]
        marks=p[10::10]+rng.normal(size=(3,3))*np.array([[.17],[.20],[.33]])
        if k%13<4: marks[0]=np.nan
        if k%17<5: marks[1]=np.nan
        if j==4 and k%18<8: marks[:2]=np.nan
        f=Frame(k,c,e,response,w,marks,fw.predict(e),np.tile(ref[-1],(14,1)),np.tile(zones,(14,1,1)),bench,xyz,axis)
        B,drive,trim=exchange(f)
        if not np.allclose(drive,fw.drive(f,B),rtol=0,atol=1e-10): raise ValueError("firmware mismatch")
        d=drive+trim
        c=c+d
        peaks[:3]=np.maximum(peaks[:3],[max(abs(trim)/(1.02*RATE)),max(abs(d)/RATE),max(abs(c)/LIMIT)])
        if np.any(abs(c)>LIMIT+1e-7) or np.any(abs(d)>RATE+1e-7) or np.any(abs(trim)>1.02*RATE+1e-7):
            raise ValueError('actuation')
        e=e+response*(c-e)
        q,z,m=route(e,z,m,g,b)
        post=solve(q,k+1)
        G=gap(post,centers)-zones[:,3]
        T=.82*T+.18*np.exp((8-np.maximum(0,G))/3)
        D=D+(np.maximum(0,T-.55)/.45)**2
        peaks[3]=max(peaks[3],D.max())
        peaks[4]=max(peaks[4],4-(G-.035*D).min())
        if k>=18:
            scores.append([np.sum((B[1:]-p[1:])**2)/30,np.sum((post[-1]-ref[-1])**2),
                np.mean((d/RATE)**2),np.mean(((d-prev)/RATE)**2),np.mean(T*T),
                900*np.sum((unit(post[30]-post[25])-axis)**2)])
        p,prev=post,d
    return np.array(scores),peaks
