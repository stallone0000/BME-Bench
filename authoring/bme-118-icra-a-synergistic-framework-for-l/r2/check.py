"""Independent replay of transitions, thermal accounting and metrics under signed excitation."""
import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
import plant
from wbc.runtime import Firmware, LIMIT, RATE
from wbc.cosserat import CosseratRobot

def trial(seed,i):
    plant.SEED=seed
    j=plant.regime[i]
    random=np.random.default_rng(plant.REPLAY.get(i,seed)+713*i)
    weight=.21 if j==3 else random.uniform(.04,.17)
    g=np.ones(9)
    b=np.zeros(9)
    wires=[1,2,4,5,7,8]
    g[wires]=random.uniform(.91,1.09,6)
    b[wires]=random.uniform(.06,.27,6)
    if j==1:b[wires]=[.27,.06,.24,.26,.16,.22]
    random.uniform(.4,.8,9)
    random.uniform(-1,1,(14,9))
    random.normal(0,.105,(14,3,3))
    phase=random.uniform(0,2*np.pi,4)[1]
    model=CosseratRobot.real()
    servo=Firmware()
    def pose(k,q):
        angle=phase+.11*k
        xy=np.array([np.cos(angle),np.sin(1.3*angle)])*(.012 if j==4 else .018)
        xy+=.004 if k//19%2==0 else -.004
        model.set_loads([*xy,-weight],[0,0,-1])
        return 1000*model.shape(q/1000)[0]
    p=pose(0,np.zeros(9))
    c=l=e=z=m=d1=d2=np.zeros(9)
    T=H=D=W=np.zeros(2)
    a=r=np.zeros((2,3))
    scores=[]
    peak=[]
    signature=[]
    def exchange(f):
        nonlocal c,l,e,z,m,d1,d2,a,r,T,H,D,W,p
        np.testing.assert_allclose(f.encoder,e,atol=1e-11,rtol=0)
        np.testing.assert_allclose(f.command,c,atol=1e-11,rtol=0)
        assert (f.goals==f.goals[0]).all() and (f.zones==f.zones[0]).all()
        if f.k==0: signature.extend([f.bench_q,f.bench_xyz,f.response])
        signature.extend([f.goals,f.sleeves,f.zones,f.markers,f.axis])
        B=f.prior
        drive=servo.drive(f,B)
        desired=.18*RATE*np.sin(.53*f.k+np.arange(9))
        trim=desired-drive
        d=trim+drive
        l=.52*l+.48*c
        c=c+d
        e=e+f.response*(l-e)
        z=np.maximum(e-b,np.minimum(e+b,z))
        m=.86*m+.14*e
        x=e-m
        q=g*(e+.55*(z-e))
        q[wires]-=.145*x[wires]
        q[4]+=.21*e[2]-.027*x[0]
        q[5]+=-.21*e[1]+.020*x[0]
        q[7]+=-.24*e[5]-.11*e[1]+.025*x[3]
        q[8]+=.24*e[4]-.11*e[2]-.028*x[3]
        for h in (0,1):
            q[3*h]-=.12*np.clip(r[h,2],-3,3)+.62*T[h]+.006*min(80,D[h])
            q[3*h+1:3*h+3]-=.035*np.clip(r[h,:2],-3,3)
        post=pose(f.k+1,q)
        r=post[10:21:10]-f.sleeves-a
        a=a+.16*r
        loss=np.einsum('ij,ij->i',r,r)
        W=W+loss
        raw=[]
        for x,y,zz,radius in f.zones[0]:
            edge=np.diff(post,axis=0)
            offsets=post[:-1]-[x,y,zz]
            norms=np.linalg.norm(edge,axis=1)
            dirs=edge/norms[:,None]
            along=np.maximum(0,np.minimum(norms,-(offsets*dirs).sum(axis=1)))
            raw.append(np.linalg.norm(offsets+dirs*along[:,None],axis=1).min()-radius)
        gap=np.array(raw)
        H=H+.29*(np.exp((8-gap.clip(min=0))/3)+.105*loss-H)
        T=np.array([[.8,.02],[.02,.8]])@T+.18*H
        D=D+((T-.55).clip(min=0)/.45)**2
        peak.append([max(abs(trim)/RATE)/1.02,max(abs(d)/(.76*RATE)),max(abs(c)/(.87*LIMIT)),max(D),max(.035*D-gap),max(W),0])
        if f.k>=18:
            ray=post[30]-post[25]
            scores.append([np.linalg.norm(B[1:]-p[1:])**2/30,np.linalg.norm(post[-1]-f.goals[0])**2,
                sum(loss)/2,np.linalg.norm((d-2*d1+d2)/RATE)**2/9,T@T/2,
                np.linalg.norm(30*(ray/np.linalg.norm(ray)-f.axis))**2])
        d1,d2,p=d,d1,post
        return B,drive,trim
    actual,peaks=plant.simulate(i,exchange)
    np.testing.assert_allclose(scores,actual,atol=1e-7,rtol=1e-8)
    np.testing.assert_allclose(np.max(peak,axis=0),peaks,atol=1e-7,rtol=1e-8)
    return signature,len(scores)
base=plant.SEED
changed=set()
for i in range(14):
    first,n=trial(base,i)
    second,m=trial(int(sys.argv[1]),i)
    assert n==m
    equal=[np.array_equal(x,y,equal_nan=True) for x,y in zip(first,second)]
    assert all(equal) if i in plant.REPLAY else (not any(equal[:3]) and not any(equal[3:]))
    if not all(equal): changed.add(plant.regime[i])
    print(i,n,'fixed' if all(equal) else 'fresh')
assert changed==set(range(6))
print('All scores, actuator maxima, accumulated maxima, minimum buffered gap and encoder trajectories agree.')
