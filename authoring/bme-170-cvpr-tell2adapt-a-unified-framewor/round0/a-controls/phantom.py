"""Analytic short-axis cine with partial volume and magnitude reconstruction."""
import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.special import ndtr

# noise, PSF, shading, low-contrast arc, papillary, ghost, motion, dyskinesia, coarse error
REGIMES = {
 'lateral_shading': (10,1.05,.32,.28,.5,0,2,.15,1),
 'low_snr': (18,1.14,.15,.22,.4,.04,2,.2,1),
 'respiratory_ghost': (11,1.12,.17,.24,.4,.23,3,.15,1),
 'papillary': (11,1,.14,.25,1.25,.04,1,.25,1),
 'epicardial_fade': (10,1.05,.18,.86,.4,.03,2,.2,1),
 'scar_motion': (11,1.05,.16,.4,.6,0,2,.86,1),
 'partial_volume': (12,1.53,.18,.32,.5,.04,2,.3,1),
 'gating_shift': (11,1,.21,.25,.45,.05,4,.4,1.17),
 'overconfident_mimic': (12,1.12,.15,.3,.55,.07,2,.3,1.3),
 'slow_flow': (13,1.15,.17,.45,.95,.07,2,.45,1),
 'focal_thinning': (11,1.1,.21,.37,.6,.06,2,.55,1.05),
 'combined': (14,1.25,.25,.56,.85,.11,3,.5,1.15),
}
N=72
theta=np.arange(N)*2*np.pi/N
def interp(a,phi):
    s=phi*(len(a)/(2*np.pi))
    j=np.floor(s).astype(int)
    return a[j%len(a)]*(1-(s-j))+a[(j+1)%len(a)]*(s-j)

def phantom(name, seed):
    noise,blur,shade,fade,pap,ghost,motion,scar,err=REGIMES[name]
    rng=np.random.default_rng(seed)
    U=rng.uniform
    T,H,W=14,80,152
    period=U(.76,1.08)
    spacing=U(1.35,1.75)
    t=np.arange(T)*2*np.pi/T+U(0,6.28)
    Y,X=np.indices((H,76))
    side=int(rng.integers(2))
    lab=np.zeros((T,H,W),np.uint8)
    img=np.zeros((T,H,W))
    prob=np.zeros((T,2,H,W),np.float32)
    a=np.arange(360)*2*np.pi/360
    for j in range(2):
        true=j==side
        roi=slice(j*76,(j+1)*76)
        q=t+U(-.4,.4)
        contraction=(.5-.5*np.cos(q+.26*np.sin(q)))[:,None]
        ang,abn,ori,dark,light=U(0,2*np.pi,5)
        zone=np.exp(3*(np.cos(a-abn)-1))
        R=U(15.6,17.8)
        wall=U(5.4,6.7)
        if name=='focal_thinning': wall-=.65
        amp=U(4.2,5.5)
        ref=R+U(1,2)*np.cos(2*(a-ang))+.72*np.cos(3*(a-ori))+.32*np.cos(5*(a-dark))
        inner=ref-amp*contraction*(1-scar*zone)+.48*np.sin(2*a+q[:,None])
        thick=wall+.72*np.cos(2*a+ori)+.4*np.sin(3*a-light)
        if name=='focal_thinning': thick-=1.45*zone
        outer=ref+thick-amp*.55*contraction*(1-scar*zone)+.45*np.cos(2*a-q[:,None])
        cy=U(37,42)+motion*np.sin(q+ori)+.57*np.cos(q*2)
        cx=U(35,40)+motion*np.cos(q+ang)+.58*np.sin(q*2)
        if name=='gating_shift': cy+=rng.normal(0,1,T)
        if true:
            truth=(cy,cx+j*76,inner,outer)
        def drift():
            offsets=rng.normal(0,.83,(T,1))
            field=gaussian_filter(rng.normal(size=(T,360)),(.85,15),mode='wrap')
            return err*(offsets+1.15*field/field.std()+.72*np.sin(2*a+U(0,6.28)))
        di,do=drift(),drift()
        coarse1=np.maximum(6,inner+di)
        coarse2=np.maximum(coarse1+2.6,outer+.28*di+.82*do)
        gain=U(.87,1.1)
        blood=U(145,172) if name!='slow_flow' else U(120,138)
        muscle=U(54,70)
        fat=U(111,138)
        start=rng.integers(T)
        for k in range(T):
            y,x=Y-cy[k],X-cx[k]
            r=np.hypot(y,x)
            phi=np.arctan2(y,x)
            dl=r-interp(inner[k],phi)
            de=r-interp(outer[k],phi)
            a1=r-interp(coarse1[k],phi)
            a2=r-interp(coarse2[k],phi)
            l=np.where(a1<0,1,np.where(a2<0,2,0))
            lab[k,:,roi]=l
            transient=(k-start)%T < (4 if name=='overconfident_mimic' else 2)
            good=true!=transient
            for m,(offset,spread) in enumerate([(.986,.003),(.968,.005)]):
                peak=offset+rng.normal(0,spread)
                if not good:
                    deficit=U(.023,.045)
                    saturated=(name=='overconfident_mimic' or (k+start+2*m)%5<3)
                    peak=1.+deficit/5 if saturated else peak-deficit
                dist=a1 if m==0 else np.maximum(-a1,a2)
                conf=peak-.033*np.exp(-np.abs(dist)/.72)+rng.normal(0,.003,r.shape)
                prob[k,m,:,roi]=np.where(dist<0,np.clip(conf,0,1),.01+.45*np.exp(-np.abs(dist)/1.2))
            # Partial-volume fractions, local extracellular contrast loss and dark papillary muscles
            sigma=blur*(1+.13*np.cos(phi*2+ang)+.06*np.sin(q[k]))
            ac=ndtr(-dl/sigma)
            av=ndtr(-de/sigma)
            dropout=np.exp(2.6*(np.cos(phi-dark-.32*np.cos(q[k]))-1))
            outside=fat-(fat-muscle)*fade*dropout+7*np.cos(3*phi+ori)
            inside=blood+6*np.sin(phi+q[k])
            for off in [0,2.27]:
                inside-=pap*70*np.exp(16*(np.cos(phi-light-off-.12*np.sin(q[k]))-1)-.16*(dl+2.75)**2)
            plane=outside*(1-av)+muscle*(av-ac)+inside*ac
            B1=gain*(1+shade*(x*np.cos(ori)+y*np.sin(ori))/34+.05*np.sin(q[k]))
            img[k,:,roi]=plane*B1
    if ghost:
        img=(img+ghost*np.roll(img,12,axis=1))/(1+ghost)
    img+=gaussian_filter(rng.normal(0,22,img.shape),(.5,1.35,1.35),mode='wrap')
    img=np.hypot(img+rng.normal(0,noise,img.shape),rng.normal(0,noise,img.shape))
    img=np.clip(np.rint(img),0,255).astype('u1')
    return (img,lab,prob,spacing,period/T),truth

def reference(truth,centers):
    cy,cx,inner,outer=truth
    offsets=centers-np.stack([cy,cx],1)
    if np.max(np.linalg.norm(offsets,axis=1))>6:
        raise ValueError('wrong ventricular track')
    target=np.empty((len(cy),2,N))
    for k,(dy,dx) in enumerate(offsets):
        for m,surface in enumerate((inner[k],outer[k])):
            lo=np.zeros(N)
            hi=lo+35
            for _ in range(22):
                r=.5*(lo+hi)
                y,x=dy+r*np.sin(theta),dx+r*np.cos(theta)
                inside=np.hypot(y,x)<interp(surface,np.arctan2(y,x))
                lo,hi=np.where(inside,r,lo),np.where(inside,hi,r)
            target[k,m]=.5*(lo+hi)
    return target
