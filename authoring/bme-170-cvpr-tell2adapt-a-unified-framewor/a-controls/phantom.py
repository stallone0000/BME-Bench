"""Tracked short-axis slab, three slice-profile mixtures and magnitude readout."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr

# noise, blur, leakage, shading, dropout width, papillary, regional dysfunction, coarse error
REGIMES = {
    'slice_leakage': (6.8, 1.02, .222, .18, .66, .40, .36, 1.05),
    'low_snr': (11.8, 1.08, .147, .21, .68, .40, .31, 1.00),
    'band_loss': (7.8, 1.02, .165, .20, 1.13, .44, .35, 1.20),
    'papillary_bias': (8.0, 1.04, .166, .33, .64, .91, .31, 1.08),
    'regional_stunning': (8.0, 1.08, .170, .18, .67, .40, .81, 1.10),
    'mixed': (9.3, 1.19, .186, .26, .88, .64, .52, 1.19),
}
N=72
theta=np.arange(N)*2*np.pi/N

def interp(a,phi):
    s=phi*(len(a)/(2*np.pi))
    j=np.floor(s).astype(int)
    return a[j%len(a)]*(1-(s-j))+a[(j+1)%len(a)]*(s-j)

def phantom(name,seed):
    noise,blur,leak,shade,width,pap,scar,err=REGIMES[name]
    rng=np.random.default_rng(seed)
    U=rng.uniform
    T,H,W=12,76,144
    t=np.arange(T)*2*np.pi/T+U(-np.pi,np.pi)
    period=U(.81,1.02)
    spacing=U(1.38,1.68)
    lab=np.zeros((3,T,H,W),np.uint8)
    img=np.zeros_like(lab,float)
    prob=np.empty((3,T,2,H,W),np.float32)
    side=rng.integers(2)
    y0,x0=np.indices((H,W//2))
    a=np.arange(360)*2*np.pi/360
    z=np.arange(-1,2)[:,None,None]
    q=t[None,:,None]
    contraction=.5-.5*np.cos(q+.27*np.sin(q))
    depth=U(7.5,9)*(1-U(.10,.158)*contraction.ravel())
    L=leak+U(-.009,.009,(2,1))+.014*np.sin(t+U(-3,3,(2,1)))
    mixing=np.tile(np.eye(3),(T,1,1))
    for j in range(2):
        h=np.eye(3)[j]-np.eye(3)[j+1]
        mixing-=L[j,:,None,None]*np.outer(h,h)
    for j in range(2):
        true=j==side
        roi=slice(j*72,(j+1)*72)
        ang,abn,ori,dark,light=U(0,2*np.pi,5)
        # Taper, torsion, regional delay, local loss of contractility
        b=a-z*(U(.04,.09)+.073*contraction)
        zone=np.exp(3.4*(np.cos(b-abn)-1))
        ref=U(15.6,16.9)+z*U(1.1,1.65)-.24*z*z+U(1.1,1.65)*np.cos(2*(b-ang))
        ref=ref+.64*np.cos(3*(b-ori))+.30*np.cos(5*(b-dark))
        squeeze=(.5-.5*np.cos(q+.27*np.sin(q)+.13*z+.23*zone))
        inner=ref-U(4.,4.65)*squeeze*(1-scar*zone)+.45*np.sin(2*b+q)
        wall=U(5.1,5.9)+.73*np.cos(2*b+ori)+.39*np.sin(3*b-light)-.28*z
        wall=wall+1.25*squeeze*(1-1.6*scar*zone)-.92*scar*zone+.24*np.sin(2*b-q)
        # Enforce incompressibility by adjusting the transmural expansion.
        C=(2*inner*wall).mean((0,2))
        B=(wall**2).mean((0,2))
        area=np.max((B+C)*depth)/depth
        scale=2*area/(C+np.sqrt(C*C+4*area*B))
        outer=inner+scale[None,:,None]*wall
        cy=U(36,39)+2.6*np.sin(q+ori)+.42*np.cos(2*q)+z*(U(1.6,3.)+.45*np.sin(q))
        cx=U(34,37)+2.3*np.cos(q+ang)+.55*np.sin(2*q)+z*(U(-2.9,-1.3)+.52*np.cos(q))
        if true:
            truth=(cy.reshape(-1),cx.reshape(-1)+72*j,inner.reshape(-1,360),outer.reshape(-1,360))
        def drift():
            field=gaussian_filter(rng.normal(size=inner.shape),(0,.93,17),mode='wrap')
            return err*(rng.normal(0,.68,(3,T,1))+1.02*field/field.std()+.72*np.sin(2*b+U(0,6.28)))
        di,do=drift(),drift()
        coarse1=np.maximum(5,inner+di)
        coarse2=np.maximum(coarse1+2.45,outer+.24*di+.86*do)
        start=rng.integers(T)
        favored=rng.integers(3)
        gain=U(.94,1.04)
        blood,muscle,fat=U(149,166),U(53,65),U(115,134)
        for s in range(3):
            for k in range(T):
                y,x=y0-cy[s,k,0],x0-cx[s,k,0]
                r=np.hypot(y,x)
                phi=np.arctan2(y,x)
                def dist(surface):
                    return r-interp(surface[s,k],phi)
                di,do=dist(inner),dist(outer)
                li,lo=dist(coarse1),dist(coarse2)
                lab[s,k,:,roi]=np.where(li<0,1,np.where(lo<0,2,0))
                good=true!=((k-start-3*s)%T < (8 if s==favored else 1))
                for m,(offset,spread) in enumerate([(.986,.002),(.968,.0035)]):
                    peak=offset+rng.normal(0,spread)
                    if not good:
                        peak=1.008 if rng.random()<.5 else peak-U(.030,.046)
                    d=li if m==0 else np.maximum(-li,lo)
                    conf=peak-.031*np.exp(-np.abs(d)/.72)+rng.normal(0,.003,r.shape)
                    prob[s,k,m,:,roi]=np.where(d<0,np.clip(conf,0,1),.01+.45*np.exp(-np.abs(d)/1.2))
                sigma=blur*(1+.11*np.cos(2*phi+ang)+.05*np.sin(t[k]))
                ac,av=ndtr(-di/sigma),ndtr(-do/sigma)
                outside=fat+6*np.cos(3*phi+ori)
                inside=blood+6*np.sin(phi+t[k])
                for off in [0,2.27]:
                    inside-=pap*70*np.exp(16*(np.cos(phi-light-off-.12*np.sin(t[k]))-1)-.16*(di+2.75)**2)
                plane=outside*(1-av)+muscle*(av-ac)+inside*ac
                # Moving bSSFP band, most severe in the middle plane.
                dphi=np.arccos(np.cos(phi-dark-.32*np.cos(t[k])-1.9*(s-1)))
                band=ndtr((width-dphi)/.12)*(.98 if s==1 else .43)
                plane=plane*(1-band)+band*(muscle+7)
                B1=gain*(1+shade*(x*np.cos(ori)+y*np.sin(ori))/34+.05*np.sin(t[k]))
                img[s,k,:,roi]=plane*B1
    img+=gaussian_filter(rng.normal(0,16,img.shape),(0,.5,1.35,1.35),mode='wrap')
    img=np.einsum('tij,jthw->ithw',mixing,img)
    img=np.hypot(img+rng.normal(0,noise,img.shape),rng.normal(0,noise,img.shape))
    img=np.clip(np.rint(img),0,255).astype('u1')
    return (img.reshape(-1,H,W),lab.reshape(-1,H,W),prob.reshape(-1,2,H,W),
            spacing,period/T,mixing,depth),truth

def reference(truth,centers):
    cy,cx,inner,outer=truth
    offsets=centers-np.stack([cy,cx],1)
    if np.max(np.linalg.norm(offsets,axis=1))>6:
        raise ValueError('wrong ventricular track')
    dy,dx=offsets.T[:,:,None]
    target=np.empty((len(cy),2,N))
    for m,surface in enumerate((inner,outer)):
        lo=np.zeros_like(target[:,0])
        hi=lo+35
        for _ in range(25):
            r=.5*(lo+hi)
            y,x=dy+r*np.sin(theta),dx+r*np.cos(theta)
            u=np.arctan2(y,x)*180/np.pi
            i=np.floor(u).astype(int)
            v=np.arange(len(u))[:,None]
            inside=np.hypot(y,x)<(surface[v,i%360]*(1-(u-i))+surface[v,(i+1)%360]*(u-i))
            lo,hi=np.where(inside,r,lo),np.where(inside,hi,r)
        target[:,m]=.5*(lo+hi)
    return target
