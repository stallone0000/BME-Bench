"""Deterministic thin-shell phantom factory."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from geometry import camera

# Noise, striping, missing fraction, impulses, ghost weight, obliquity,
# bone thickness, band loss, opening count, hardening
REGIMES = [
 (.38,.20,.06,.04,.25,.10,1.35,0,12,.012),
 (.53,.18,.08,.04,.28,.16,1.26,0,16,.018),
 (.42,.52,.06,.04,.23,.12,1.32,0,11,.021),
 (.41,.16,.21,.06,.34,.14,1.33,0,15,.016),
 (.40,.26,.05,.12,.27,.12,1.27,0,14,.010),
 (.44,.27,.09,.04,.43,.18,1.39,0,13,.017),
 (.46,.20,.08,.05,.30,.35,1.27,0,12,.019),
 (.39,.22,.09,.04,.29,.15,1.04,0,13,.015),
 (.42,.26,.11,.05,.31,.12,1.34,4,12,.012),
 (.44,.28,.10,.06,.32,.22,1.35,0,21,.013),
 (.41,.28,.07,.06,.30,.15,1.30,0,12,.030),
 (.48,.39,.13,.07,.36,.27,1.18,2,16,.023),
]
N,D,K = 40,52,210

def cuda(x):
    return torch.as_tensor(x,dtype=torch.float32, device='cuda')

def phantom(rng, thick, count):
    n = N
    h = torch.arange(n,device='cuda') - (n-1)/2
    x,y,z = torch.meshgrid(h,h,h,indexing='ij')
    abc=cuda(rng.uniform([13.1,14.9,13.2],[14.6,16.3,14.9]))
    xyz = (torch.stack((x,y,z))-cuda(rng.uniform(-.8,.8,(3,1,1,1))))/abc[:,None,None,None]
    x,y,z=xyz
    radius=xyz.norm(dim=0)
    dist=(radius-1+.052*x*y+.06*z*y*y+float(rng.uniform(-.05,.05))*x*z)*14
    width=thick*(1+.14*y-.09*z+.07*torch.cos(6*x))
    # Partial volume cortex, tapered at the basal opening.
    tissue=(.5+.5*width-dist.abs()).clamp(0,1)*(.78+.05*y-.04*x)
    atlas=tissue*((z+.92)*9).clamp(0,1)
    atlas*=((h.abs()<19)[:,None,None] & (h.abs()<19)[None,:,None] & (h.abs()<19)[None,None,:])
    # Localized cortical density modes and paired inner/outer partial volume changes.
    unit=xyz/radius.clamp_min(.1)
    active=atlas>0
    coords=unit[:,active]
    def centers(k):
        j=torch.arange(k,device='cuda')
        w=1-1.88*(j+.5)/k
        t=j*2.39996323+float(rng.uniform(0,6.28))
        return torch.stack((torch.cos(t)*(1-w*w).sqrt(),torch.sin(t)*(1-w*w).sqrt(),w),1)
    smooth=torch.exp(8*((centers(18)@coords)-1))
    wall=torch.exp(5*((centers(10)@coords)-1))*dist[active].clamp(-1,1)
    poles=centers(5)
    horizontal=F.normalize(torch.stack((-poles[:,1],poles[:,0],torch.zeros_like(poles[:,0])),1))
    vertical=torch.linalg.cross(poles,horizontal)
    theta=cuda(rng.uniform(0,math.pi,(5,1)))
    tangent=horizontal*theta.cos()+vertical*theta.sin()
    normal=torch.linalg.cross(poles,tangent)
    arc=cuda(np.arange(14)-6.5)[None,:,None]*.102
    def paths():
        return poles[:,None,:]*arc.cos()+tangent[:,None,:]*arc.sin()+normal[:,None,:]*.026*(arc*9).sin()
    branches=paths()[:,None,:,:]+normal[:,None,None,:]*cuda([-1.,0,1])[None,:,None,None]*.053
    knots=F.normalize(branches.reshape(-1,3))
    gap=torch.exp((knots@coords-1)*365)
    basis=torch.cat((smooth*.085,wall*.155,-gap))
    coeff=cuda(rng.normal(0,.85,28)).clamp(-1.85,1.85)
    opening=cuda(np.zeros(K))
    pick=rng.choice(5,min(5,int(round(count/3.5))),replace=False)
    for tract in pick:
        length=int(rng.integers(6,13))
        start=int(tract*42+14*rng.integers(3)+rng.integers(15-length))
        opening[start:start+length]=float(rng.uniform(.4,.66))
    modes=atlas.new_zeros((28+K,n,n,n))
    modes[:,active]=basis*atlas[active]
    texture=cuda(rng.normal(size=(1,1,n,n,n)))
    texture=F.avg_pool3d(texture,3,1,1).reshape_as(atlas)*.085
    truth=atlas*(1+texture)
    truth[active]+=torch.cat((coeff,opening))@modes[:,active]
    roi=atlas.new_zeros(atlas.shape)
    roi[active]=opening@gap
    return atlas,modes,truth.clamp(0,1), (roi>.18)&(atlas>.28)

def move(q,r,c):
    v = q.roll((r,c),(0,1))
    if r>0: v[:r]=0
    if r<0: v[r:]=0
    if c>0: v[:,:c]=0
    if c<0: v[:,c:]=0
    return v

def make(index,seed):
    rng=np.random.default_rng(seed)
    sigma,stripe,loss,outlier,ghost,angle,thick,band,count,beta=REGIMES[index]
    atlas,modes,truth,roi=phantom(rng,thick,count)
    poses=rng.uniform(-angle,angle,(3,6))
    poses[:,3:]*=9
    poses[:,0]+=[-math.pi/2,-math.pi/2,-math.pi/2+.42]
    poses[:,2]+=[0,math.pi/2,math.pi/4]
    cam=camera(N,D,cuda(poses[:2]))
    extra=camera(N,D,cuda(poses[2:]))
    clean=cam(truth[None])[0]
    images=[]
    mask=rng.random((2,D,D))>loss
    for v,p in enumerate(clean):
        k=beta*rng.uniform(.8,1.2)
        a=rng.uniform(.93,1.07)
        q=a*p/(1+k*p)
        shifts=rng.uniform(-.72,.72,2)
        h=q
        for axis,shift in enumerate(shifts):
            h=h.lerp(move(h,*((int(np.sign(shift)),0) if axis==0 else (0,int(np.sign(shift))))),abs(shift))
        while True:
            dr,dc=map(int,rng.integers(-5,6,2))
            if max(abs(dr),abs(dc))>=3:
                break
        mix=ghost+rng.uniform(-.025,.025)
        y=h.lerp(move(q,dr,dc),mix)
        if band:
            start=int(rng.integers(12,36))
            mask[v,start:start+band]=False
        bias=stripe*(rng.standard_normal((D,1))+rng.standard_normal((1,D)))
        noise=rng.standard_normal((D,D))*sigma
        bad=rng.random((D,D))<outlier
        noise[bad]+=rng.choice([-1,1],bad.sum())*rng.uniform(2,6,bad.sum())
        images.append(y+cuda(bias+noise))
    valid=cuda(mask).bool()
    data=torch.stack(images).masked_fill(~valid,0)
    return (cam,data,valid,atlas,modes,sigma),(truth,roi,clean,extra)
