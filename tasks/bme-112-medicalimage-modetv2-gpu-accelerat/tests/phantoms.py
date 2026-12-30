import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

# modality, acquisition, shape, pitch, translation magnitude, affine and nonlinear scales
REGIMES = [
 ('MR','oblique',(40,44,48),(1.1,1,.95),1.55,.038,.13),
 ('CT','breath',(48,44,40),(1.3,1,1),1.95,.037,.21),
 ('MR','bias',(44,40,44),(1,1.2,.9),1.15,.026,.16),
 ('CT','streak',(40,48,48),(1.45,.9,.95),1.65,.036,.15),
 ('MR','noise',(40,44,40),(1.1,.95,1),1.25,.025,.13),
 ('CT','gamma',(44,40,48),(1.25,.85,1),1.4,.031,.14),
 ('MR','thick',(28,48,48),(2.2,.8,.85),1.1,.023,.12),
 ('CT','crop',(32,40,36),(1.2,1,1),1.6,.031,.12),
 ('MR','focal',(48,52,56),(.9,.9,.9),1.75,.036,.24),
 ('CT','quiet',(36,44,40),(1.1,1.2,1),.19,.012,.08)]
PLAN = REGIMES + REGIMES[:6]

def make(index):
    mod,kind,n,s,shift,strain,curve = PLAN[index]
    rng = np.random.default_rng(93823 + index*797)
    p = np.indices(n,dtype=float)
    center = ((np.array(n)-1)/2)[:,None,None,None]
    def unit():
        a = rng.normal(size=3)
        return a/np.linalg.norm(a)
    delta = shift*unit()
    if kind=='breath':
        delta = shift*np.array([.94,.26,-.2])*(-1 if index>9 else 1)
    r = rng.normal(size=(3,3))
    mat = strain*(r-r.T+.65*r)/np.linalg.norm(r-r.T+.65*r)*1.6
    scale = center*.85
    vec = unit()
    def motion(x):
        z,y,w = (x-center)/scale
        nonlinear = np.array([y*w+.4*z*z,z*w-.5*y*y,y*z+.35*w*w])
        return (delta[:,None,None,None] + np.einsum('ij,j...->i...',mat,x-center)
                + curve*(nonlinear+vec[:,None,None,None]*(z*z-y*w)))
    inv = p.copy()
    for _ in range(14):
        inv = p-motion(inv)
    assert abs(inv+motion(inv)-p).max()<1e-7
    target = np.stack((motion(p),inv-p))
    z,y,x = (p-center)/scale
    radius = z*z+y*y+x*x
    if mod=='MR':
        radius += .042*np.sin(14*x+4*y)*np.cos(11*z-6*y)
        lab = (radius<1).astype(int)+(radius<.57)
        lab[(abs(x)-.14)**2*55+(y+.05)**2*10+z*z*34<1]=3
        levels = [0,.52,.72,.23,.88]
    else:
        lab = ((.75*z*z+1.28*y*y+x*x)<1).astype(int)
        lab[(x+.32)**2*4+(y+.1)**2*6+(z+.22)**2*4<1]=2
        lab[(abs(x)-.46)**2*38+(y-.22)**2*28+(z-.14)**2*9<1]=3
        lab[x*x*65+(y-.48)**2*63<1]=4
        levels = [0,.38,.62,.49,.87]
    for j in range(18):
        pos = rng.uniform(-.55,.55,3)
        dist = sum(((v-c)/rng.uniform(.075,.23))**2 for v,c in zip((z,y,x),pos))
        lab[(dist<1)&(lab>0)]=rng.integers(1,5)
    tissue = np.take(levels,lab)
    for sigma,amp in [(1.05,.067),(2.6,.046)]:
        tex = gaussian_filter(rng.normal(size=n),sigma)
        tissue += (lab>0)*amp*tex/tex.std()
    tissue = gaussian_filter(tissue,.94)
    other = map_coordinates(tissue,inv,order=3,mode='nearest')
    other = .055+.89*np.maximum(other,0)**(1.28 if kind=='gamma' else 1.035)
    if kind=='streak':
        other += .024*np.sin(27*(x+.42*y))*np.exp(-12*(y-.18)**2)
    if kind=='bias':
        other *= 1+.09*x-.04*z
    images = np.stack([.02+.94*tissue,other])
    images += rng.normal(0,.016 if kind=='noise' else .003,images.shape)
    labels = np.stack([lab,map_coordinates(lab,inv,order=0,mode='constant')])
    inside = ((p+target>=1)&(p+target<=2*center-1)).all(1)
    mask = inside & (labels!=0)
    edge = np.zeros_like(mask)
    for ax in range(1,4):
        left,right = [tuple(slice(b,e) if i==ax else slice(None) for i in range(4))
                      for b,e in [(None,-1),(1,None)]]
        change = (labels[left]!=labels[right])&(labels[left]>0)&(labels[right]>0)
        edge[left] |= change
        edge[right] |= change
    return images[:,None].clip(0,1).astype('f'),s,target,mask,mask&edge
