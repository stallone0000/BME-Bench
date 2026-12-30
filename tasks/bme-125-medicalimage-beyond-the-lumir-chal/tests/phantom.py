import numpy as np
from scipy import ndimage as nd

families = ['pose', 'anisotropy', 'bias', 'low-contrast', 'ghost', 'focal']
def pull(a, x):
    return nd.map_coordinates(a, x, order=1, mode='nearest')

def exp(v, x):
    u = v / 128
    for _ in range(7):
        u = u + np.stack([pull(c, x+u) for c in u])
    return u

def generate(i):
    rng = np.random.default_rng(33819+i)
    k = i//2
    shape = [(40,46,42),(44,48,40),(32,48,56),(48,52,34)][i%4]
    s = np.array([174,202,174])/shape
    if k==1:
        s[0 if i==2 else 2]=6.
    x = np.indices(shape, dtype=float)
    p = (x-(np.array(shape)[:,None,None,None]-1)/2)*s[:,None,None,None]
    z,y,w = p/np.array([68,86,69])[:,None,None,None]
    def texture(sig):
        a = nd.gaussian_filter(rng.standard_normal(shape), sig)
        return a/a.std()
    folds = texture(1.05)
    r = np.sqrt((z+.045*y*y)**2+y*y+(w+.035*z)**2)+.032*folds
    inside = r<1
    lab = np.where(r>.83,1,np.where(r+.08*folds>.67,2,3))
    for j,(a,b,c,h,l,m) in enumerate([
        (0,.02,.14,.19,.36,.095),(-.15,.04,.32,.17,.22,.126),
        (-.31,.28,.49,.13,.25,.14),(.17,-.25,.31,.16,.21,.12),
        (-.62,.32,.29,.22,.27,.22)],4):
        lab[((z-a)/h)**2+((y-b)/l)**2+((abs(w)-c)/m)**2<1]=j
    lab = np.where(inside,lab+8*(w>0),0)
    table = np.array([0,1.05,1.28,1.83,.38,1.39,1.17,1.47,1.3])
    if i%2: table[1:]=2.45-table[1:]
    if k==3: table[1:]=1.2+.57*(table[1:]-1.2)
    a = nd.gaussian_filter(table[(lab-1)%8+1]*inside,.54)
    a = (a+.105*texture(.72)+.06*texture(1.7))*inside
    # Independent smooth physical pose plus local tissue deformation
    v = np.stack([texture(4.1+.35*(i%3)) for _ in range(3)])
    v = v-v[:,inside].mean(1)[:,None,None,None]
    v *= 1.28/v[:,inside].std()
    v += rng.uniform(-2,2,(3,1,1,1))
    v += np.stack([y,-z,w*0])*(2.3 if k==0 else .65)
    v /= s[:,None,None,None]
    u,t = exp(v,x),exp(-v,x)
    b = pull(a,x+t)
    nl = nd.map_coordinates(lab,x+t,order=0,mode='constant')
    for labels in (lab,nl):
        assert np.bincount(labels.ravel())[1:].size==16 and np.bincount(labels.ravel())[1:].min()>=32
    b *= (1.04 if i%2 else .97)*(1+(.095 if k==2 else .013)*y+.01*z)
    support = b>0
    if k==3: b=nd.gaussian_filter(b,.34)
    if k==4: b+=.036*np.roll(b,9,axis=1)
    if k==5: b+=.32*np.exp(-50*((w-.38)**2+(y+.26)**2+z*z))
    b[~support] = 0
    for image in (a,b):
        image += (image>0)*rng.normal(0,.013 if k==3 else .006,shape)
        np.clip(image,0,4,out=image)
    return a.astype('f'),b.astype('f'),s,(lab,nl),(u,t)
