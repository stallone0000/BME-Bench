import numpy as np
from scipy import ndimage as nd
from skimage.segmentation import watershed

# CT noise, bias, target and organ contrast, blur, lobulation, curvature,
# surface gap, scribble period, streak strength, decoys
profiles = [
 (12, 5, 53,46,.60,.13,2,2,3,0,2),
 (16, 7, 47,51,.58,.19,3,1,3,0,1),
 (10,10, 34,43,.75,.14,2,3,2,0,2),
 (12, 8, 54,36,.62,.11,4,2,2,0,2),
 (11, 7, 44,44,.85,.13,2,0,3,0,1),
 (12, 6, 48,47,.55,.27,3,1,4,0,3),
 (10, 8, 47,40,.56,.16,5,0,3,0,1),
 (10, 8, 42,49,.67,.17,3,1,3,12,2),
 (15, 8, 50,52,.59,.12,2,2,4,9,2),
 (11,12, 49,46,.65,.20,4,2,3,5,2),
 (11, 6, 43,46,.76,.18,2,1,4,0,4),
 (13, 7, 47,42,.70,.22,3,0,3,7,2),
]

def make(seed, regime, case):
    rng = np.random.default_rng([seed,regime,case])
    noise,bias,tc,oc,blur,lobe,bend,gap,step,streak,n = profiles[regime]
    shape = (16,36,36)
    spacing = (rng.uniform(2.4,3.3),2.,2.)
    z,y,x = [(a-(s-1)/2)*h for a,s,h in zip(np.indices(shape), shape, spacing)]
    angle,phi = rng.uniform(-np.pi,np.pi,2)
    u = x*np.cos(angle)+y*np.sin(angle)
    v = y*np.cos(angle)-x*np.sin(angle)
    rx,ry,rz = rng.uniform([10,10,12],[14,16,17])
    cx,cy,cz = rng.uniform([-7,-3,-2],[-4,3,2])
    a = (u-cx-1.6*np.sin(z/6+phi))/rx
    b = (v-cy-1.8*np.cos(z/7-phi))/ry
    c = (z-cz)/rz
    radial = np.sqrt(a*a+b*b+c*c)
    contour = 1+lobe*(.62*np.cos(3*np.arctan2(a,b)+c+phi)*np.hypot(a,b)
                     +.46*np.sin(5*c+phi)+.35*np.sin(4*b+3*a))
    t = radial < contour
    r = rng.uniform(4.4,6.2)+.7*np.cos(z/5-phi)
    du = u-(cx+rx+gap+r+bend*np.sin(z/7+phi))
    dv = v-(cy+1.6*bend*np.cos(z/8-phi))
    o = np.hypot(du, dv/rng.uniform(.82,1.23)) < r
    t &= ~o
    marks = np.zeros(shape,np.uint8)
    for k,m in enumerate([t,o],1):
        valid = np.where(m.sum((1,2))>5)[0]
        for j in valid[rng.integers(0,min(step,len(valid)))::step]:
            d = nd.distance_transform_edt(m[j])
            yy,xx = np.unravel_index((d+rng.random(d.shape)*.85).argmax(),d.shape)
            sign = rng.choice([-1,0,1])
            for i in range(-max(1,int(d.max()*.65)),max(1,int(d.max()*.65))+1):
                p,q = yy+i*sign,xx+i
                if 0<=p<36 and 0<=q<36 and m[j,p,q]:
                    marks[j,p,q]=k
    # Smooth offset, soft tissue texture, high contrast anatomy and mimics
    bg = rng.uniform(22,52) + bias*(.6*np.sin(u/15+phi)+.55*np.cos(v/14-phi)+z/52)
    base = bg.copy()
    dist = nd.distance_transform_edt(~(t|o),sampling=spacing)
    for i in range(n+2):
        for _ in range(100):
            center = rng.uniform([-13,-26,-26],[13,26,26])
            ball = sum(((coord-h)/rad)**2 for coord,h,rad in
                       zip([z,y,x],center,rng.uniform(4,8,3)))<1
            if dist[ball].min(initial=100)> (5 if i<2 else 2):
                base[ball] += ([320,-620][i] if i<2 else rng.choice([tc,-oc]))
                break
    for j in range(0,16,2):
        p,q = rng.choice(np.argwhere((dist[j]>6)&(base[j]==bg[j])))
        for k in range(max(0,q-2),min(36,q+3)):
            if dist[j,p,k]>4 and base[j,p,k]==bg[j,p,k]:
                marks[j,p,k]=3
    texture = nd.gaussian_filter(rng.standard_normal(shape),1.4)
    base += 32*texture
    base[t] += tc*rng.uniform(.93,1.07)
    base[o] -= oc*rng.uniform(.93,1.07)
    ct = nd.gaussian_filter(base,blur*2/np.array(spacing))
    ct += noise*rng.standard_normal(shape)
    ct += streak*np.sin(.71*v+.1*z)*np.exp(-(u/25)**2)
    # Intensity watershed with jittered lattice markers, no contour access
    grad = nd.gaussian_gradient_magnitude(ct,.95)
    points = np.mgrid[1:16:4,2:36:6,2:36:6].reshape(3,-1)
    seeds = np.zeros(shape,'i')
    seeds[tuple(points+rng.integers(-1,2,points.shape))]=np.arange(1,points.shape[1]+1)
    cells = watershed(grad,seeds,compactness=.6).astype('i')
    return (ct.astype('f'),marks,spacing,cells),(t,o)
