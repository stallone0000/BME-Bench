import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, distance_transform_edt
from scipy.special import expit

N = 32
grid = np.indices((N,)*3, dtype=float)
# x,y,z in voxels about isocentre. amplitude, span, twist, focal shift,
# noise HU, contrast change, bias HU, streak HU, lesion radius, location.
profiles = [
    (1.50,.085,.060,.65,22,1.06, 20, 0,2.1,0),
    (1.35,.120,.045,.85,28,.95, -25,0,2.6,1),
    (1.25,.070,.115,.80,30,1.04, 30,0,1.8,2),
    (1.20,.080,.055,1.40,32,.92, 20,0,2.4,3),
    (1.30,.085,.070,.90,63,1.08,-40,0,1.9,4),
    (1.45,.080,.060,.75,25,.83, 55,0,2.4,5),
    (1.30,.095,.065,.95,30,1.14,-60,0,2.2,2),
    (1.45,.085,.050,.80,32,.96, 20,130,2.1,1),
    (1.25,.090,.070,1.05,40,1.08,-35,70,2.8,4),
    (1.35,.075,.080,.85,27,.94, 25,0,3.1,0),
    (1.30,.090,.070,.95,35,1.07,-25,0,2.5,5),
    (1.40,.085,.075,.95,46,.92, 35,95,2.3,3),
]
sites = [(5,0,0),(9,-1,-4),(6,1,7),(5,-2,-6),(3,1,3),(8,3,1)]

def sample(x, coord):
    return map_coordinates(x, coord, order=1, mode='nearest')

def draw(seed, k):
    rng = np.random.default_rng([seed,k])
    amp,scale,rot,local,noise,gain,bias,streak,radius,site = profiles[k]
    side = 1 if k%2 else -1
    offset = rng.uniform(-.35,.35,3)
    phase = rng.uniform(-.22,.22,3)
    jitter = rng.uniform(-.25,.25,(2,3))
    pos = grid - 15.5
    def displacement(p):
        x,y,z = p
        a,b,c = phase
        dome = np.exp(-((z+8)**2 + (x-side*6)**2 + y*y)/64)
        return np.array([
            (1 if k%4<2 else -1)*.71*amp + scale*x*(-1)**(k//2) - (1 if k%3 else -1)*rot*y + .52*np.sin(.21*z+a+k),
            (1 if k%5<2 else -1)*.52*amp + (1 if k%3 else -1)*rot*x - side*.68*scale*y + .50*np.cos(.24*x+b+.12*z+k),
            (1 if k%3 else -1)*.54*amp + scale*z*side + local*dome + .54*np.sin(.22*y+c-.13*x+k)])
    # Moving material points in the fixed anatomical frame
    back = displacement(pos)
    forward = -back
    for _ in range(10):
        forward = -displacement(pos + forward)
    size = rng.uniform(.97,1.03,3)
    def anatomy(p):
        x,y,z = (p-offset[:,None,None,None])/size[:,None,None,None]
        def ell(cx,cy,cz,rx,ry,rz):
            r = ((x-cx)/rx)**2+((y-cy)/ry)**2+((z-cz)/rz)**2
            return expit((1-np.sqrt(r))*min(rx,ry,rz)*4)
        body = expit((1-np.sqrt((x/14)**2+(y/11.6)**2))*42)
        lungs = np.maximum(ell(-6,.4,.3,5.5,8.1,12.5), ell(6,.4,.8,5.3,8.2,11.8))
        heart = ell(1.8,-3,-3,4.6,5,5.9)
        lungs *= 1-heart
        cord = ell(0,8,0,2.0,2.0,32)
        aorta = ell(-1.65,4.5,0,1.2,1.2,25)
        trachea = ell(.15,.8,8,1.15,1.15,8)
        trees = np.zeros_like(x)
        for s in (-1,1):
            for i in range(6):
                t = np.clip(((x*s-2)*.7 + (z-2)*(-1)**i*.55)/6,0,1)
                q = (x*s-2-5*t)**2+(y-1-(i//2-1)*4*t)**2+(z-2-(-1)**i*6*t)**2
                trees = np.maximum(trees,np.exp(-q/(.55+1.1*(1-t))))
        ribs = np.exp(-((np.hypot(x/12,y/10)-1)*22)**2)*np.maximum(0,np.cos(z*2+.12*y))**3
        hu = -990 + body*(1020 - 825*lungs + 62*heart + 450*cord + 175*aorta
                          - 815*trachea + 620*trees*lungs + 390*ribs)
        return hu,lungs,trees*lungs+aorta+trachea+cord
    # Shared parenchymal structure with unshared low-frequency tissue variation.
    tex = gaussian_filter(rng.normal(size=pos.shape[1:]),.73)*260
    data, masks, organ, tubes = [],[],[],[]
    for j,coords in enumerate((pos+back,pos)):
        hu,lung,tree = anatomy(coords)
        centre = np.array(sites[(site+3*j)%6],float)
        centre[0] *= side*(-1)**j
        centre += jitter[j]
        d = coords - centre[:,None,None,None]
        r = np.sqrt((d[0]/.94)**2+(d[1]/.86)**2+(d[2]/1.14)**2)
        r += .15*np.sin(d[0]*1.7+d[2])
        r -= radius*(1-.12*j)
        mask = r<=0
        opacity = expit(-5*r)
        hu += sample(tex,coords+15.5)*(.35+.65*lung)
        hu += gaussian_filter(rng.normal(size=hu.shape),1.1)*140
        hu = hu*(1-opacity)+(75+noise*.4*rng.normal(size=hu.shape))*opacity
        if j == 0:
            hu = (hu+350)*gain-350+bias*(1+.6*np.sin(pos[0]*.17))
            hu += streak*np.sin(1.7*pos[1]+.75*pos[0])*np.exp(-((pos[2]-2)/3)**2)
        hu = gaussian_filter(hu,(.38,.38,.43+.09*(k%3)*j))
        hu += noise*rng.normal(size=hu.shape)
        data.append(np.clip((hu+1000)/2000,0,1))
        masks.append(mask)
        organ.append(lung)
        tubes.append(tree)
    return np.array(data+masks,np.float32), (forward,back,organ,tubes)

def regions(data, truth):
    f,b,organ,tubes = truth
    dm,df = [distance_transform_edt(m==0) for m in data[2:]]
    dist = np.minimum(df,sample(dm,grid+f))
    field = (np.max(abs(grid-15.5),axis=0)<14)&(dist>1)
    roi = field & ((organ[1]>.15)|(tubes[1]>.15))
    return roi,field&(tubes[1]>.18),field&(dist<=3.25)
