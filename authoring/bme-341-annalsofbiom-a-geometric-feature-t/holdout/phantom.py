"""Kinematic leaflet family in an annular chart, with two independent sensors."""
import numpy as np

# width, radial contraction, billow, twist, focal width, track loss, shadow, clutter
REGIMES = [
 (19, .04, 2.4,  .5, .18, .20, .14, .07),
 (27,-.12, 3.6, -.5, .17, .23, .19, .05),
 (22, .13,-1.6,  .6, .14, .17, .16, .09),
 (31, .17, 2.3,  .3, .16, .26, .13, .12),
 (25,-.09, 4.0, -.4, .13, .20, .16, .07),
 (21, .09,-2.1, -.6, .15, .26, .18, .07),
 (24,-.03, 1.7,  .9, .12, .20, .19, .09),
 (29, .15, 2.8, -.8, .14, .17, .15, .12),
 (20,-.15, 2.2,  .5, .16, .29, .14, .06),
 (28, .08, -.9,  .7, .13, .22, .21, .10),
 (23,-.10, 3.3, -.7, .12, .22, .14, .09),
 (26, .12, 1.3, -.9, .15, .27, .18, .11),
]


def generate(seed, regime, replica):
    rng = np.random.default_rng([seed, regime, replica])
    rand, normal = rng.uniform, rng.normal
    width, contraction, billow, twist, scale, loss, shadow, clutter = REGIMES[regime]
    height = width*rand(.54, .67)
    nx, ny = 21, 13
    u,v = np.meshgrid(np.linspace(0,1,nx),np.linspace(0,1,ny))
    uv = np.c_[u.ravel(), v.ravel()]
    n = len(uv)
    uv += rand(-.006,.006, uv.shape)*((uv>0)&(uv<1))
    a = np.arange(n).reshape(ny,nx)[:-1,:-1].ravel()
    faces = np.vstack([np.c_[a,a+1,a+nx],np.c_[a+1,a+nx+1,a+nx]])
    # Subject-specific scalloping, commissural skew and diastolic saddle.
    skew, bend, tilt, crown = rand(-1,1,4)
    centers = rand([.12,.2],[.88,.94],(5,2))
    mode = rand(-1,1,(5,3))*[.48,.54,.72]
    mode[0,2] = rng.choice([-1,1])*rand(.95,1.48)
    translation = rand([-2,-2,-.4],[2,2,2.1])
    spin = rand(-.17,.17)
    shrink = rand(-.07,.12)
    def shape(chart, closed=True):
        u,v = chart.T
        x,y = u-.5,v-.5
        rim = np.cos(np.pi*2*x)
        X = width*x*(1-.13*v*v) + skew*y
        Y = height*(y + (.085+.035*v)*rim + .026*bend*v*np.sin(4*np.pi*u))
        Z = .7*rim + tilt*x - 1.6*np.sin(np.pi*v) - 2.7*y + .4*crown*rim*y
        if not closed:
            return np.c_[X,Y,Z]
        # Deformed surface, evaluated continuously for independent remeshing.
        delta = chart[:,None]-centers
        spread = np.array([scale,.23,.24,.19,.29])[:,None]*[1,1.37]
        local = np.exp(-.5*np.sum((delta/spread)**2,axis=2))@mode
        arch = np.sin(np.pi*(.06+.87*v))*np.cos(2.45*x)
        systole = np.c_[(1-shrink)*X - spin*Y + twist*3*x*y,
                        (1-contraction)*Y + spin*X + .55*twist*v*rim,
                        billow*arch + .52*rim - .7*y + 4*twist*x*y + .55*crown*x]
        return systole + translation + local
    md = shape(uv,False)
    truth = shape(uv)
    # Optical landmarks on both margins and in the belly.
    ids = np.array([0,5,10,15,20,126,146,252,257,262,267,272,69,77,195,203])
    anchors = truth[ids] + normal(0,.078,(len(ids),3))
    # Directional resolution of block matching. One correlated ghost peak
    # drifts with the insonation sector, separate from random sidelobes.
    phi = rand(-np.pi,np.pi)+uv[:,0]*1.7
    axis = np.c_[np.cos(phi),np.sin(phi),rand(-.6,.6,n)]
    axis /= np.linalg.norm(axis,axis=1,keepdims=True)
    noise = rand(.105,.184,n)
    covariance = (noise[:,None,None]**2*np.eye(3)
                  + rand(.31,.58,n)[:,None,None]**2 * axis[:,:,None]*axis[:,None,:])
    candidates = truth[:,None]+normal(0,1.63,(n,4,3))
    candidates[:,1] = truth + rand(.80,1.48)*axis + normal(0,.147,(n,3))
    hit = rng.random(n) > loss + .175 + .29*(np.linalg.norm(uv-centers[1],axis=1)<.21)
    error = (np.linalg.cholesky(covariance)@normal(size=(n,3,1)))[:,:,0]
    candidates[hit,0] = (truth+error)[hit]
    order = np.argsort(rng.random((n,4)),axis=1)
    candidates = candidates[np.arange(n)[:,None],order]
    sample = rand(0,1,(1950,2))
    gap = np.linalg.norm(sample-centers[2],axis=1)<shadow
    keep = (rng.random(len(sample)) > gap*.91 + .07*sample[:,1])
    cloud = shape(sample[keep])
    cloud += normal(0,.048,cloud.shape)
    mask = rng.random(len(cloud)) < clutter
    cloud[mask] += normal(0,.95,(mask.sum(),3))
    return dict(md=md, faces=faces, uv=uv, candidates=candidates, covariance=covariance,
                ids=ids, anchors=anchors, cloud=cloud), truth
