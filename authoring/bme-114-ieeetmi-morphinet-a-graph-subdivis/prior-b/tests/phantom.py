import numpy as np
from scipy.spatial.transform import Rotation

# name, contraction, twist, delayed region amplitude, period, phase noise,
# background, dropout radius, slice motion, distance noise, uncovered radius
REGIMES = [
 ('basal_drift',.14,.10,1.2,12,.25,.68,11,.31,.14,11),
 ('short_period',.16,.12,1.1,8,.21,.44,9,.28,.13,10),
 ('reverse_twist',.13,-.16,1.4,11,.24,.53,12,.32,.13,12),
 ('apical_loss',.14,.09,1.2,11,.26,.48,22,.25,.13,9),
 ('low_magnitude',.12,.12,1.3,12,.39,.48,12,.28,.14,10),
 ('dyssynchrony',.13,.11,2.4,12,.22,.46,11,.30,.13,10),
 ('slab_motion',.14,.13,1.4,10,.23,.45,10,.56,.13,11),
 ('scar',.14,-.09,2.7,11,.24,.44,10,.27,.15,12),
 ('coverage_gap',.12,.11,1.2,11,.22,.45,11,.29,.12,22),
 ('partial_volume',.15,.10,1.3,12,.31,.48,13,.30,.18,11),
 ('long_axis',.13,.08,1.4,9,.23,.47,10,.29,.13,12),
 ('combined',.14,.12,1.6,10,.27,.56,14,.36,.15,14)]
N=1558

def generate(i, template, faces):
    _,c,w,d,p,s,b,r,m,h,gap=REGIMES[i]
    rng=np.random.default_rng(49587+137*i)
    x=template*rng.uniform(.92,1.06,3)
    x=x@Rotation.from_rotvec([0,0,rng.uniform(-.18,.18)]).as_matrix()
    a,j,k=x[faces].transpose(1,0,2)
    normal=np.zeros_like(x)
    np.add.at(normal,faces.ravel(),np.repeat(np.cross(j-a,k-a),3,axis=0))
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    t=np.arange(1.,8)[:,None,None]/7
    q=.5-.5*np.cos(np.pi*t)
    u=np.sin(np.pi*t)
    center=x[np.argmin(x[:,2]) if i==3 else rng.integers(N)]
    def radius(y,origin):
        return np.linalg.norm(y-origin,axis=-1)
    # A second patch of myocardium has asynchronous circumferential motion.
    # Select a separated site with a well-defined short-axis tangent.
    eligible = x[:N][(radius(x[:N],center)>40) & (np.linalg.norm(x[:N,:2],axis=1)>15)]
    site = eligible[(i*173+47)%len(eligible)]
    tangent = np.cross([0.,0.,1.],site)
    tangent /= np.linalg.norm(tangent)
    def motion(y):
        z=y[...,2:3]/52
        shrink=-y*[c,c*.91,.17 if i==10 else .115]
        twist=w*z*np.stack([-y[...,1],y[...,0],z[...,0]*0],-1)
        local=(d+1.6)*np.exp(-.5*(radius(y,center)/14)**2)[...,None]*center/np.linalg.norm(center)
        shear = np.exp(-.5*(radius(y,site)/(12+i%4))**2)[...,None]*tangent
        return ((2.6*q+1.1*u)*np.sign(w)*shear + q*(shrink+twist+local+translation)
                +u*(.15*twist-.72*local+bow)+np.sin(2*np.pi*t)*.16*local)
    translation=np.array([(-1)**i*2.3,1.6,4.8 if i==10 else 3.1])
    bow=rng.uniform(-.95,.95,3)
    truth=motion(x)
    basis=Rotation.random(random_state=rng).as_matrix()
    period=p*rng.uniform(.94,1.18,3)
    # Evaluate the complex volume on the occupied anisotropic cells only.
    step=np.array([2.4,2.4,6.5 if i!=9 else 9.])
    coords=x[:N]/step
    corners=np.indices((2,2,2)).reshape(3,-1).T
    cells,idx=np.unique((np.floor(coords)[:,None,:]+corners).reshape(-1,3),axis=0,return_inverse=True)
    y=cells*step
    bias=b*(rng.choice([-1.,1.],3)*.72+.38*np.sin(y/29)@Rotation.random(random_state=rng).as_matrix())
    _,sl=np.unique(cells[:,2],return_inverse=True)
    field=motion(y)+q*bias+rng.normal(0,.09,(7,sl.max()+1,3))[:,sl]
    mag=rng.uniform(.36,1.,field.shape)
    signal=mag*np.exp(2j*np.pi*((field@basis.T+rng.normal(size=field.shape)*s/mag)/period))
    alpha=np.prod(np.where(corners,coords[:,None,:]%1,1-coords[:,None,:]%1),axis=-1)
    obs=np.einsum('tnkc,nk->tnc',signal[:,idx.reshape(N,8)],alpha)
    phase=np.angle(obs)/(2*np.pi)
    quality=np.clip(abs(obs),0,1)
    quality[:,radius(x[:N],center)<r,i%3]=0
    quality[rng.random(quality.shape)<.048]=0
    bad=(quality==0)|(rng.random(phase.shape)<.025)
    phase[bad]=rng.uniform(-.5,.5,bad.sum())
    slab=np.floor(x[:,2]/8).astype(int)
    shift=rng.normal(0,m,(7,np.ptp(slab)+1,2))[:,slab-slab.min()]
    distance=(truth*normal).sum(-1)+(shift*normal[:,:2]).sum(-1)
    weight=rng.uniform(.35,1.,distance.shape)
    distance+=rng.normal(size=weight.shape)*h/np.sqrt(weight)
    distance+=(rng.random(weight.shape)<.035)*rng.normal(0,2.,weight.shape)
    weight[:,radius(x,x[rng.integers(N)])<gap]=0
    weight[rng.random(weight.shape)<.13]=0
    distance[weight==0]=0
    return dict(xyz=x,phase=phase,quality=quality,basis=basis,period=period,
                normal=normal,distance=distance,weight=weight,slab=slab),truth
