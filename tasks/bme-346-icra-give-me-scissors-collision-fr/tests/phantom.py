import numpy as np
from functions.arm import frames, BALL

def nominal(i,rng,n=81):
    t=np.linspace(0,2*np.pi,n)
    w=.5-.5*np.cos(t)
    ref=np.zeros((n,2,7))
    for j,d in enumerate((-1,1)):
        k=(i+3*j)%6
        ref[:,j]=[0,-.38,0,-2.22,0,1.84,.78]
        ref[:,j,0]=d*(.03+((.84 if j==0 else .42)+.024*(k%4))*w)
        ref[:,j,2]=d*(.03*np.sin(2*t)+.04*w)
        ref[:,j,1]+=.095*np.sin(t+i*.45+j*2)+.15+d*.34
        ref[:,j,3]+=.14*np.cos(t+.45*i+2*j)+d*.38
        ref[:,j,5]+=ref[:,j,1]-ref[:,j,3]-1.84
        ref[:,j,6]+=ref[:,j,0]+ref[:,j,2]
    return ref.reshape(n,14)+rng.normal(0,.003,(1,14))

from functions.env_closest_point import calculate_capsules, points_in_capsules
from types import SimpleNamespace

# Link, azimuth, elevation, closest phase, closest approach, swing.
PAIRS = [
 ((6,  45,-10,.29,.071, .20),(6, -75,  0,.71,.062,-.26)),
 ((5,  80, 38,.58,.082,-.31),(6, -40,-53,.34,.064, .30)),
 ((4,  22, 65,.48,.086, .35),(5, -45, 20,.65,.088,-.37)),
 ((6, 160,-25,.58,.080, .15),(4, -90, 62,.25,.079,-.55)),
 ((5, -15, 32,.32,.076, .55),(6,  18,-32,.66,.072,-.48)),
 ((6,  71,-25,.42,.084,-.40),(6,-107,-27,.54,.083, .46)),
 ((4,  70, 30,.71,.092, .62),(5, -62, 13,.39,.075, .20)),
 ((6,  25,-56,.36,.062, .32),(4, -30, 57,.60,.092,-.53)),
 ((5,  90, 34,.58,.076, .24),(6, -69,-40,.26,.074, .52)),
 ((6, 147,-20,.32,.064,-.43),(5, -10, 55,.61,.080,-.58)),
 ((4,  35, 63,.57,.073,-.38),(4, -74, 43,.38,.087,-.25)),
 ((6,  33,-31,.63,.071, .70),(6,-129,-24,.41,.078,-.48)),
]

def scenario(i,seed):
    r=np.random.default_rng([seed,i])
    ref=nominal(i,r)
    p=frames(ref)[0]
    t=np.linspace(0,1,len(p))
    tracks=[]
    for a,(k,az,el,phase,d,turn) in enumerate(PAIRS[i]):
        h=2*np.pi*(t-phase+r.uniform(-.005,.005))
        theta=np.deg2rad(az)+turn*np.sin(h)+r.normal(0,.012)
        b=np.deg2rad(el)+.13*np.sin(h*2)
        direction=np.column_stack((np.cos(theta)*np.cos(b),np.sin(theta)*np.cos(b),np.sin(b)))
        dist=d+.001*r.normal()+.085*(1-np.cos(h))
        tracks.append(p[:,a,k]+dist[:,None]*direction)
    truth=np.stack(tracks,1)
    return ref,truth,observe(p,truth,i,r)

def observe(p,truth,i,r):
    n=len(p)
    view=np.array([[1.,.1,.9],[-.45,1.,.85],[.05,-1.,.7]])
    view/=np.linalg.norm(view,axis=-1,keepdims=True)
    # Drifting camera registration, with a tracked fixed bead at the origin.
    t=np.linspace(0,2*np.pi,n)[:,None,None]
    shift=.004*r.normal(size=(1,3,3))+.004*np.sin(t*(1+i%3)+r.uniform(0,6,(3,3)))
    shift[n//2:,(i+1)%3]+=r.normal(size=3)*.004
    anchor=shift+r.normal(size=shift.shape)*.0017
    anchor[r.random((n,3))<.075]+=.013
    # Partial spherical returns plus reflected depth and occlusion.
    shape=(n,2,3,15)
    z=r.normal(size=shape+(3,))
    z/=np.linalg.norm(z,axis=-1,keepdims=True)
    dot=(z*view[:,None,:]).sum(-1,keepdims=True)
    z-=2*np.minimum(0,dot)*view[:,None,:]
    out=truth[:,:,None,None,:]+BALL*z+shift[:,None,:,None,:]
    out+=r.normal(0,.0016,out.shape)
    bad=r.random(shape)<(.12+i%4*.024)
    out[bad]+=r.normal(0,.029,(bad.sum(),3))
    out[np.abs(dot[...,0])<.24+.07*(i%4)]=np.nan
    out[r.random(shape[:3])<.13]=np.nan
    for j in range(2):
        start=14+(i*7+23*j)%47
        out[start:start+8,j,(j+i)%3]=np.nan
        out[start+9:start+14,j,(j+i+1)%3]+=view[(j+i+1)%3]*.019
        out[start+3:start+7+(i+j)%4,j]=np.nan
    for k,row in enumerate(out):
        caps=[calculate_capsules([SimpleNamespace(t=x) for x in a],.30) for a in p[k]]
        data=row.reshape(-1,3)
        mask=points_in_capsules(data,*map(np.vstack,zip(*[v[:2] for v in caps])),np.concatenate([v[2] for v in caps]))
        data[~mask]=np.nan
    return out,anchor
