import cv2
import numpy as np
import torch
from scipy.optimize import least_squares

SIZE = np.array([1263.,901.])

def drift(frames,xy):
    red = frames[:,0].copy()
    for r,b in zip(red,frames[:,2]):
        r[b>.46] = np.median(r)
        r -= cv2.GaussianBlur(r,(0,0),4)
    ts = np.arange(len(xy))
    pairs = []
    for j in range(1,len(xy)):
        for i in set([0,max(0,j-4)]):
            score = cv2.matchTemplate(red[j],red[i,36:-36,36:-36],cv2.TM_CCOEFF_NORMED)
            y,x = np.unravel_index(score.argmax(),score.shape)
            if score[y,x]<.36 or not (0<x<72 and 0<y<72):
                continue
            a,b,c,d,e = score[y,x-1],score[y,x],score[y,x+1],score[y-1,x],score[y+1,x]
            dx = (a-c)/min(-1e-7,2*(a+c-2*b))
            dy = (d-e)/min(-1e-7,2*(d+e-2*b))
            pairs.append((j-i,xy[j]-xy[i]+[x+dx-36,y+dy-36]))
    if not pairs:
        return np.zeros(2)
    t = np.array([p[0] for p in pairs])[:,None]
    shift = np.stack([p[1] for p in pairs])
    v = np.median(shift/t,axis=0)
    for _ in range(3):
        w = 1/(1+(((shift-t*v)/.25)**2).sum(1,keepdims=True))
        v = (shift*w*t).sum(0)/(t*w*t).sum()
    return np.clip(v,-2,2)

def unit(t):
    return np.stack([np.cos(t),np.sin(t)],axis=-1)

def shaft(frames,aligned):
    points = []
    for img,offset in zip(frames,aligned):
        r,g,b = img[:3]
        mask = ((b>.51)&(b-r>.036)&(g>.45)).astype('uint8')
        n,label,stats,_ = cv2.connectedComponentsWithStats(mask)
        take = stats[:,4]>=14
        take[0] = False
        pixels = np.argwhere(take[label])[:,::-1]
        points.append(pixels+offset-64)
    return points

def geometry(points,tips,radius,phase):
    cloud = np.concatenate(points).astype('f')
    for _ in range(3):
        (x,y),(d1,d2),a = cv2.fitEllipseDirect(cloud)
        a = np.deg2rad(a)
        axes = unit(np.array([a,a+np.pi/2]))
        center = np.array([x,y])
        radii = np.maximum([d1/2,d2/2],4)
        residual = np.linalg.norm((cloud-center)@axes.T/radii,axis=1)-1
        keep = np.abs(residual)<.16
        if keep.sum()>50:
            cloud = cloud[keep]
    axes = axes*np.clip(radii[:,None],radius*.43,radius*1.1)
    angle = np.unwrap(np.arctan2(*((tips-center)@np.linalg.inv(axes)).T[::-1]))
    sign = np.sign(angle[-1]-angle[0])
    alpha = np.mean(angle-sign*phase)
    basis = unit(np.array([alpha,alpha+sign*np.pi/2]))@axes
    return center,basis

def forecast(frames,xy,bank):
    n = len(xy)
    t = np.arange(bank.shape[1],dtype=float)
    v = drift(frames,xy)
    tips = xy-xy[0]-t[:n,None]*v
    radius = np.linalg.norm(bank,axis=2).mean()
    phase = np.unwrap(np.arctan2(bank[:,:,1],bank[:,:,0])).mean(0)
    points = shaft(frames,tips)
    center,basis = geometry(points,tips,radius,phase[:n])
    # Constrained pose and speed refinement from registered shaft and pins.
    cloud = np.concatenate(points)[::6]
    ids = np.repeat(np.arange(n),list(map(len,points)))[::6]
    modes = unit(t*2*np.pi/t[-1])
    def objective(x):
        c = x[:2]
        mat = x[2:6].reshape(2,2)
        motion = modes@x[7:].reshape(2,2)
        tip = c+motion[:n]+unit(phase[:n]*x[6])@mat
        radial = np.linalg.norm((cloud-c-motion[ids])@np.linalg.pinv(mat),axis=1)
        return np.r_[((tip-tips)*2).ravel(),(radial-1)*.42*radius,
                     (np.linalg.norm(mat,2)-radius)*4,(x[6]-1)*25,x[7:]*.66]
    x = least_squares(objective,np.r_[center,basis.ravel(),1.,np.zeros(4)],
                      loss='soft_l1',f_scale=1.2,max_nfev=18).x
    curve = x[:2]+modes@x[7:].reshape(2,2)+unit(phase*x[6])@x[2:6].reshape(2,2)
    curve += .55*(tips[-1]-curve[n-1])
    return curve[n:]+xy[0]+t[n:,None]*v

def generate_test_guidance(obs_coords,obs_mask,n_pred,images,demos,context):
    out = torch.zeros(len(n_pred),int(n_pred.max()),2)
    for i,h in enumerate(n_pred.tolist()):
        n = int(obs_mask[i].sum())
        xy = np.rint(obs_coords[i,:n].numpy()*SIZE)
        frames = images[i,:n].numpy()
        path = forecast(frames,xy,demos[i,:,:n+h].numpy())
        out[i,:h] = torch.tensor(path/SIZE)
        out[i,h:] = out[i,h-1]
    return out.clamp(0,1)
