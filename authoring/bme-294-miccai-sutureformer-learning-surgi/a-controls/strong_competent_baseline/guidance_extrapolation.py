import cv2
import numpy as np
import torch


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
        if mask.sum() < 55:
            mask = ((b>.36)&(b-r>.012)&(g>.31)).astype('uint8')
        n,label,stats,_ = cv2.connectedComponentsWithStats(mask)
        take = stats[:,4]>=14
        take[0] = False
        pixels = np.argwhere(take[label])[:,::-1]
        points.append(pixels+offset-64)
    return points

def geometry(points,tips,radius,phase):
    cloud = np.concatenate(points).astype('f')
    for _ in range(3):
        if len(cloud)<5:
            # If metal is lost, initialize from pins and the jig clock.
            design = np.column_stack([np.ones(len(tips)),unit(phase)])
            initial = np.linalg.lstsq(design,tips,rcond=None)[0]
            U,S,V = np.linalg.svd(initial[1:])
            axes = (U*np.clip(S,.48*radius,radius))@V
            return np.mean(tips-unit(phase)@axes,axis=0), axes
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

def refine(frames,tips,radius,phase,center,basis,offset):
    """Fit the moving conic by matching transverse intensity profiles.
    Unknowns are the common centre, two projected radius vectors,
    two slow translation modes, and two timing corrections.
    """
    n = len(tips)
    time = np.linspace(0.,1.,len(phase))
    modes = unit(2*np.pi*time)
    rate = np.stack([phase,np.sin(np.pi*time)],1)
    x = np.r_[center,basis.ravel(),np.zeros(6)]
    # Make a vertical strip for batched subpixel interpolation.
    blue = frames[:,2]
    strip = blue.reshape(-1,128)
    offsets = np.linspace(-4,4,17)
    eye = np.eye(12)
    pins = np.arange(n)%(len(phase)//8)==0
    for step in range(7):
        c = x[:2]
        axes = x[2:6].reshape(2,2)
        flex = x[6:10].reshape(2,2)
        theta = phase+rate@x[-2:]
        # Measurement model on each arc, omitting the two caps.
        arc = theta[:n,None]-np.linspace(.17,np.pi-.17,44)
        vec = unit(arc)+offset[:n,None,:]
        normal = unit(arc+np.pi/2)@axes
        normal = np.stack([normal[:,:,1],-normal[:,:,0]],2)
        normal /= np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),.01)
        loc = (c-tips+modes[:n]@flex)[:,None,:]+vec@axes+64
        sample = loc[:,:,None,:]+normal[:,:,None,:]*offsets[:,None]
        sample[:,:,:,1] += np.arange(n)[:,None,None]*128
        values = cv2.remap(strip,sample.astype('f').reshape(-1,17,2),None,cv2.INTER_LINEAR)
        weights = np.clip(values-.39,0,.35)
        mass = weights.sum(1)
        shift = (weights@offsets)/np.maximum(mass,.1)
        # Suppress missing metal, another reflecting edge and saturated flares.
        trust = (mass>1.)&(mass<3.8)
        w = trust/(1+(shift/(1.5 if step<3 else .65))**2)
        terms = np.concatenate([np.ones((n,44,1)),vec,np.broadcast_to(modes[:n,None],(n,44,2))],2)
        jac = (terms[:,:,:,None]*normal[:,:,None,:]).reshape(-1,10)
        J = np.zeros((len(jac),12))
        J[:,:10] = jac
        # Jointly fit the annotated tip and its angular timing.
        u = unit(theta[:n])
        A = np.column_stack([np.ones(n),u+offset[:n],modes[:n]])
        T = np.zeros((n,2,12))
        T[:,:,:10] = np.kron(A,np.eye(2)).reshape(n,2,10)
        T[:,:,10:] = (unit(theta[:n]+np.pi/2)@axes)[:,:,None]*rate[:n,None,:]
        target = tips-A@x[:10].reshape(5,2)
        pin_w = np.where(pins,1.,.16)
        # Weak perspective preserves the major radius.
        U,S,V = np.linalg.svd(axes)
        row = np.zeros(12)
        row[2:6] = np.outer(U[:,0],V[0]).ravel()
        prior = np.array([0.]*6+[.77]*4+[27.,34.])
        H = J.T@(J*w[:,None]) + np.diag(prior**2) + 60*np.outer(row,row)
        rhs = J.T@(shift*w)-prior**2*x+60*(radius-S[0])*row
        # The two ends are diametrically opposed. Their tangential
        # responses constrain the phase even for a foreshortened drive.
        for side in (-1,1):
            tangent = T[:,:,10] / np.maximum(.001,phase[:n,None])
            tangent[0] = unit(theta[0]+np.pi/2)@axes
            tangent = tangent/np.maximum(.1,np.linalg.norm(tangent,axis=1,keepdims=True))
            cap = c+modes[:n]@flex+(side*u+offset[:n])@axes-tips+64
            grid = np.linspace(-2,5,29)
            loc = cap[:,None]+tangent[:,None]*grid[None,:,None]
            loc[:,:,1] += np.arange(n)[:,None]*128
            line = cv2.remap(strip,loc.astype('f'),None,cv2.INTER_LINEAR)
            edge = np.maximum(0,line[:,:-1]-line[:,1:])
            d = edge.sum(1)
            obs = (edge@(grid[1:]-.125))/np.maximum(.1,d)-1.72
            trust = (d>.31)&(line[:,0]>.46)&(line[:,-1]<.44)
            weight = trust*3.5/(1+(obs/.92)**2)
            jac = np.einsum('ni,nij->nj',tangent,T)
            jac[:,2:6] = ((side*u+offset[:n])[:,:,None]*tangent[:,None,:]).reshape(n,4)
            jac[:,10:] *= side
            H += jac.T@(jac*weight[:,None])
            rhs += jac.T@(weight*obs)
        T = T.reshape(-1,12)
        W = np.repeat(pin_w,2)*4
        H += T.T@(T*W[:,None])
        rhs += T.T@(target.ravel()*W)
        x += np.linalg.solve(H+.008*eye,rhs)
    theta = phase+rate@x[-2:]
    axes = x[2:6].reshape(2,2)
    return x[:2]+(unit(theta)+offset)@axes+modes@x[6:10].reshape(2,2),theta,axes

def conditional_program(readings, displacements, bank):
    # The bridge drifts within a pulse. Symmetric unloaded samples on either
    # side cancel the local trend. Bound influence of saturation transients.
    def level(y):
        m = np.median(y, axis=1, keepdims=True)
        return (m+np.clip(y-m,-.08,.08)).mean(1)
    load = level(readings[:,7:14])-.5*(level(readings[:,:7])+level(readings[:,14:]))
    load = (load-load[:-1].mean(0))/np.maximum(.25,load[:-1].std(0))
    # Estimate the response in bridge coordinates. Include interactions to
    # represent coupled torque and bending, with a shrinkage penalty.
    i,j = np.triu_indices(3)
    X = np.column_stack([np.ones(len(load)),load,load[:,i]*load[:,j]])
    R = np.diag([0.]+[.055]*3+[.22]*6)
    weights = X[-1] @ np.linalg.solve(X[:-1].T@X[:-1]+R,X[:-1].T)
    angle = np.unwrap(np.arctan2(bank[:,:,1],bank[:,:,0]))
    length = angle.shape[1]
    time = np.linspace(0,1,length)
    # Partial pooling during free travel. Regularize second differences
    # to suppress the artificial velocity noise of the marker readings.
    D = np.diff(np.eye(length),2,axis=0)
    smooth = np.linalg.inv(np.eye(length)+.55*D.T@D)
    gate = np.clip((time-.21)/.14,0,1)
    phase = angle.mean(0)
    phase += gate*(smooth@(weights@angle-phase))
    center = (smooth@np.einsum('i,ijk->jk',weights,displacements))*gate[:,None]
    return phase,center


def forecast(frames,xy,bank,v,readings,displacements):
    n = len(xy)
    t = np.arange(bank.shape[1],dtype=float)
    tips = xy-xy[0]-t[:n,None]*v
    radius = np.linalg.norm(bank,axis=2).mean()
    phase,shift = conditional_program(readings,displacements,bank)
    offset = shift/radius
    points = shaft(frames,tips)
    m = min(n, 1+3*(len(t)//8))
    center,basis = geometry(points[:m],tips[:m],radius,phase[:m])
    residual = offset[:n]@basis
    center,basis = geometry([p-r for p,r in zip(points,residual)],tips-residual,radius,phase[:n])
    curve,theta,axes = refine(frames,tips,radius,phase,center,basis,offset)
    # Transition smoothly from the last annotation.
    curve[n:] += (tips[-1]-curve[n-1])*np.exp(-np.arange(1,len(t)-n+1)[:,None]/3)
    return curve[n:]+xy[0]+t[n:,None]*v, theta[n:], axes/radius, radius

def generate_test_guidance(obs_coords,obs_mask,n_pred,images,demos,context):
    from wrist import Wrist
    drift_est,probe,centers = context["static"]
    lengths = (obs_mask.sum(1)+n_pred).numpy()
    context["wrist"] = Wrist(*context["cal"],lengths)
    context["start"] = n_pred.numpy()-3*(lengths//8)
    context["clock"] = 0
    context["pose"] = []
    out = torch.zeros(len(n_pred),int(n_pred.max()),2)
    for i,h in enumerate(n_pred.tolist()):
        n = int(obs_mask[i].sum())
        xy = np.rint(obs_coords[i,:n].numpy()*SIZE)
        frames = images[i,:n].numpy()
        path,theta,projection,radius = forecast(frames,xy,demos[i,:,:n+h].numpy(),drift_est[i].numpy(),
                        probe[i].numpy(),centers[i,:,:n+h].numpy())
        context["pose"].append((theta,projection,radius))
        out[i,:h] = torch.tensor(path/SIZE)
        out[i,h:] = out[i,h-1]
    return out.clamp(0,1)
