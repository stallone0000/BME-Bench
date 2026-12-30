import numpy as np
from scipy.spatial.transform import Rotation
from numba import njit


@njit
def trace(p,f,k,depth):
    h,w = depth.shape
    z = np.full((h,w), np.inf)
    which = np.full((h,w), -1)
    bary = np.empty((h,w,3))
    u = p[:,0]*k[0,0]/p[:,2]+k[0,2]
    v = p[:,1]*k[1,1]/p[:,2]+k[1,2]
    for i in range(len(f)):
        a,b,c = f[i]
        x,y = u[a], v[a]
        bx,by,cx,cy = u[b]-x,v[b]-y,u[c]-x,v[c]-y
        det = bx*cy-cx*by
        if abs(det)<1.e-10:
            continue
        for j in range(max(0,int(np.ceil(min(y,v[b],v[c])))),min(h,1+int(max(y,v[b],v[c])))):
            for l in range(max(0,int(np.ceil(min(x,u[b],u[c])))),min(w,1+int(max(x,u[b],u[c])))):
                if depth[j,l]<=0:
                    continue
                t = ((l-x)*cy-(j-y)*cx)/det
                q = ((j-y)*bx-(l-x)*by)/det
                if t>=0 and q>=0 and t+q<=1:
                    aa,bb,cc = (1-t-q)/p[a,2],t/p[b,2],q/p[c,2]
                    zz = 1/(aa+bb+cc)
                    if zz<z[j,l]:
                        z[j,l] = zz
                        which[j,l] = i
                        bary[j,l,0],bary[j,l,1],bary[j,l,2] = aa*zz,bb*zz,cc*zz
    return which,bary



def bootstrap(frame,x,B,initial,sensor):
    # Local triangle search using descriptor projection, independent of pose.
    s,r,t = initial
    f = frame['F']
    src,dst = frame['src'],frame['dst']
    leading = np.argmax(dst@src.T,axis=1)
    ring = [[] for _ in range(len(x))]
    for i,face in enumerate(f):
        for j in face:
            ring[j].append(i)
    count = np.array([len(ring[j]) for j in leading])
    pairs = np.repeat(np.arange(len(count)),count)
    faces = f[np.concatenate([ring[j] for j in leading])]
    Q = src[faces]
    rhs = np.einsum('ijk,ik->ij',Q,dst[pairs])
    blend = np.einsum('ijk,ik->ij',np.linalg.inv(Q@Q.transpose(0,2,1)),rhs)
    cost = (1-(blend*rhs).sum(1))+(np.minimum(blend,0)**2).sum(1)
    ii = np.lexsort((cost,pairs))[np.cumsum(count)-count]
    alpha = blend[ii].clip(0)
    alpha /= alpha.sum(1,keepdims=True)
    quality = np.clip((np.sort(alpha,1)[:,1]-.02)*8,.02,1)
    tri = faces[ii]
    base = np.einsum('ij,ijk->ik',alpha,x[tri])
    mode = np.einsum('ij,ijkl->ikl',alpha,B[tri])
    y = frame['target']
    bias = (y/y[:,2:])[:,:,None]*sensor[frame['sample'],None,:]
    c = np.zeros(B.shape[2])
    b = np.zeros(4)
    eye = np.eye(3)
    for it in range(15):
        q = (base+mode@c)@r.T
        err = q+t-y*s+bias@b
        J = np.concatenate([np.cross(q[:,None,:],eye),np.broadcast_to(eye,(len(q),3,3)),
                            -y[:,:,None],r@mode,bias],2)
        width = max(.5,6*.76**it)
        weight = quality/(1+(err**2).sum(1)/width**2)**2
        jj = J.reshape(-1,J.shape[2])
        wj = jj.T*weight.repeat(3)
        ridge = np.r_[np.full(7,.0001),np.full(len(c),.1),np.full(4,.4)]*max(1,8-it)
        step = np.linalg.solve(wj@jj+np.diag(ridge),-wj@err.ravel()-ridge*np.r_[np.zeros(7),c,b])
        r = Rotation.from_rotvec(step[:3]).as_matrix()@r
        t = t+step[3:6]
        s += step[6]
        c += step[7:-4]
        b += step[-4:]
    return s,r,t,c,b


def detector(frame):
    d,k = frame['depth'],frame['K']
    row,col = np.nonzero(d)
    u,v = (col-k[0,2])/90,(row-k[1,2])/66
    return np.stack([u+.18*np.sin(12*u),v+.18*np.sin(11*v),u*v+.12*np.cos(9*(u-v)),u*u+v*v+.16*np.sin(10*(u+v))],axis=1)



def phases(frame):
    row = np.nonzero(frame['depth'])[0]
    code = frame['line'][row]
    for tau in (-1,1):
        take = code==tau
        pick = take[frame['sample']]
        yield dict(frame, depth=frame['depth']*(frame['line']==tau)[:,None],
                   cloud=frame['cloud'][take], target=frame['target'][pick],
                   dst=frame['dst'][pick],sample=(take.cumsum()-1)[frame['sample'][pick]])


def midpoint(views):
    (a,u,x,_),(b,v,y,_) = views
    half = .5*Rotation.from_matrix(v@u.T).as_rotvec()
    return np.sqrt(a*b),Rotation.from_rotvec(half).as_matrix()@u,(x+y)/2


def state(frame,front,rate,commit):
    # The three probe equations identify a vector-valued nonlinear compliance.
    global history
    if int(frame['epoch'])==0:
        history = (np.zeros(3),[],[])
    lag,loads,forces = history
    drive = np.r_[frame['load'],frame['pressure']]+.56*rate+.92*lag+.24*np.tanh(front[:3])
    offset = .42*np.tanh(front[3:9]-frame['memory'][16:])
    if len(front)==22:
        bed = front[16:]
        if commit:
            loads.append(drive)
            forces.append(bed+.24*bed**3-offset)
    else:
        gain = np.linalg.solve(loads,forces)
        force = drive@gain+offset
        bed = force.copy()
        for _ in range(8):
            bed -= (bed+.24*bed**3-force)/(1+.72*bed**2)
    if commit:
        history = (.74*lag+.26*rate,loads,forces)
    return np.r_[front[:16],bed]


def equations(frame,x,B,active,view,c,reg,it):
    s,r,t,drift = view
    f,k,d = (frame[key] for key in ('F','K','depth'))
    target = frame['cloud']
    rays = target/target[:,2,None]
    sensor = frame['sensor']
    nb = 6
    q = (x+B@c) @ r.T
    p = q+t
    which,bary = trace(p,f,k,d)
    ok = which[d>0]>=0
    faces = f[which[d>0][ok]]
    bc = bary[d>0][ok]
    a,b,e = p[faces].transpose(1,0,2)
    normal = np.cross(b-a,e-a)
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    y = target[ok]
    corrected = y*s-rays[ok]*(sensor[ok]@drift)[:,None]
    pt = np.einsum('ij,ijk->ik',bc,p[faces])
    resid = np.einsum('ij,ij->i',normal,pt-corrected)
    # Linearize normal distance to the current front triangle.
    slope = np.einsum('ij,ij->i',normal,rays[ok])
    J = np.empty((len(y),11+len(c)))
    J[:,:3] = np.cross(pt-t,normal)
    J[:,3:6] = normal
    J[:,6] = -(normal*y).sum(1)
    J[:,-4:] = slope[:,None]*sensor[ok]
    J[:,7:-4] = np.einsum('ij,ik,ijkm->im',bc,normal@r,B[faces])
    # Under noisy axial range a grazing patch has a lower normal variance.
    # Anneal the geometric tolerance as the projected faces settle.
    # Keep a small normal-distance floor at the silhouette.
    spread = max(.048,.5*(1-it/7))
    variance = slope*slope + spread*spread
    # Reject large axial spikes even on nearly front-facing tissue.
    w = 1/(variance+(resid/max(.16,0.5*(1-it/10)))**2)
    # Weak shrinkage avoids suppressing overlapping smooth responses.
    prior = reg * .002
    prior[7+nb:] *= 1/np.sqrt(.15+c[nb:]**2)
    prior *= (1+max(0,7-it)**2)
    prior[7+active:]=.12**2/.04**2
    prior = np.r_[prior,np.full(4,.005 if it>=9 else 2.)]
    H = J.T@(J*w[:,None])
    rhs = -J.T@(w*resid)
    # Differentiate the projected descriptor field through the current ray hits.
    select = frame['sample']
    live = select[ok[select]]
    vi = f[which[d>0][live]]
    lam = bary[d>0][live]
    pt = np.einsum('ij,ijk->ik',lam,p[vi])
    feat = frame['src'][vi]
    feat0 = np.einsum('ij,ijk->ik',lam,feat)
    leng = np.linalg.norm(feat0,axis=1)
    feat0 /= leng[:,None]
    obs = frame['dst'][ok[select]]
    dot = (obs*feat0).sum(1)
    # Geometry with coordinates relative to the first vertex and camera ray.
    D = np.concatenate([p[vi[:,1:]]-p[vi[:,:1]],rays[live,None]],1)
    # Tangent map for unit descriptors.
    A = feat[:,1:]-feat[:,:1]
    A -= np.einsum('ijk,ik->ij',A,feat0)[:,:,None]*feat0[:,None]
    A /= leng[:,None,None]
    G = np.linalg.inv(D)[:,:,:2] @ A
    # First two singular modes span the feature gradients.
    u,sv,vh = np.linalg.svd(G,full_matrices=False)
    g = u.transpose(0,2,1)[:,:2] * np.minimum(sv[:,:2,None],.55)
    rr = np.einsum('ijk,ik->ij',vh[:,:2],obs-feat0)
    ww = (np.clip((dot-.28)/.38,0,1)**2)*4.5
    JJ = np.empty((len(g),2,J.shape[1]))
    JJ[:,:,:3] = np.cross((pt-t)[:,None],g)
    JJ[:,:,3:6] = g
    JJ[:,:,6] = 0.
    JJ[:,:,-4:] = 0
    JJ[:,:,7:-4] = np.einsum('ijk,ikl->ijl',g@r,np.einsum('ij,ijkl->ikl',lam,B[vi]))
    J2 = JJ.reshape(-1,J.shape[1])
    H += J2.T@(J2*ww.repeat(2)[:,None])
    rhs -= J2.T@(ww[:,None]*rr).ravel()
    rhs[7:] -= prior[7:]*np.r_[c,drift]
    return H+np.diag(prior+.0001),rhs


def solve(frame,initial):
    pair,x,B,views,c,rate = prepared
    active = len(c)
    B = B[:,:,:active]
    # Linear nuisance regression with independent quadrature components.
    phase=6*frame["material"]
    B=np.concatenate((B, np.concatenate([np.eye(3)*fn(phase)[:,:,None] for fn in (np.cos,np.sin)],axis=2)),axis=2)
    global forecast, probes, baseline_phase, sensitivity
    # One-step plug-in estimate. During probing refit both harmonics freely.
    # In covered views use the forecast as a fixed external displacement.
    if active==16:
        x=x+B[:,:,-6:]@forecast
        B=B[:,:,:active]
    else:
        c=np.r_[c,np.zeros(6)]
    nb,s = 6,initial[0]
    reg = np.r_[np.zeros(7),np.ones(nb),np.full(len(c)-nb,2.)]
    # Pool local evidence using the strongest, spatially separated observations.
    import torch
    from models.operators import attention
    conf = frame['confidence']
    order = np.argsort(-conf.max(0))
    tiles = np.floor(frame['target'][order,:2]*s/10)
    picks = order[np.unique(tiles,axis=0,return_index=True)[1]][:256]
    key = torch.from_numpy(frame['dst'][picks])
    query = torch.from_numpy(frame['src'])
    response,_ = attention(query*np.sqrt(key.size(1))/.08,key,key)
    agreement = (query*response).sum(1).numpy().clip(0,1)
    energy = np.sum(B[:,:,nb:]**2,axis=1)
    coverage = (agreement @ energy)/energy.sum(0)
    reg[7+nb:] *= np.clip(.34/(coverage+.06),.65,2.8)

    # Two pose and calibration blocks, one midpoint field and a rate block.
    # Map local normal equations into these common coordinates.
    size = 22+len(c)+3
    maps = []
    for i in range(2):
        M = np.zeros((11+len(c),size))
        M[:7,i*11:i*11+7] = np.eye(7)
        M[-4:,i*11+7:i*11+11] = np.eye(4)
        M[7:-4,22:-3] = np.eye(len(c))
        M[7:10,-3:] = (2*i-1)*np.eye(3)
        maps.append(M)
    for it in range(20):
        H = np.zeros((size,size))
        rhs = np.zeros(size)
        for i,M in enumerate(maps):
            motion = c.copy()
            motion[:3] += (2*i-1)*rate
            A,b = equations(pair[i],x,B,active,views[i],motion,reg,it)
            H += M.T@A@M
            rhs += M.T@b
        delta = np.linalg.solve(H,rhs)
        delta /= max(1.,abs(delta[22:]).max()/.9,abs(delta[[6,17]]).max()/.08)
        for i,M in enumerate(maps):
            step = M@delta
            s,r,t,drift = views[i]
            views[i] = (s+step[6],Rotation.from_rotvec(step[:3]).as_matrix()@r,
                        t+step[3:6],np.clip(drift+step[-4:],-.9,.9))
        c += delta[22:-3]
        rate += delta[-3:]
        if np.max(abs(delta))<2.e-5 and it>=14:
            break
    s,r,t = midpoint(views)
    angles = Rotation.from_matrix(r@initial[1].T).as_euler('XYZ')
    command = state(frame,c[:active],rate,True)
    # Estimate load sensitivity from principal phase residuals by orthogonal regression.
    e=int(frame['epoch'])
    if e==0:
        probes=[]
        baseline_phase=np.zeros(3)
    if e<3:
        probes.append(np.arctan2(c[-6:-3],c[-3:])-baseline_phase)
    if e==2:
        shifts=np.angle(np.exp(1j*(np.array(probes[1:])-probes[0])))
        left,_,right=np.linalg.svd(frame['past_load'].T@shifts,full_matrices=False)
        sensitivity=4.25*left@right
    baseline_phase+=2.1+.55*np.r_[frame['load'],frame['pressure']]+.60*rate+.35*np.tanh(command[16:19])
    if e>=2:
        theta=probes[0]+baseline_phase+frame['load']@sensitivity
        forecast=.055*np.r_[np.sin(theta),np.cos(theta)]
    return s,angles,t-initial[2],command[:nb],command[nb:]


def balance(frame,initial,idx,w):
    global prepared
    from scipy.spatial import cKDTree
    v = frame['V']
    basis = np.concatenate([frame['bulk'],frame['gate'][:,None,None]*frame['local']],2)
    ref = v + basis@(.65*frame['memory'])
    active = 22 if int(frame['epoch'])<3 else 16
    pair = list(phases(frame))
    views,coefs = [],[]
    for sample in pair:
        sample['sensor'] = detector(sample)
        s,r,t,c,b = bootstrap(sample,ref,basis[:,:,:active],initial,sample['sensor'])
        views.append((s,r,t,b))
        coefs.append(c)
    rate = (coefs[1][:3]-coefs[0][:3])/2
    c = np.mean(coefs,axis=0)
    prepared = pair,ref,basis,views,c,rate
    s,r,t = midpoint(views)
    points = (ref+basis@state(frame,c,rate,False))@r.T+t
    u,_,vt = np.linalg.svd((points-points.mean(0)).T@(v-v.mean(0)))
    rot = u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    pose = (v-v.mean(0))@rot.T + points.mean(0)
    y = frame['target']*s
    # Entropy reweighting of nearby surface nominations.
    _,near = cKDTree(pose).query(y,6)
    picks = np.arange(len(y))%6
    ids = near[np.arange(len(y)),picks]
    error = y-pose[ids]
    moment = np.column_stack([error,np.cross(pose[ids]-pose.mean(0),error)/40])
    weights = np.exp(-np.square(np.linalg.norm(error,axis=1)/7))
    for _ in range(12):
        mu = moment.T@weights
        hess = moment.T@(moment*weights[:,None])
        step = np.linalg.solve(hess+.1*np.eye(6),mu)
        weights *= np.exp(np.clip(-moment@step,-3,3))
        if np.linalg.norm(mu)<1e-5:
            break
    if weights.sum() > 14*weights.max() and .5<s<2:
        return s,ids,weights/weights.max()
    return initial[0],idx,w/w.max()
