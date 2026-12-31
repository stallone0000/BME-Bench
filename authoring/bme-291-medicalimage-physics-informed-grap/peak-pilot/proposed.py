def transport(d, nodes):
    """Represent local velocity by no-slip displacement and circulation modes.

    A section has a small disk basis D. T couples its coefficients along
    the artery, including the lift of axial changes into transverse flow.
    """
    from numpy.polynomial.legendre import legvander, legder
    R = d.radius[:,None]
    U = d.flux/(np.pi*R**2)
    x,y = np.moveaxis(d.uv[nodes],2,0)
    r = x*x+y*y
    q = 1-r
    area = d.area[nodes]
    along = np.concatenate([d.slope[nodes],np.ones((*x.shape,1))],axis=2)
    profile = U*q*(1+.43*r)
    profile *= d.flux/np.sum(area*profile,axis=1,keepdims=True)
    base = along*profile[:,:,None]
    span = np.ptp(d.z)/2
    s = (d.z-np.mean(d.z))/span
    z = legvander(s,5)
    dz = (z[:,:5] @ legder(np.eye(6),axis=0))/span
    # Short-scale changes in the jet may drive strong local redistribution.
    offset = s[:,None]-np.linspace(-.66,.66,6)
    bumps = np.exp(-.5*(offset/.215)**2)
    db = -offset*bumps/(.215**2*span)
    blocks, maps = [], []
    start = 0
    def expand(mode, scales, pulse=0., lift=None):
        nonlocal start
        p = len(scales)
        values, deriv = z[:,:p]*scales, dz[:,:p]*scales
        if pulse:
            values = np.c_[values,bumps*pulse]
            deriv = np.c_[deriv,db*pulse]
        blocks.append(mode)
        maps.append((start,values))
        if lift is not None:
            blocks.append(lift)
            maps.append((start,deriv))
        start += values.shape[1]

    zero = x*0
    def plane(a,b):
        return np.stack((a,b,zero),axis=2)
    def displace(f,a,b,scales,pulse=0):
        axial = U*f
        axial -= profile*(area*axial).sum(1,keepdims=True)/d.flux
        expand(along*axial[:,:,None],scales,pulse,plane(U*R*a,U*R*b))

    # Gradients of disk potentials vanish on the lateral boundary.
    h = q*q/4
    displace(q*(1.5*r-.5),h*x,h*y,[.21,.14,.10,.09,.05,.018])
    for a,b,i,j in [(x,zero,1.,0.),(zero,y,0.,1.)]:
        displace(q*(a+b),h*i,h*j,[.33,.22,.15,.12,.066,.022],.19)
        displace(2*(a+b)*q*(1-3*r),-4*h*r*i,-4*h*r*j,[.095,.074,.055,.014])
    for a,b in [(x,-y),(y,x)]:
        displace(q*(x*a+y*b),h*a,h*b,[.19,.13,.09,.055,.014])

    # Independent cross-sectional circulation.
    for f,fx,fy,std,pulse in [
        (1,0,0,[.087,.061,.044,.033,.010,.009],.039),
        (x,1,0,[.12,.09,.06,.046,.023,.011],.061),
        (y,0,1,[.12,.09,.06,.046,.023,.011],.061),
        (x*x-y*y,2*x,-2*y,[.076,.046,.032,.008],0),
        (2*x*y,2*y,2*x,[.076,.046,.032,.008],0),
        (r,2*x,2*y,[.055,.034,.010],0)]:
        expand(plane(U*q*(-4*y*f+q*fy),U*q*(4*x*f-q*fx)),std,pulse)

    transform = np.zeros((len(s),len(maps),start))
    for j,(i,v) in enumerate(maps):
        transform[:,j,i:i+v.shape[1]] = v
    return base,np.stack(blocks,axis=3),transform


def rotation(alpha,beta):
    """Local-to-tilted rotation and its two derivatives for column vectors."""
    c,s = np.cos(alpha),np.sin(alpha)
    u,v = np.cos(beta),np.sin(beta)
    z = c*0
    def mat(*rows):
        return np.array(rows).transpose(2,0,1)
    return (mat([u,v*s,v*c],[z,c,-s],[-v,u*s,u*c]),
            mat([z,v*c,-v*s],[z,-s,-c],[z,u*c,-u*s]),
            mat([-v,u*s,u*c],[z,z,z],[-u,-v*s,-v*c]))


def initialize_low(d,field,slab,gain,sigma,channel,theta):
    """Search separate wrap basins for each slab on a common field."""
    from itertools import product
    freq,fold,valid,obs,rot,index = channel
    K = len(field)
    k = np.arange(K)[:,None]
    candidates = np.array(list(product([-.17,.17],[-.095,.095],[-.095,.095])))
    matrices = d.axes@rotation(*candidates[:,1:].T)[0]
    scores = []
    for (dt,_,_),A in zip(candidates,matrices):
        phase = (field@A.T)*(freq*(1+dt))
        src = 1+gain[...,None]*(np.exp(1j*phase)-1)
        err = obs-.76*src-.24*rot*src[k,fold]
        chi = (abs(err)**2).sum(2)/(sigma**2+.19**2)
        scores.append(np.bincount(slab,(valid*np.log1p(chi/9)).sum(1)))
    best = np.argmin(scores,axis=0)
    theta[index[:,:3]] = candidates[best[slab]]


def reconstruct(data, corrected):
    """Joint complex fit. Each channel contributes section-local normal
    matrices. Only the much smaller axial and slab systems are coupled.
    """
    from scipy.linalg import solve
    d = data
    K = len(d.z)
    ids = np.flatnonzero(~d.wall)
    nodes = ids[np.argsort(d.section[ids])].reshape(K,-1)
    k = np.arange(K)[:,None]
    inverse = np.zeros(len(d.pos),int)
    inverse[nodes] = np.arange(nodes.shape[1])
    slab = d.slab[nodes[:,0]]
    H = slab.max()+1
    base,D,T = transport(d,nodes)
    P = T.shape[-1]
    # Last five columns for each acquisition are calibration increments.
    W = P+10*H
    theta = np.zeros(W)
    prior = np.r_[np.full(P,.82),np.tile([.19,.12,.12,.15,.12],2*H)]
    bound = np.array([.25,.175,.175,.18,.16])
    gain = d.gain[nodes]
    sigma = d.sigma[nodes]
    phase = corrected[nodes]
    acquisitions = []
    for a,V in enumerate([d.venc,d.high]):
        fold = inverse[d.fold[nodes,a]]
        freq = np.pi/V
        valid = np.isfinite(phase[:,:,a,0])
        z = np.nan_to_num(d.magnitude[nodes,a])*np.exp(1j*freq*np.nan_to_num(phase[:,:,a]))
        bg = np.nan_to_num(d.measure[nodes,a]-phase[:,:,a])
        # Recover the background at a masked donor too.
        bg[~valid] = 0
        acquisitions.append((freq,fold,valid,z,bg))
    # Background for donors missing in both acquisitions is unobserved.
    # It is quadratic and common to both acquisitions.
    pos = d.pos[nodes]
    x,y,z = np.moveaxis((pos-pos.mean((0,1)))/.01,2,0)
    poly = np.stack([x*0+1,x,y,z,x*x,x*y,x*z,y*y,y*z,z*z],axis=2)
    valid = acquisitions[0][2] | acquisitions[1][2]
    bg = np.where(acquisitions[0][2][...,None],acquisitions[0][4],acquisitions[1][4])
    bg = poly@np.linalg.lstsq(poly[valid],bg[valid],rcond=None)[0]
    channels = []
    for a,(freq,fold,valid,z,_) in enumerate(acquisitions):
        rot = np.exp(1j*freq*(bg[k,fold]-bg))
        indices = P+5*(a*H+slab)[:,None]+np.arange(5)
        channels.append((freq,fold,valid,z,rot,indices))

    def velocity():
        co = T@theta[:P]
        return base+(D.reshape(K,-1,D.shape[3])@co[:,:,None]).reshape(base.shape)

    field = base
    for step,extra in enumerate([.42,.26,.14,.08,.04,.27,.19,.12,.065,.025,0,0,0,0]):
        if step == 5:
            initialize_low(d,field,slab,gain,sigma,channels[0],theta)
        lhs = np.diag(1/prior**2)
        rhs = -theta/prior**2
        for a,(freq,fold,valid,obs,rot,indices) in enumerate(channels):
            if a == 0 and step < 5:
                continue
            dt,alpha,beta,bias,ghost = theta[indices].T
            g = (.23+ghost)[:,None,None]
            rate = (1+dt)[:,None,None]
            A,Ax,Ay = [d.axes@mat for mat in rotation(alpha,beta)]
            v = field@A.transpose(0,2,1)
            nominal = gain+bias[:,None]
            f = np.clip(nominal,.18,.98)[:,:,None]
            fluid = np.exp(1j*freq*rate*v)
            src = 1+f*(fluid-1)
            dst = rot*src[k,fold]
            err = obs-((1-g)*src+g*dst)
            var = sigma**2+extra**2
            chi = np.sum(abs(err)**2,axis=2)/var
            weight = valid/var/(1+(chi/21)**5)
            if not a:
                weight *= [.05,.14,.45][step-5] if step<8 else 1.
            # Real phase derivatives, including the unknown orientation.
            J = np.empty((*v.shape,D.shape[3]+5))
            J[...,:-5] = (A[:,None]@D)*rate[...,None]
            J[...,-5] = v
            J[...,-4] = (field@Ax.transpose(0,2,1))*rate
            J[...,-3] = (field@Ay.transpose(0,2,1))*rate
            J[...,-2:] = 0
            C = (1j*freq*f*fluid)[...,None]*J
            C[...,-2] = (fluid-1)*((nominal>.18)&(nominal<.98))[...,None]
            C = (1-g[...,None])*C+(g*rot)[...,None]*C[k,fold]
            C[...,-1] = dst-src
            C *= np.sqrt(weight)[...,None,None]
            residual = err*np.sqrt(weight)[...,None]
            jac = C.view(float).reshape(K,-1,C.shape[-1],2).transpose(0,1,3,2).reshape(K,-1,C.shape[-1])
            gram = jac.transpose(0,2,1)@jac
            grad = jac.transpose(0,2,1)@residual.view(float).reshape(K,-1,1)
            L = T.reshape(-1,P)
            lhs[:P,:P] += L.T@(gram[:,:-5,:-5]@T).reshape(-1,P)
            rhs[:P] += L.T@grad[:,:-5].ravel()
            cross = gram[:,-5:,:-5]@T
            np.add.at(lhs[:, :P],indices,cross)
            np.add.at(lhs,(indices[:,:,None],indices[:,None,:]),gram[:,-5:,-5:])
            np.add.at(rhs,indices,grad[:,-5:,0])
        delta = solve(lhs,rhs,lower=True,assume_a='pos',check_finite=False)
        if step in (5,6):
            # Refine the selected basins before letting them change the field.
            delta[:P] = 0
        theta += delta
        cal = theta[P:].reshape(-1,5)
        np.clip(cal,-bound,bound,out=cal)
        field = velocity()
    result = np.zeros_like(d.pos)
    result[nodes] = field@d.axes.T
    return result
