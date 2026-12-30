"""Joint inversion of line-interleaved cine and two-pool preparation."""
import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from native import render, backward


def fit(c, lib):
    W, R, B = c['weights'], c['spatial'], c['basis']
    obs, mix, profile = c['cine'], c['mix'], c['profile']
    T,Z,H,Y = obs.shape
    N,M = W.shape
    if T < 3:
        return np.zeros((T,M,3)),np.ones((T,M,3)),c['peak'].copy()
    pitch, sigma = c['spacing'], float(c['noise'])
    t, tag, E = c['time'], c['tag'], c['recovery']
    wave = tag[:,:3]
    eye = np.eye(3)
    plane = np.array([[2.,-1.,-1.],[0.,1.,-1.]])/np.sqrt([[6.],[2.]])
    rec = np.empty((T,N,16))
    prep = np.empty_like(obs)
    g = np.empty((T,N,13))
    mag = np.ones((T,N,2))
    pred = np.empty_like(obs)
    gain_basis = c['sensitivity'][None,:,None,None]
    pair_basis = c['folding'][None,:,None,None]
    mean = .5*(mix+c['alternate'])
    diff = .5*(mix-c['alternate'])
    decay = np.exp(-np.diff(t)[:,None]/c['relax'])
    power = float(c['power'])
    gram = W.T@W+14*np.einsum('nmi,nki->mk',R,R)
    eig, vec = np.linalg.eigh(gram)
    L = (vec*(eig+.15)**(-.4))@vec.T
    units = np.array([.52,.42,.42,.066,.095])
    # Anatomical regularization of the time-independent fields. Leave free
    # the long-axis trends of shortening and rotation, plus the wall mean.
    axis = B[:,:,2].mean(0)
    axis /= np.linalg.norm(axis)
    loc = c['nodes']-c['nodes'].mean(0)
    height = loc@axis
    er = loc-height[:,None]*axis
    er /= np.linalg.norm(er,axis=1)[:,None]
    frame = np.stack([er,np.cross(axis,er),np.tile(axis,(M,1))],axis=1)
    h = height/max(np.ptp(height)*.5,1.)
    dist = np.sum((loc[:,None]-loc[None])**2,2)
    kernel = np.exp(-dist/800.)
    I = np.eye(M)
    # Allow localized, delayed sectors to shorten less. Smooth the
    # residual in material coordinates within each wall.
    def precision(trend,regional,local):
        return np.linalg.inv(trend+regional**2*kernel+local**2*I)
    modes = np.array([precision(4.,.62,.57),
                      precision(1.+5*np.outer(h,h),.65,.33),
                      precision(4.+4*np.outer(h,h),.45,.36),
                      precision(.08,.032,.038),
                      precision(.002,.010,.026),
                      precision(.00045,.032,.008)])
    coupling = np.eye(6)
    coupling[0,5] = -16.
    coupling[3,5] = 1.
    coupling[4,3] = .09
    modes *= sigma**2

    ghosts = []
    live = c['valid'].copy()

    # Parameters are scaled by their approximate readout sensitivities.
    def unpack(x):
        a = c['peak']+.09*x[:N]
        b, leak, drive = .013*x[N:N+T], .012*x[N+T:N+2*T], .046*x[N+2*T:N+3*T-1]
        return a,b,leak,drive,x[N+3*T-1:N+3*T-1+T*Z].reshape(T,Z)*.05,x[N+3*T-1+T*Z:]

    def motion(x):
        peak = (L@x[:5*M].reshape(M,5))*units
        lag = .04+.027*x[5*M:6*M]
        bulk = .078*x[6*M:].reshape(T-1,3)
        age = np.maximum(t[:,None]-lag,1e-10)
        theta = np.pi*age**power
        A = np.sin(theta)**2
        A[0] = 0.
        S = np.zeros_like(A)
        for k in range(1,T):
            S[k] = A[k]+decay[k-1]*(S[k-1]-A[k])
        z = np.empty((T,M,5))
        z[:,:,:3] = A[:,:,None]*peak[:,:3]
        z[1:,:,:3] += bulk[:,None]
        z[:,:,3:] = S[:,:,None]*peak[:,3:]
        def pull(v):
            gp = np.concatenate([(v[:,:,:3]*A[:,:,None]).sum(0),(v[:,:,3:]*S[:,:,None]).sum(0)],axis=1)
            ga = (v[:,:,:3]*peak[:,:3]).sum(-1)
            gs = (v[:,:,3:]*peak[:,3:]).sum(-1)
            for k in range(T-1,0,-1):
                ga[k] += gs[k]*(1-decay[k-1])
                gs[k-1] += gs[k]*decay[k-1]
            glag = -(ga[1:]*np.sin(2*theta[1:])*power*theta[1:]/age[1:]).sum(0)
            return np.r_[(L.T@(gp*units)).ravel(),.027*glag,.078*v[1:,:,:3].sum(1).ravel()]
        local = np.einsum('mij,mj->mi',frame,peak[:,:3])
        fields = np.column_stack((local,peak[:,3:],lag-.04))@coupling.T
        penalty = np.einsum('imn,ni->mi',modes,fields)
        prior = .5*np.sum(penalty*fields)
        grad = penalty@coupling
        grad[:,:3] = np.einsum('mij,mi->mj',frame,grad[:,:3])
        rp = np.zeros_like(x)
        rp[:5*M] = (L.T@(grad[:,:5]*units)).ravel()
        rp[5*M:6*M] = .027*grad[:,5]
        return z,pull,prior,rp

    def half_rows(v):
        return np.roll(v,H//2,axis=2)

    def paired(v):
        return np.roll(v,(Z//2,Y//2),axis=(1,3))

    def objective(x, delta, final):
        a,b,leak,drive,alpha,params = unpack(x)
        z,pull,reg,rg = motion(params)
        d = z[:,:,:3]
        G = eye + np.einsum('tmi,nmj->tnij',d,R)
        invT = np.linalg.inv(G).swapaxes(-1,-2)
        J = np.linalg.det(G)
        width = c['width']*np.exp((W@z[:,:,3:])@plane)
        A = (G@B)*width[:,:,None,:]
        Q = (invT@B)/width[:,:,None,:]
        P = Q@Q.swapaxes(-1,-2)
        rec[:,:,:3] = c['center']+W@d
        phase = np.einsum('tni,ti->tn',rec[:-1,:,:3],wave)+tag[:,3,None]
        proj = np.einsum('tnij,ti->tnj',A[:-1],wave)
        vis = np.exp(-.5*(proj**2).sum(-1))
        depth = tag[:,4,None]*np.exp(drive[:,None])
        keep = np.stack([1-depth*(1+vis*np.cos(phase)),1-depth*c['bound']],axis=2)
        for j in range(T-1):
            mag[j+1] = 1+np.einsum('nij,nj->ni',E[j],keep[j]*mag[j]-1)
        rec[:,:,3] = mag[:,:,0]*a/J
        rec[:,:,4:13] = P.reshape(T,N,9)
        rec[:,:,13:] = 3.75*np.sqrt((A*A).sum(-1))
        for j in range(T):
            prep[j] = render(lib,(Z,H,Y),pitch,rec[j])
        gain = np.exp(b[:,None,None,None]*gain_basis)
        slabs = np.einsum('kzi,kihw->kzhw',profile,prep)
        base = gain*(np.einsum('ztk,kzhw->tzhw',mean,slabs)
                     +half_rows(np.einsum('ztk,kzhw->tzhw',diff,slabs)))
        alias = pair_basis*paired(base)
        pred[:] = base+leak[:,None,None,None]*alias
        residual = pred-obs
        for j,k,shift,axis in ghosts:
            residual[j,k] += alpha[j,k]*np.roll(pred[j,k],shift,axis)
        residual *= live
        if final:
            loss = .5*np.sum(residual**2)
            v = residual
        else:
            den = np.sqrt(1+(residual/delta)**2)
            loss = delta**2*(den-1).sum()
            v = residual/den
        galpha = np.zeros_like(alpha)
        for j,k,shift,axis in ghosts:
            adj = np.roll(v[j,k],-shift,axis)
            galpha[j,k] = (adj*pred[j,k]).sum()
            v[j,k] += alpha[j,k]*adj
        gl = np.einsum('tzhw,tzhw->t',v,alias)
        v += paired(v*pair_basis*leak[:,None,None,None])
        gb = np.einsum('tzhw,tzhw,z->t',v,base,c['sensitivity'])
        u = np.einsum('ztk,tzhw->kzhw',mean,v*gain)
        u += np.einsum('ztk,tzhw->kzhw',diff,half_rows(v*gain))
        cot = np.einsum('kzi,kzhw->kihw',profile,u,order='C')
        for j in range(T):
            g[j] = backward(lib,pitch,rec[j],cot[j])
        pgrad = g[:,:,4:].reshape(T,N,3,3)
        sym = pgrad+pgrad.swapaxes(-1,-2)
        gG = -(P@sym)@invT - (g[:,:,3]*rec[:,:,3])[:,:,None,None]*invT
        gw = -np.sum(Q*(sym@Q),axis=-2)
        ga = (g[:,:,3]*mag[:,:,0]/J).sum(0)
        # Carry future free and bound spin sensitivities through all RF pulses.
        gm = np.zeros_like(mag)
        gm[:,:,0] = g[:,:,3]*a/J
        for j in reversed(range(T-1)):
            carry = np.einsum('nij,ni->nj',E[j],gm[j+1])
            gm[j] += carry*keep[j]
            gm[j+1] = carry*mag[j]
        gdrive = (gm[1:]*(keep-1)).sum((1,2))
        scale = gm[1:,:,0]*depth*vis
        g[:-1,:,:3] += (scale*np.sin(phase))[:,:,None]*wave[:,None]
        # Packet visibility contributes to both intrinsic width and spatial strain.
        gp = (scale*np.cos(phase))[:,:,None]*proj
        gw[:-1] += gp*proj
        gG[:-1] += wave[:,None,:,None]*np.einsum('nij,tnj->tni',B,gp*width[:-1])[:,:,None,:]
        gd = W.T@g[:,:,:3] + np.einsum('tnij,nmj->tmi',gG,R)
        gz = np.concatenate((gd,W.T@(gw@plane.T)),axis=2)
        ra = sigma**2*(a-c['peak'])/(.12*c['peak'])**2
        loss += reg+.5*ra@(a-c['peak'])
        return loss,np.r_[.09*(ga+ra),.013*gb,.012*gl,.046*gdrive,.05*galpha.ravel(),pull(gz)+rg]

    def identify(x):
        ghosts.clear()
        live[:] = c['valid']
        alpha = np.zeros((T,Z))
        for j,k in np.ndindex(T,Z):
            v = live[j,k]
            if not v.any():
                continue
            r = obs[j,k]-pred[j,k]
            cut = 4*sigma
            def penalty(res):
                return np.sum(np.minimum(abs(res),cut)**2 + 2*cut*np.maximum(abs(res)-cut,0.))
            initial = penalty(r*v)
            best = (6*sigma)**2
            winner = None
            for axis,shift in np.ndindex(2,9):
                gh = np.roll(pred[j,k],shift+6,axis)*v
                norm = np.linalg.norm(gh)+1.e-14
                score = initial-penalty(r*v-.19*gh)
                if score>best:
                    best,winner = score,(shift+6,axis,gh,norm)
            if winner:
                shift,axis,gh,norm = winner
                q = .20
                for _ in range(4):
                    q += np.sum(gh*np.clip(r-q*gh,-4*sigma,4*sigma))/norm**2
                alpha[j,k] = np.clip(q,.15,.25)
                ghosts.append((j,k,shift,axis))
                r -= alpha[j,k]*gh
            live[j,k] &= abs(r)<.18
        x[N+3*T-1:N+3*T-1+T*Z] = alpha.ravel()/.05

    offset = N+3*T-1+T*Z
    bounds = list(zip((.04-c['peak'])/.09,(1.-c['peak'])/.09))
    bounds += [(-.2/.013,.2/.013)]*T+[(-20.,20.)]*T+[(-.12/.046,.12/.046)]*(T-1)
    bounds += [(0.,5.)]*(T*Z)
    bounds += [(None,None)]*(5*M)+[(-.04/.027,.1/.027)]*M+[(None,None)]*((T-1)*3)
    x = np.zeros(len(bounds))
    for stage,(delta,count) in enumerate([(.053,36),(.018,48),(sigma,132)]):
        if stage:
            objective(x,delta,False)
            identify(x)
            bounds[N+3*T-1:offset] = [(0.,5.)]*(T*Z)
            for j,k,_,_ in ghosts:
                bounds[N+3*T-1+j*Z+k] = (3.,5.)
        x,_,_ = fmin_l_bfgs_b(objective,x,args=(delta,stage==2),bounds=bounds,
                              m=25,maxiter=count,factr=2,pgtol=1e-8)
    a,_,_,_,_,params = unpack(x)
    z = motion(params)[0]
    return z[:,:,:3].copy(),np.exp(z[:,:,3:]@plane),a
