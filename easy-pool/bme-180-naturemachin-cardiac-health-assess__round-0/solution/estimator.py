"""Robust registration on two calibration surfaces."""
import numpy as np

def initialize(data, valid, bank):
    b, c, n = data.shape
    lags = np.arange(-10, 11)
    t = np.arange(n)
    grid = (t-lags[:, None]).clip(0, n-1)
    # Orient each branch using the strongest electrical evidence. Downweight
    # the optical tail here because arrival delay is not yet estimated.
    loss = np.zeros((b, 2*9*len(lags)))
    for k in range(c):
        a = bank[:,:,k,grid].reshape(-1, n).copy()
        weight = .42 if k == c-1 else 1.
        w = valid[:,k] * (1+1.4*(abs(t-70)<28))
        wy = data[:,k]*w
        cost = w@(a*a).T - 2*wy@a.T
        cost -= (w@a.T-wy.sum(1,keepdims=True))**2/w.sum(1,keepdims=True).clip(1)
        loss += weight*cost
    arg = loss.reshape(b,2,-1).argmin(2).ravel()
    init = np.zeros((len(arg),5))
    init[:,0] = lags[arg%len(lags)]
    init[:,1] = (arg//len(lags)-4)/4
    return init

def clock(params, time, nc):
    delay,drive,stretch,recovery,pat = params.T[:,:,None,None]
    u = time[None,None,:] - delay
    r = u-70
    # Compact deformation around depolarization, smoothly fading into ST.
    q = np.clip((36-np.abs(r))/14,0,1)
    l = np.clip((r-34)/24,0,1)
    elect = (np.arange(nc) != nc-1)[None,:,None]
    dil = -r*q/(1+stretch)
    local = u + elect*(stretch*dil-recovery*l) - (~elect)*pat
    dlag = -np.ones_like(local)
    dlag += elect*((q-(np.abs(r)/14)*((q>0)&(q<1)))*stretch/(1+stretch)
                   +(recovery/24)*((l>0)&(l<1)))
    return local, (dlag, elect*dil/(1+stretch), -elect.astype(float)*l, elect.astype(float)-1)

def sample(table, mode, params, time, dense=False):
    count = table.shape[2]
    u, deriv = clock(params,time,count)
    u = u.clip(0,198.99999)
    x = u.astype(np.int64)
    f = u-x
    level = ((params[:,1]+1)*4).clip(0,7.99999)
    k = level.astype(int)
    w = (level-k)[:,None,None]
    row = mode[:,None,None]
    chan = np.arange(count)[None,:,None]
    def pair(dt):
        pos = (x+dt).clip(0,199)
        a = table[row,k[:,None,None],chan,pos]
        b = table[row,k[:,None,None]+1,chan,pos]
        return a+w*(b-a), 4*(b-a)
    y,vy = pair(0)
    z,vz = pair(1)
    if dense:
        a,_ = pair(-1)
        b,_ = pair(2)
        return y+.5*f*(z-a+f*(2*a-5*y+4*z-b+f*(3*(y-z)+b-a)))
    return y+(z-y)*f, vy+f*(vz-vy), z-y, deriv

def reconstruct(y,ids,lost,ref):
    order = np.argsort(ids)
    ids = ids[order]
    y = y[:,order]
    valid = (~lost[:,order]).repeat(25,-1).astype(float)
    b,c,n = y.shape
    table = ref[:,:,ids].copy()
    branch = np.tile([0,1],b)
    par = initialize(y,valid,table)
    # Evaluate both branch hypotheses per beat. Fit slow electrode drift
    # and device response jointly with the physiological variables.
    sub = np.r_[1:40:3,40:105,105:199:2]
    time = (sub-99.5)/100
    poly = np.polynomial.legendre.legvander(time,3).T
    data = y[:,:,sub].repeat(2,0)
    mask = valid[:,:,sub].repeat(2,0)
    m = len(par)
    bias = np.zeros((m,c,5))
    prior = np.zeros_like(bias)
    std = np.array([[.12,.11,.13,.10,.07]]*(c-1)+[[.055,.033,.04,.031,.02]])
    var = np.array([9.,.85,.114,5.4,3.2])**2
    def precision():
        return .043**2 / (std**2)
    best = np.arange(b)*2
    for step in range(10):
        if step in (5,8):
            prior[:,:,0] = np.median(bias[best,:,0],0)
            std[:-1,0] = .065 if step==5 else .052
            std[-1,0] = .036
        voltage, level, slope, jac = sample(table,branch,par,sub)
        gain = 1+bias[:,:,0,None]
        error = data - voltage*gain - bias[:,:,1:]@poly
        scale = [.18,.105,.075,.061][min(step,3)]
        wt = mask/np.sqrt(1+(error/scale)**2)
        # Normal equations with local nuisance blocks removed by elimination.
        design = np.empty((m,c,10,len(sub)))
        design[:,:,0] = gain*slope*jac[0]
        design[:,:,1] = gain*level
        for i in range(2,5):
            design[:,:,i] = gain*slope*jac[i-1]
        design[:,:,5] = voltage
        design[:,:,6:] = poly
        a = design*wt[:,:,None,:]
        mat = a@design.swapaxes(-1,-2)
        rhs = (a@error[...,None])[...,0]
        local = mat[:,:,5:,5:]
        ii = np.arange(5)
        local[:,:,ii,ii] += precision()
        rhs[:,:,5:] -= precision()*(bias-prior)
        cross = mat[:,:,:5,5:]
        solved = np.linalg.solve(local,np.concatenate([rhs[:,:,5:,None],cross.swapaxes(2,3)],axis=3))
        system = (mat[:,:,:5,:5]-cross@solved[:,:,:,1:]).sum(1)
        force = (rhs[:,:,:5]-(cross@solved[:,:,:,:1])[...,0]).sum(1)
        system[:,ii,ii] += .043**2/var
        force -= .043**2/var*par
        delta = np.linalg.solve(system,force[...,None])[...,0]
        cap = np.array([3,.62,.14,5,4])
        delta = np.clip(delta,-cap,cap)
        bounds = np.array([10,1,.23,10,6])
        update = np.clip(par+delta,-bounds,bounds)
        bias += solved[:,:,:,0]-(solved[:,:,:,1:]@(update-par)[:,None,:,None])[...,0]
        par = update
        # Bounded influence for the discrete branch comparison.
        score = (mask*np.log1p((error/.083)**2)).sum((1,2))*.083**2
        score += ((bias-prior)**2*precision()).sum((1,2)) + .043**2*(par**2/var).sum(1)
        best = np.arange(b)*2+score.reshape(-1,2).argmin(1)
    out = sample(ref,branch[best],par[best],np.arange(n),dense=True)
    return out[:,:12]
