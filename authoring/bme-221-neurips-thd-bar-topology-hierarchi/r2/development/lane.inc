
def subset(f,mask):
    return dict(f, names=[n for n,use in zip(f['names'],mask) if use],
                eeg=f['eeg'][mask], sigma=f['sigma'][mask], field=f['field'][:,mask])


def predict_clean(model, frame, forecast, rows, fixed):
    """Predict unlocked channels from the synchronous part of this packet."""
    u,r,mass = infer(model,subset(frame,fixed),forecast,rows[fixed],False)
    k = len(r)
    mass = np.moveaxis(mass[rows[~fixed]],-1,2).reshape(-1,k,625)
    feat = model.features[r].transpose(0,2,1)
    stat = (mass.transpose(1,0,2) @ feat).transpose(1,0,2)
    field = frame['field'][u][:,~fixed].transpose(1,0,2)
    mu = stat[:,:,:6]
    half = mu + .5*mass.sum(-1,keepdims=True)*field
    cross = field.transpose(0,2,1) @ half
    mean = (2*half-mu).sum(1)
    raw = np.zeros((len(mu),6,6))
    raw[:,I,J] = raw[:,J,I] = stat[:,:,6:].sum(1)
    var = raw+cross+cross.transpose(0,2,1)-mean[:,:,None]*mean[:,None,:]
    var[:,range(6),range(6)] += frame['sigma'][~fixed]**2 + .12
    return mean,var


def synchronize(model, frame, forecast, rows):
    # Carry lane uncertainty through gaps. The three scales and seven
    # shifts are joint hypotheses, shared across anatomical regions.
    prior = .56*model.lanes + .44/21
    model.lanes = prior
    unlocked = rows%5 != 0
    if not unlocked.any():
        return frame
    ix = rows[unlocked]
    lane = (ix//5 + 2*(ix%5))%9
    group = np.eye(9)[lane].T
    mean,var = predict_clean(model,frame,forecast,rows,~unlocked)
    sub = subset(frame,unlocked)
    bank = frame['bank']
    aux = frame['aux']
    mix = aux @ bank.T/100
    outside = aux-mix@bank
    y = sub['eeg']
    x = y @ bank.T/100
    for width in (16.,7.,4.,4.):
        resid = y-x@bank
        x += np.clip(resid,-width,width) @ bank.T/100

    shifts = np.arange(-3,4)
    scales = np.array([.72,1.,1.39])
    age = model.age[ix]
    keep = .91**age
    g = model.gain[ix]
    V = model.var[ix] + (.05**2*age[:,None,None])*np.eye(3)
    if np.linalg.norm(outside) > 7:
        # Broadband OOB correlations resolve the circular read pointer.
        residual = np.clip(y-x@bank,-16.,16.)
        taps = np.stack([np.roll(outside,j,axis=1) for j in shifts])
        corr = residual @ taps.reshape(-1,200).T
        lag = np.argmax(group @ (corr.reshape(len(ix),7,3)**2).sum(-1),1)
        sub['eeg'] = unroll(y,shifts[lag[lane]])
        z,H,noise = demix(sub)
        inv = np.linalg.pinv(H[6:])
        raw_gain = z[:,6:] @ inv.T
        clean = z[:,:6]-raw_gain@mix
        var += mix.T @ (inv@noise[:,6:,6:]@inv.T) @ mix
        data = np.column_stack((clean,raw_gain))[:,None,:]
        center = np.column_stack((mean,g))
        cov = np.zeros((len(ix),9,9))
        cov[:,:6,:6] = var
        cov[:,6:,6:] = V+.001*np.eye(3)
        reset = cov.copy()
        reset[:,6:,6:] = np.eye(3)
        fresh = np.column_stack((mean,np.zeros_like(g)))
    else:
        # Narrowband observations rotate in pairs. Marginalize uncertain
        # contact and the synchronous sub-tree before pooling lane evidence.
        rot = np.stack([bank @ np.roll(bank,j,axis=1).T/100 for j in shifts])
        data = (x @ rot).transpose(1,0,2)
        center = mean + g @ mix
        fresh = mean
        cov = var + mix.T @ V @ mix
        reset = var + mix.T @ mix

    obs = (data[:,:,None,:] / scales[None,None,:,None]).reshape(len(ix),-1,data.shape[-1])
    def density(m,v):
        diff = obs - m[:,None,:]
        return -.5*((diff @ np.linalg.inv(v)*diff).sum(-1)+np.linalg.slogdet(v)[1][:,None])
    ll = np.logaddexp(density(center,cov)+np.log(keep[:,None]),
                      density(fresh,reset)+np.log1p(-keep[:,None]))
    ll -= data.shape[-1]*np.log(np.tile(scales,data.shape[1]))
    if data.shape[1] == 1:
        score = np.full((9,7,3),-np.inf)
        score[np.arange(9),lag] = group@ll
        score = score.reshape(9,21)
    else:
        score = group@ll
    score = .85*score+np.log(prior)
    _,prob = combine(score)
    present = group.sum(1)>0
    model.lanes[present] = prob[present]
    state = np.argmax(prob,axis=1)[lane]
    scale = scales[state%3]
    aligned = frame['eeg'].copy()
    aligned[unlocked] = unroll(y, shifts[state//3])/scale[:,None]
    sd = frame['sigma'].copy()
    sd[unlocked] = np.sqrt(sd[unlocked]**2 + 4*(1-prob.max(1)[lane,None]))
    gain = np.ones(len(rows))
    gain[unlocked] = scale
    return dict(frame,eeg=aligned,sigma=sd,read_gain=gain)


def unroll(y,shift):
    return np.take_along_axis(y,(np.arange(200)+shift[:,None])%200,axis=1)


def estimate(model,frame):
    if not hasattr(model,'state'):
        prepare(model,frame)
        model.lanes = np.full((9,21),1/21.)
    forecast = advance(model.state,frame)
    model.age += 1
    rows = np.array([standard_1020.index(ch) for ch in frame['names']],dtype=int)
    aligned = synchronize(model,frame,forecast,rows)
    return infer(model,aligned,forecast,rows,True)
