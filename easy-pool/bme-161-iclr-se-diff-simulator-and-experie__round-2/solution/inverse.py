"""Causal information filter for paced recordings with a moving reference."""
import itertools
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import lfilter
from utils.plant import FS, M, render


def mix(perm, bias):
    arms = np.array([[0.,0.],[1.,0.],[0.,1.]])[list(perm)]
    transform = arms[1:]-arms[0]
    out = M.copy()
    out[:6,:2] = M[:6,:2] @ transform
    out[6:,:2] = -bias @ transform
    return out


def identify(data, prev):
    # Compare signed QRS changes after removing spikes, over trigger uncertainty.
    if prev is None:
        return [mix(range(3),data['bias'])]
    # The previous terminal axis can be far from today's first response.
    # Forecast each row under the new conditioning protocol before comparing
    # candidate wirings, including the expected phase and amplitude changes.
    mean,_,history = prior(data)
    states = course(mean,data['load'],history)[0][:10]
    u = data['u'][:,None]
    w = data['width']*states[:,90:95]
    c = data['center']+data['width']*(states[:,80:85]+u*states[:,85:90])
    d = (data['phase'][:,:-1,None]-c[:,None]+np.pi)%(2*np.pi)-np.pi
    peak = (states[:,:10]+u*states[:,40:50]).reshape(10,2,5)
    force = (-d*np.exp(-.5*(d/w[:,None])**2)*7.5/w[:,None]**2)
    src = lfilter([1/FS],[1,1/FS-1],np.pad(peak @ force.transpose(0,2,1),((0,0),(0,0),(1,0))))
    lp = lfilter([1-data['dial']],[1,-data['dial']],src)
    pred = np.diff(lfilter([1,-1],[1,-data['hp']],lp))[...,65:135]
    obs = np.nan_to_num(np.diff(data['y'][:,:6]))[...,55:145]
    obs = np.clip(obs,-.08,.08)
    windows = np.lib.stride_tricks.sliding_window_view(obs,70,axis=-1)
    scores = []
    for perm in itertools.permutations(range(3)):
        trial = mix(perm,data['bias'])
        signal = trial[:6,:2] @ pred
        # Minimize squared residual including energy on observed rows only.
        valid = np.isfinite(data['y'][:,:6,0])
        agree = (windows @ signal[:,:, :,None])[...,0].sum(1)
        cost = 2*agree.max(axis=1).sum() - (signal**2*valid[...,None]).sum()
        scores.append((cost,trial))
    scores.sort(key=lambda pair: -pair[0])
    best = scores[0][0]
    return [m for score,m in scores[:2] if score >= best-.38*abs(best)]


TRI = np.tril_indices(103)


def prior(data):
    # Store resting morphology and log response parameters jointly. Replay
    # only the short intervention history during nonlinear rate refinement.
    panel = np.column_stack((data['duration'],data['stress']))
    if data['previous'] is None:
        scale = np.r_[np.tile([.16,.17,1.,.7,.35],8), np.tile([.025,.026,.17,.095,.13],8),
                      np.full(10,.18),np.full(5,.085),np.full(4,.25),np.full(4,.39)]
        mean = np.r_[np.zeros(90),np.ones(5),np.zeros(8)]
        return mean,np.diag(scale**-2),panel
    buf = data['memory']
    mean = buf[:103]
    end = 103+len(TRI[0])
    cov = np.empty((103,103))
    cov[TRI] = buf[103:end]
    cov.T[TRI] = buf[103:end]
    load = .55*data['load']
    cov[:95,:95] += load @ load.T + np.diag(data['sd']**2)
    return mean,np.linalg.inv(cov),np.vstack((buf[end:].reshape(-1,5),panel))


def course(x,load,history):
    # Closed-form exponential convolution and d/d log(tau).
    tau = np.array([5.,3.,12.,7.])*np.exp(x[99:103])
    stop = np.cumsum(history[:,0])
    age = np.maximum(0, stop[-11:,None]-np.r_[0.,stop][None,:])
    scaled = age[:,:,None]/tau
    decay = np.exp(-scaled)
    stimulus = history[:,1:]*np.exp(x[95:99])
    h = (np.diff(decay,axis=1)*stimulus).sum(1)
    rate = (np.diff(decay*scaled,axis=1)*stimulus).sum(1)
    return x[:95] + h @ load.T, h, rate


def pads(matrix,row,lead,belt,x):
    # Gradient of normalized local spatial sensitivity.
    mixrows = matrix[lead]
    chest = lead>=6
    loc = lead[chest]-6 + x[111] + x[112]*belt[row[chest]]
    offset = np.arange(6)-loc[:,None]
    weight = np.exp(-.5*(offset/.47)**2)
    weight /= weight.sum(1,keepdims=True)
    mixrows[chest,2:] = weight
    slope = np.zeros_like(mixrows)
    slope[chest,2:] = weight*(offset-(weight*offset).sum(1,keepdims=True))/.47**2
    return mixrows,slope


def templates(data,states,jitter,pole):
    u = data['u'][:,None]
    v = data['width']
    w = v*states[:,None,90:95]
    mu = data['center']+v*(states[:,80:85]+u*states[:,85:90])+jitter[:,None]
    delta = (data['phase'][:,:-1,None]-mu[:,None]+np.pi)%(2*np.pi)-np.pi
    z = (delta/w)**2
    bell = 7.5*np.exp(-z/2)/w**2
    drive = -delta*bell
    g = np.concatenate([drive,(1-z)*bell,drive*(z-2)/w],axis=2)
    pulse = lfilter([1/FS],[1,1/FS-1],np.pad(g,((0,0),(1,0),(0,0))),axis=1)
    signal = lfilter([1-pole],[1,-pole],pulse,axis=1)
    pole_grad = lfilter([-1,1],[1,-pole],signal[:,:,:5],axis=1)/(1-pole)
    features = np.concatenate([signal,pole_grad],axis=-1)
    return lfilter([1,-1-data['rho'],data['rho']],[1,-data['hp']],features,axis=1)


def nuisance(y, rho):
    # AR innovations of constant, ramp and one switch per channel.
    t = np.arange(300)
    n = len(y)
    q = np.zeros((n,300,3))
    q[:,:,0] = 1-rho
    q[:,0,0] = np.sqrt(1-rho*rho)
    q[:,1:,1] = (1+(1-rho)*(t[1:]-1))/300
    return q


def fit(data):
    options = identify(data,data['previous'])
    return min((_track(data,m) for m in options), key=lambda pair: pair[0])[1]


def _track(data,matrix):
    v,u,rho = data['width'],data['u'],data['rho']
    row,lead = np.where(np.isfinite(data['y'][...,0]))
    mean,precision,history = prior(data)
    clock = np.linalg.qr(np.stack([np.ones(10),u],1),mode='complete')[0][:,2:]
    y = data['y'][row,lead].copy()
    dy = np.diff(y,prepend=y[:,:1])
    sigma = data['sigma'][row,lead,None]*np.sqrt(1-rho**2)
    y[:,1:] -= rho*y[:,:-1]
    y[:,0] *= np.sqrt(1-rho**2)
    nuisance_map = nuisance(y,rho)
    null = np.r_[mean,np.zeros(8),0.,.20,data['dial']]
    slide_sd = .23 if data['epoch'] else 1.e-6
    penalty = np.diag(np.r_[np.zeros(103),np.full(8,1/.05**2),slide_sd**-2,.08**-2,.08**-2])
    penalty[:103,:103] = precision
    x = null.copy()
    # Local linearization in 16 waveform directions per observed trace.
    K = np.zeros((len(row),16,len(x)))
    t = np.arange(300)
    robust = 1/(1+(dy/.112)**6)
    valid = np.ones_like(y,dtype=bool)
    for step in range(12 if data['epoch']==0 else 9):
        states,h,rate = course(x,data['load'],history)
        f = templates(data,states[:10],clock @ x[103:111],x[-1])
        mixrows,slope = pads(matrix,row,lead,data['belt'],x)
        K[:,:5,:40] = (mixrows[:,None,:,None]*np.eye(5)[None,:,None]).reshape(-1,5,40)
        K[:,:5,40:80] = K[:,:5,:40]*u[row,None,None]
        amplitudes = (states[row,:40]+u[row,None]*states[row,40:80]).reshape(-1,8,5)
        gains = (mixrows[:,None] @ amplitudes)[:,0]
        K[:,:5,111] = (slope[:,None] @ amplitudes)[:,0]
        K[:,:5,112] = K[:,:5,111]*data['belt'][row,None]
        # Only the pole response is channel-dependent.
        J = np.empty((len(row),300,16))
        J[:,:,:15] = f[row,:,:15]
        J[:,:,15] = (f[row,:,15:] @ gains[...,None])[...,0]
        K[:,5:10,80:85] = np.eye(5)*(gains*v)[:,:,None]
        K[:,5:10,85:90] = K[:,5:10,80:85]*u[row,None,None]
        K[:,10:15,90:95] = K[:,5:10,80:85]
        mode = K[:,:,:95] @ data['load']
        K[:,:,95:99] = mode*h[row,None,:]
        K[:,:,99:103] = mode*rate[row,None,:]
        K[:,5:10,103:111] = gains[:,:,None]*clock[row,None,:]
        K[:,15,-1] = 1
        res = y - (J[:,:,:5] @ gains[...,None])[...,0]
        if step in (2,4,6):
            # A step has a long innovation tail. Mask its short noisy onset
            # while retaining the persistent level as a nuisance direction.
            delta = res[:,1:]
            centered = delta-delta.mean(axis=1,keepdims=True)
            extreme = np.abs(centered) > np.maximum(.085,9*sigma)
            hit = extreme.any(1)
            onset = np.argmax(extreme,axis=1)+1
            rel = t-onset[:,None]
            nuisance_map[:,:,2] = hit[:,None]*((rel==0)+(1-rho)*(rel>0))
            valid = ~(hit[:,None] & (rel>=-3) & (rel<=14))
        W = robust*valid/sigma**2
        q = nuisance_map
        qt = q.transpose(0,2,1)*W[:,None]
        inv = np.linalg.inv(qt @ q+np.eye(3)*1e-8)
        qj = qt @ J
        coeff = inv @ (qt @ res[...,None])
        residual = res-(q @ coeff)[...,0]
        jt = J.transpose(0,2,1)*W[:,None]
        gram = jt @ J - qj.transpose(0,2,1) @ (inv @ qj)
        rhs = (jt @ residual[...,None]).reshape(-1)
        design = K.reshape(-1,len(x))
        normal = design.T @ (gram @ K).reshape(-1,len(x))+penalty
        normal = (normal+normal.T)*.5
        b = design.T @ rhs+penalty @ (null-x)
        if not data['epoch'] and step == 0:
            # Seed only the amplitudes before introducing geometric sensitivities.
            update = np.zeros_like(x)
            update[:80] = np.linalg.solve(normal[:80,:80],b[:80])
        else:
            damp = [250.,90.,25.,5.,1.][min(step,4)] if not data['epoch'] else 1.
            update = np.linalg.solve(normal+(damp-1)*penalty,b)
        update[80:95] = np.clip(update[80:95],-.16,.16)
        update[95:103] = np.clip(update[95:103],-.34,.34)
        x += update
        x[95:99] = np.clip(x[95:99],-.42,.42)
        x[99:103] = np.clip(x[99:103],-.65,.65)
        if not data['epoch']:
            x[80:90] = np.clip(x[80:90],-.28,.28)
            x[90:95] = np.clip(x[90:95],.89,1.11)
        x[111:113] = np.clip(x[111:113],[-.39,.09],[.39,.32])
        x[90:95] = np.clip(x[90:95],.69,1.36)
        x[-1] = np.clip(x[-1],max(.22,data['dial']-.115),min(.72,data['dial']+.115))
        deviation = np.abs(residual-(J @ (K @ update)[...,None])[...,0])/sigma
        if step<4:
            robust = 1/(1+(deviation/6)**2)
        else:
            cluster = maximum_filter1d(uniform_filter1d((deviation>3.8)*1.,7),7)>.4
            robust = (~cluster)/(1+(deviation/5)**6)
    end = course(x,data['load'],history)[0][-1]
    c,d,w = data['center']+v*end[80:85], v*end[85:90], v*end[90:95]
    a,b = end[:80].reshape(2,8,5)*7.5/w**2
    cov = np.linalg.inv(normal)[:103,:103]
    memory = np.r_[x[:103],cov[TRI],history.ravel()]
    score = np.minimum((residual/sigma)**2,25.).sum() + (x-null) @ penalty @ (x-null)
    return score,(c,d,w,a,b,memory)
