import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

def fit_peaks(vol, psf, noise):
    bg = gaussian_filter(vol,(0,0,5,5))
    data = vol-bg
    sm = gaussian_filter(data,(0,*(psf*.62)))
    peaks = np.argwhere((sm==maximum_filter(sm,(1,3,3,3)))&(sm>max(10,3*noise)))
    shifts = np.mgrid[-2:3,-2:3,-2:3].reshape(3,-1).T
    shape = np.array(vol.shape[1:])
    index = peaks[:,None,1:]+shifts
    valid = ((index>=0)&(index<shape)).all(2)
    obs = vol[peaks[:,0,None],*np.clip(index,0,shape-1).transpose(2,0,1)]
    par = np.zeros((len(peaks),5))
    par[:,3] = data[tuple(peaks.T)]
    par[:,4] = bg[tuple(peaks.T)]
    for _ in range(6):
        delta = shifts-par[:,None,:3]
        g = np.exp(-.5*((delta/psf)**2).sum(2))
        model = g*par[:,3,None]+par[:,4,None]
        deriv = np.concatenate([(g*par[:,3,None])[:,:,None]*delta/psf**2,g[:,:,None],np.ones((*g.shape,1))],2)
        weights = valid/(noise**2+np.maximum(model,4)+.05*(obs-model)**2)
        jt = (deriv*weights[:,:,None]).transpose(0,2,1)
        change = np.linalg.solve(jt@deriv+1e-6*np.eye(5),jt@(obs-model)[:,:,None])[:,:,0]
        par += change
        par[:,:3] = np.clip(par[:,:3],-.9,.9)
        par[:,3] = np.maximum(par[:,3],1)
    use = par[:,3]>24
    return peaks[use,0],peaks[use,1:]+par[use,:3],par[use,3]

def extract_spot_traces(stack,codes,n_active,psf,gains,mixing,read_noise,mask):
    z,_,h,w = stack.shape
    vol = np.einsum('ij,zrjhw->rizhw',np.linalg.inv(mixing),stack.reshape(z,7,3,h,w))
    bits,pos,amp = fit_peaks(vol.reshape(21,z,h,w)/gains[:,None,None,None],psf,read_noise)
    tree = cKDTree(pos/psf)
    proposals = {}
    for i,near in enumerate(tree.query_ball_tree(tree,.79)):
        if len(near)<3:
            continue
        bybit = {bits[j]:j for j in sorted(near,key=lambda j:abs(np.log(amp[j]/amp[i])),reverse=True)}
        for label in np.flatnonzero(codes[:,list(bybit)].sum(1)>=3):
            group = tuple(bybit[b] for b in np.flatnonzero(codes[label]) if b in bybit)
            if (label,group) in proposals:
                continue
            ix = list(group)
            spread = (pos[ix]/psf).var(0).sum()
            variation = np.log(amp[ix]).var()
            if variation<.13 and spread<.15:
                proposals[label,group] = len(ix)-3*variation-2*spread
    used,rows = set(),[]
    for label,group in sorted(proposals,key=proposals.get,reverse=True):
        if label>=n_active or used.intersection(group):
            continue
        ix = list(group)
        xyz = np.clip(np.average(pos[ix],axis=0,weights=amp[ix]),0,np.array(mask.shape)-1)
        if mask[tuple(np.floor(xyz+.5).astype(int))]>0:
            used.update(ix)
            rows.append(np.r_[xyz,codes[label]*np.exp(np.log(amp[ix]).mean())])
    return np.array(rows)
