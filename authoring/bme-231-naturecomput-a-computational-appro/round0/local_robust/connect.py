

def _run(batch, theta):
    w = batch['weight']
    b, n, length = batch['probe'].shape
    hist = np.empty((b,n,length+1,3))
    hist[:,:,0] = batch['start']
    ib = np.arange(b)[:,None,None]
    src = np.arange(n)
    for k in range(length):
        delayed = hist[ib,src,np.maximum(0,k-batch['lag']),0]
        ext = batch['probe'][:,:,k]+project(delayed,w)
        new = advance(hist[:,:,k].transpose(2,0,1),theta.transpose(2,0,1),ext)
        hist[:,:,k+1] = np.stack(new,-1)
    return hist[:,:,1:]


def replay(batch, theta):
    return np.stack([_run(dict(batch, probe=batch[name]), theta)
                     for name in ('sham','probe')], axis=2)
