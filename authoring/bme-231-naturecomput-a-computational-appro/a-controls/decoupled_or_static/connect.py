
from column import _condition, _tick


def replay(batch, theta):
    b,n,l = batch['probe'].shape
    w,inventory = _condition(batch,theta.reshape(-1,4).T,False)
    pools = tuple(v.reshape(b,n,1) for v in inventory)
    e,i,reset = batch['start'].transpose(2,0,1)
    state = (e[...,None],i[...,None],(.18*reset+.82*w.reshape(b,n))[...,None])
    state = tuple(np.broadcast_to(v,(b,n,2)) for v in state)
    pars = theta.transpose(2,0,1)[...,None]
    ext = np.stack([batch['sham'],batch['probe']],-1)
    use = batch['use'][...,None]
    refill = 1-np.exp(-2.5/batch['recovery'][...,None])
    result = np.empty((b,n,2,l,3))
    history = np.empty((l,b,n,2))
    sub = np.arange(b)[:,None,None]
    src = np.arange(n)
    for k in range(l):
        history[k] = state[0]*pools[0]
        past = history[np.maximum(0,k-batch['lag']),sub,src]
        u = ext[:,:,k]+np.einsum('bts,btsa->bta',batch['weight'],past)
        state,pools = _tick(state,pools,pars,u,use,refill)
        result[:,:,:,k] = np.stack(state,-1)
    return result
