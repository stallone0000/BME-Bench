from pathlib import Path
a=Path(__file__).resolve().parent
d=a.parents[1]/'tasks'/a.name/'solution'
old=a.parents[1]/'easy-pool'/(a.name+'__round-1')/'solution'
s=(old/'inverse.py').read_text()
s=s.replace('def _tick(state, pools, pars, u, use, refill):\n    x,y = pools','''def _tick(state, pools, pars, u, use, refill, regions=None):
    x,y,c,b,t = pools
    effective = pars[0], pars[1]+1.15*(b+t), pars[2], pars[3]
    capture = c*(1-b-t)*(1-np.exp(-.009*state[1]))
    delta = capture-.016*b
    if regions is None:
        c = c-delta.mean(axis=1,keepdims=True)
    else:
        # Follow the unperturbed bath in the simultaneous sensitivity runs.
        c = c-np.repeat(delta.reshape(-1,c.size//regions,regions)[0].mean(1),regions)
    b,t = .991*b+delta,t+.009*b''').replace('np.exp(-2.5/12)*y+released','np.exp(-2.5/12)*y+released,c,b,t').replace('advance(state,pars','advance(state,effective')
s=s.replace('pools = (1.,0.)','n = d["use"].shape[1]\n    pools = (1.,0.,np.zeros(use.shape),0.,0.)').replace('        e,i,w = initial','''        x,y,c,b,t = pools
        pools = x,y,c+np.repeat(d['dose'][:,j],n),b,t
        e,i,w = initial''').replace('pars,u,use,refill)\n','pars,u,use,refill,n)\n')
s=s.replace('def _fit(d):','''from itertools import permutations
_PERM = np.array(list(permutations(range(4))))


def _register(atlas, observed):
    # Fit a common latent map to unordered four-site recordings. The bundle
    # means are invariant, so start with their ridge prediction.
    b,n,k = atlas.shape
    A = atlas.reshape(b,-1,4,k)
    Z = observed.reshape(b,-1,4,5)
    U = A.sum(2)
    eye = np.eye(k)
    coef = np.linalg.solve(U.transpose(0,2,1)@U+.45*eye,
                           U.transpose(0,2,1)@Z.sum(2))
    copies = A[:,:,_PERM]
    for _ in range(12):
        dist = ((Z[:,:,None,:,:]-copies@coef[:,None,None])**2).sum((-2,-1))
        choice = dist.argmin(2)
        F = copies[np.arange(b)[:,None],np.arange(n//4),choice].reshape(b,n,k)
        error = np.sum((F@coef-observed)**2,axis=-1)
        Ft = (F/(1+error[:,:,None])).transpose(0,2,1)
        coef = np.linalg.solve(Ft@F+.06*eye,Ft@observed)
    return _PERM[choice],F,coef


def _fit(d):''')
s=s.replace('    F = np.einsum(\'bnk,ij->bnikj\',d[\'basis\']*np.sqrt(1-q*q),np.eye(5)).reshape(b,5*n,-1)\n    Ft = F.swapaxes(1,2)','    atlas = d["basis"]*np.sqrt(1-q*q)')
s=s.replace('for it in range(16):','''for it in range(24):
        if it == 11:
            order,aligned,coef = _register(atlas,x[:,:10].reshape(b,n,5))
            F = np.einsum('bnk,ij->bnikj',aligned,np.eye(5)).reshape(b,5*n,-1)
            Ft = F.swapaxes(1,2)''')
s=s.replace('2.7,16.*.64**it','2.7,25.*.58**(it%11) if it<16 else 0.')
s=s.replace('strength = min(1.,.08*2**it)','''if it < 11:
            H += np.eye(dim)*(max(.001,.06*.35**it)*np.diagonal(H,axis1=1,axis2=2))[:,None,:]
            step = -np.linalg.solve(H,g[...,None])[...,0]
            x += step/np.maximum(1.,np.max(np.abs(step[:,:10]),1,keepdims=True)/1.25)
            continue
        strength = 1.''')
s=s.replace('    return (base+scale*np.tanh(.7*x[:,:10].reshape(-1,5)[:,:4])).reshape(b,n,4)','''    z = x[:,:10].reshape(b,-1,4,5)
    mapped = np.take_along_axis(z,order.argsort(axis=-1)[...,None],axis=2)
    return (base+scale*np.tanh(.7*mapped.reshape(-1,5)[:,:4])).reshape(b,n,4)''')
(d/'inverse.py').write_text(s)
s=(old/'connect.py').read_text().replace('w,(x,y) =','w,inventory =').replace('pools = (x.reshape(b,n,1),y.reshape(b,n,1))','pools = tuple(v.reshape(b,n,1) for v in inventory)')
(d/'connect.py').write_text(s)
