# Invert the calibrated spatiotemporal readout, including the two edge transients.
from scipy.linalg import solve_banded
n = len(tokens)
filt = np.full((3,n),.1)
filt[1] = .8
z = np.zeros_like(tokens)
for i in range(12):
    residual = tokens-graph.encode(z@lead.T)
    z += .88*solve_banded((1,1),filt,residual)
# Reconcile all harmonic phase estimates in the same local branch.
c = z.reshape(n,2,3,2)
h = np.arange(1,4)
ph = np.arctan2(c[...,1], c[...,0])
angle = ph[...,0]
for i in range(4):
    d = ph-angle[...,None]*h
    angle += (np.sin(d)*h).sum(axis=2)/14
scale = (np.cos(d)*np.linalg.norm(c,axis=-1)).mean(axis=2)
a = angle[:,:,None]*np.arange(1,5)
f = np.stack([np.cos(a),np.sin(a)],axis=-1).reshape(n,2,8)
return (atlas[:,0]+scale[:,:,None]*np.einsum('nsk,skj->nsj',f,atlas[:,1:])).reshape(n,6)
