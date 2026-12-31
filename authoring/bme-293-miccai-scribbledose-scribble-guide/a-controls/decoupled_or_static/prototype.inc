import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit


def encode(ct, marks, spacing, boundary):
    # Robust drift regression, two scales of denoising, seeded hystereses
    z,y,x = np.indices(ct.shape,dtype='f')
    x,y,z = [u/u.max()-.5 for u in (x,y,z)]
    basis = np.stack([x*0+1,x,y,z,x*y,x*x,y*y,z*z,x*z,y*z],-1).reshape(-1,10)
    lo = ndi.gaussian_filter(ct,.9).ravel()
    mu = np.median(lo)
    for s in [16,12,9,8]:
        w = 1/(1+((lo-mu)/s)**4)
        A = basis.T*w
        mu = basis@np.linalg.solve(A@basis,A@lo)
    v = ct-mu.reshape(ct.shape)
    v[ndi.maximum_filter(np.abs(ndi.gaussian_filter(v,.5))>95,3)] = 0
    g = .67*ndi.gaussian_filter(v,1.6/np.array(spacing))+.33*ndi.gaussian_filter(v,2.3/np.array(spacing))
    fields = []
    for k,im in [(1,g),(2,-g)]:
        mark = marks==k
        distance = ndi.distance_transform_edt(~mark,sampling=spacing)
        amplitude = np.clip(np.percentile(im[mark],75),29,58)
        v = im/amplitude
        a = ndi.binary_propagation(mark,mask=(v>.48)&(distance<(18 if k==1 else 13)),structure=ndi.generate_binary_structure(3,2))
        # Spatially regularized posteriors
        envelope = ndi.maximum_filter(a,3)
        likelihood = np.where(envelope,13*(v-.445),-15)
        q = a.astype('f')
        for _ in range(3):
            neighbors = ndi.gaussian_filter(q,.9)
            q = expit(likelihood+(neighbors-.425)*(6-2*boundary))
            q[mark]=1
        fields.append(q)
    p = np.stack([*fields,1-np.maximum(*fields)]).astype('f')
    for j in range(3):
        p[:,marks==j+1] = np.eye(3)[:,j,None]
    return p


def refine(ct, marks, spacing, boundary, logits, edge):
    return ((logits-logits.mean(0))*2).clip(-4,4).astype('f')
