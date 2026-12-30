import numpy as np
from scipy.ndimage import gaussian_filter

def decode(scan):
    raw = scan["raw"]
    fields = np.zeros_like(scan["nav"])
    norm = np.zeros(fields.shape[2])
    for k,slab in enumerate(raw):
        start = k*slab.shape[2]//2
        section = fields[:,:,start:start+slab.shape[2]]
        section += slab[:,:,:section.shape[2]]
        norm[start:start+slab.shape[2]] += 1
    z = scan["query"] @ np.linalg.pinv(scan["code"])
    return gaussian_filter(np.einsum("qt,tcdhw->qcdhw",z,fields/norm[:,None,None]),(0,0,1,1,1)).astype('f')
