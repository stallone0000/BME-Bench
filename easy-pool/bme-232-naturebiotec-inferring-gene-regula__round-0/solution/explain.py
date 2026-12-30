from functools import lru_cache
import math

@lru_cache(None)
def transform(d):
    mask = ((np.arange(1<<d)[:,None] >> np.arange(d)) & 1)
    m = mask.sum(axis=1)[:,None]
    w = np.array([1/(d*math.comb(d-1,i)) for i in range(d)])
    return mask.astype(float), (mask*2-1)*w[m-mask]

def contributions(net,query):
    import torch
    mask,coef = transform(query.shape[1])
    x = torch.from_numpy(query[:,None,:]*mask)
    return net(x).squeeze(-1).numpy() @ coef
