import numpy as np


def errors(data, h, b, ht, bt, decode):
    def relative(x, ref):
        return np.linalg.norm(x-ref)/np.linalg.norm(ref)
    # Decode in a single call so both sets see exactly the same weights.
    x, y = decode(data, np.concatenate([b,bt]))
    v, vt = np.split(x,2)
    y -= y.mean(axis=-1,keepdims=True)
    ctx, truth = np.split(y,2)
    corr = (ctx*truth).sum(-1)/np.maximum(1e-12,np.linalg.norm(ctx,axis=-1)*np.linalg.norm(truth,axis=-1))
    tail = np.sort(np.sqrt(np.mean((b-bt)**2, axis=1)))[-4:].mean()
    return np.array([relative(h,ht),relative(b,bt),relative(v,vt),
                     np.sqrt(max(0.,2-2*corr.mean())),tail])
