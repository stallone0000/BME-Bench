import numpy as np
import torch
from threadpoolctl import threadpool_limits
torch.set_num_threads(1)
_blas = threadpool_limits(limits=1,user_api="blas")
from data_provider.uea import normalize_batch_ts
from layers.ERP_Feature import erp_agnostic_feature_extractor

def metrics(y, p, clean, truth):
    if y.shape != clean.shape or p.shape != truth.shape:
        raise ValueError("shape")
    if not (np.isfinite(y).all() and np.isfinite(p).all() and p.min()>=0 and p.max()<=1):
        raise ValueError("nonphysical data")
    if abs(y).max()>35 or abs(y[:,:,:40]).max()>1e-7 or abs(y.mean(-1)).max()>1e-7:
        raise ValueError("physical bounds")
    z = normalize_batch_ts(np.concatenate([y,clean]).reshape(-1,200,8))
    a,b = erp_agnostic_feature_extractor(torch.from_numpy(z),200.).numpy().reshape(2,-1,91,8)
    def error(i):
        return abs(a[:,i]-b[:,i]).mean((0,2))/(abs(b[:,i]).mean((0,2))+1e-6)
    # Preserve the evoked condition contrast at both serial positions.
    def contrast(z):
        return np.stack([z[truth[:,i]==1,i].mean(0)-z[truth[:,i]==0,i].mean(0) for i in (0,1)])
    target = contrast(clean)
    return np.array([np.linalg.norm(y-clean)/np.linalg.norm(clean),
                     error(slice(0,75)).mean(),
                     abs(a[:,[76,78]]-b[:,[76,78]]).mean()*995,
                     error(slice(79,91)).mean(), np.sqrt(np.mean((p-truth)**2)),
                     np.linalg.norm(contrast(y)-target)/np.linalg.norm(target)])
