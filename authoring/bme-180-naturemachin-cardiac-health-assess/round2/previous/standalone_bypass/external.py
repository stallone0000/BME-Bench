from functools import lru_cache
from .backbone import load_receiver
from .estimator import decode
import torch

@lru_cache(maxsize=1)
def parameters():
    return load_receiver()[1]

def predict(instance, tokens, ids, lost, ref):
    weights = parameters()
    result = torch.einsum('bcnf,cfd->bcnd',tokens,weights['weight'][ids])
    result += weights['bias'][ids][None,:,None,:]
    x = result.flatten(2).numpy()
    return torch.from_numpy(decode(instance,x,ids.numpy(),lost.numpy(),ref.numpy()))
