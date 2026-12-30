import numpy as np
import torch
from torch.nn import functional as F


def audit(nets, data):
    model, decoder, critic = nets
    d, c, x, y = data
    reconstruction, head = [], []
    with torch.no_grad():
        for start in (0,8,16):
            errors = [decoder(model._embed(c,x[:,:step]))-x[:,step]
                      for step in range(start+1,min(start+9,24))]
            reconstruction.append(torch.stack(errors).mean(0)/3)
    # Attach independent offsets to the actual layer outputs at each row.
    for end in (12,24):
        latent = model._embed(c,x[:,:end]).detach()
        h = model.predictor[:-1](latent).detach()
        shifts = x.new_zeros((len(d),11),requires_grad=True)
        q = model.predictor[-1](h).ravel()+(shifts[:,:10]*h).sum(1)+shifts[:,10]
        bce = F.binary_cross_entropy_with_logits(q,y,reduction='sum')
        head.append(torch.autograd.grad(bce,shifts)[0])
    bias = x.new_zeros((len(d),12),requires_grad=True)
    def add_bias(module, inputs, out):
        return out+bias
    handle = critic.predictor[0].register_forward_hook(add_bias)
    sensor = x.clone().requires_grad_()
    q, h = model.forward_with_hidden(c,sensor,False)
    loss = F.cross_entropy(critic(h['embed'],q),d,reduction='sum')
    gs, gb = torch.autograd.grad(loss,(sensor,bias))
    handle.remove()
    return [a.numpy() for a in (torch.cat(reconstruction,1),torch.cat(head,1),
                                 -gs.view(len(d),3,8,6).sum(2).flatten(1),gb)]


def score(blocks, d, y, w):
    assert w.shape == d.shape and np.isfinite(w).all() and (w>=0).all()
    full = np.zeros_like(w,dtype=float)
    var = np.zeros(4)
    for j in np.unique(d):
        idx = d==j
        full[idx] = 1/idx.sum()
        for label,budget in [(0,3),(1,1)]:
            use = idx & (y==label)
            n = use.sum()
            p = n/idx.sum()
            assert abs(w[use].sum()-p)<=1e-8
            active = w[use][w[use]>0]
            assert len(active)==budget
            assert active.min()>=.055-1e-9 and active.max()<=.50+1e-9
            for a,B in enumerate(blocks):
                var[a] += p*p*(1/budget-1/n)*B[use].var(0,ddof=1).sum()
    return np.array([np.linalg.norm((w-full)@B) for B in blocks])/np.sqrt(var+1e-24)
