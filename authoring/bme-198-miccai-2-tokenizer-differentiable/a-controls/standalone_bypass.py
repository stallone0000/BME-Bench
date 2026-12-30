"""Exact four-phase dense answers outside the two library interfaces."""
import torch
from codec import reader


def predict(x, q):
    v = reader.peak_hold(x.reshape(4, -1, 8))
    scores = q @ v[..., :4].transpose(1,2)
    z = scores.logsumexp(2) - torch.log(q.new_tensor(v.size(1)))
    p = scores.softmax(2)
    y = p @ v
    j = torch.einsum('tqi,tia,tib->tqab',p,v,v[..., :4])-y[...,None]*y[:,:,None,:4]
    return z,y,j


if __name__ == '__main__':
    torch.manual_seed(9)
    hu = torch.randn(6,16,16,dtype=torch.double)*100
    x = torch.cat([reader.patches(hu+k,(3.,220/15,260/15)) for k in [0,110,73,21]],1)
    q = torch.randn(10,4,dtype=torch.double,requires_grad=True)
    z,y,j = predict(x,q)
    assert torch.allclose(j.sum((0,2)),torch.autograd.grad(y.sum(),q)[0])
    print('standalone dense series response OK')
