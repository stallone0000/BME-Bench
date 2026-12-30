"""Direct full-resolution answers, no compression or library integration."""
import torch


def predict(x, q):
    v=x.reshape(-1,8)
    scores=q @ v[:,:4].T
    z = torch.logsumexp(scores,1)-torch.log(q.new_tensor(len(v)))
    p = scores.softmax(1)
    y = p @ v
    j = torch.einsum('qi,ia,ib->qab',p,v,v[:,:4])-y[:,:,None]*y[:,None,:4]
    return z,y,j


if __name__ == '__main__':
    torch.manual_seed(9)
    x = torch.rand(1, 12, 64, 8, dtype=torch.double)
    q = torch.randn(10,4,dtype=torch.double,requires_grad=True)
    z,y,j = predict(x,q)
    assert torch.allclose(j.sum((0,1)),torch.autograd.grad(y.sum(),q)[0].sum(0))
    print('standalone dense response OK')
