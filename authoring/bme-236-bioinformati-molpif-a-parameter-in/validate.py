from itertools import permutations
from fixtures import suite
from exact import posterior
import numpy as np
import torch
for c in suite(986,1):
    n=6
    c['simplex']=c['simplex'][:n]
    c['obs']=c['obs'][:n]
    m,b,*_=posterior(c)
    labels=np.array(list(permutations(range(n))))
    v=.009**float(c['time'])
    x=torch.tensor(c['xyz'][:,labels]*(1-v)/c['scale'])
    u=np.eye(13)[c['kinds'][labels]]
    ll=torch.distributions.Dirichlet(torch.tensor((1-v)*u+v/13)).log_prob(torch.tensor(c['simplex'])).sum(-1)
    ll=ll+torch.distributions.Normal(x,v**.5).log_prob(torch.tensor(c['obs'])).sum((-1,-2))+torch.tensor(np.log(c['prior']))[:,None]
    p=ll.flatten().softmax(0).reshape(ll.shape).numpy()
    mr=np.einsum('hs,sia->hia',p,np.eye(n)[labels])
    br=np.einsum('hs,sij->ij',p,c['graph'][labels[:,:,None],labels[:,None,:]])
    e=max(abs(m-mr).max(),abs(b-br).max())
    print('max abs',e)
    assert e<1e-10
