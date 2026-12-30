"""Offline sanity check on the trained model's coupling."""
import numpy as np
import torch
from panel import frozen,encode_panel,readout
from phantom import sample
torch.set_num_threads(2)
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
net=frozen()
x,(y,l)=sample([12784,0,0],0)
z=encode_panel(net,y)
r,q=readout(net,z)
print("cells, tokens, width",tuple(z.shape))
print("mean L2 separation of calibrated lineage centers",torch.pdist(torch.stack([r[l==k].mean(0) for k in range(6)])).mean().item())
print("clean reconstruction correlation",np.corrcoef(y.ravel(),q.numpy().ravel())[0,1])
print("min decoder fraction",q.min().item(),"max mass error",(q.sum(1)-1).abs().max().item())
rm,qm=readout(net,r[:,None,:].expand_as(z))
print("replace memory by broadcast mean, max pool change",(rm-r).abs().max().item(),"mean L1 decoder change",(qm-q).abs().sum(1).mean().item())
net.decoder_query_mode="off"
print("disable query gate, mean L1 decoder change",(readout(net,z)[1]-q).abs().sum(1).mean().item())
net.expr_mod.weight.data.zero_()
zz=encode_panel(net,y)
print("disable input dependence, RMS token change",(zz-z).square().mean().sqrt().item())
