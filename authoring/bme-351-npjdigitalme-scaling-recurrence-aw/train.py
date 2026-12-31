import numpy as np
import torch
from model import GPT, GPTConfig, visit_batch, UnifiedSeqEHRDataset
torch.set_num_threads(2)
torch.manual_seed(3124)
torch.use_deterministic_algorithms(True)
rng = np.random.default_rng(19017)
net = GPT(GPTConfig())
opt = torch.optim.AdamW(net.parameters(), lr=.006)
ds = UnifiedSeqEHRDataset()
n,v = 64,10
for step in range(1600):
    tier = rng.integers(3, size=n)
    gaps = rng.integers(15, 70, size=(n,v))
    gaps[:,-1] = rng.choice([40,730,1825], n)
    days = np.pad(gaps.cumsum(1), ((0,0),(1,0)))
    chronic = rng.exponential(900, size=(n,1,3)) < days[:,:,None]*(.45+.6*tier[:,None,None])
    risk = (.025 + .025*tier[:,None,None] + .36*chronic[:,:-1] + .08*np.roll(chronic[:,:-1],1,axis=2))
    acute = (rng.random(risk.shape) < risk*(.6+gaps[:,:,None]/1800))
    events = acute*(8+np.arange(3)*2+rng.integers(2,size=acute.shape))
    extra = np.pad(events[:,:-1], ((0,0),(1,0),(0,0)))
    inputs = visit_batch(tier, days[:,:-1], chronic[:,:-1], [1], extra)
    inputs[1][:,-1] = torch.from_numpy(days[:,-1])
    logits = net(*inputs).view(n,v,-1)
    targets = np.zeros((n,v,14))
    targets[np.arange(n)[:,None],np.arange(v),2+tier[:,None]] = 1
    targets[:,:,5:8] = chronic[:,1:]
    targets[:,:,8:] = (events[:,:,:,None]==np.arange(8,14)).any(2)
    w = np.array([ds._compute_temporal_weights(row) for row in targets])
    loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.Tensor(targets), reduction='none')*torch.Tensor(w)).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step%200==0: print(step, loss.item(), flush=True)
np.savetxt('/out/params.txt', torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy(),fmt='%.9g')
