import torch, numpy as np
from panel import network, ROOT
from panel.loss import ZINBLoss
from sklearn.cluster import KMeans
torch.set_num_threads(2)
torch.manual_seed(9236)
torch.use_deterministic_algorithms(True)
# Related lineages, shared family markers, partially lineage-dependent programs
rand = torch.randn
base = .55*rand(72)+.23*rand(6,72)
for i in range(6):
    base[i,6*i:6*i+6] += 1.65
    base[i,36+4*(i//2):40+4*(i//2)] += 1.1
v = .20*rand(3,72)+.15*rand(6,3,72)
for i in range(3):
    v[:,i,48+i*8:56+i*8] += .73
base = base.log_softmax(1)
v -= v.mean(2,keepdim=True)
np.savez(ROOT/'panel.npz', reference=base.exp().numpy(), programs=v.numpy())
model = network()
model.px_r.data.fill_(14.)
opt = torch.optim.AdamW(model.parameters(),lr=.003)
nll = ZINBLoss(reduction='per_cell', logits=True)
n = 16000
d = torch.arange(n)//80
l = torch.multinomial(rand(200,6)[d].softmax(1),1).flatten()
s = rand(n,3)*.78+rand(200,3)[d]*.45
p = (base[l]+(s[:,:,None]*v[l]).sum(1)+.08*rand(n,72)).softmax(1)
x = torch.poisson(p*(800+torch.rand(n,1)*3000))
norm = x/x.sum(1,keepdim=True)*10000
pb = norm.reshape(200,80,72).mean(1).log1p()
centers = torch.tensor(KMeans(8,n_init=5,random_state=42).fit(pb.numpy()).cluster_centers_)
dist = torch.cdist(pb,centers)
codes = (-dist/dist.std()).softmax(1)
ids = torch.arange(72).expand(64,-1)
for step in range(2400):
    if step in (1600,2150):
        opt.param_groups[0]['lr'] *= .35
    i = torch.randint(0,n,(64,))
    out = model({},norm[i].log1p(),None,gene_indices=ids,library_size=x[i].sum(1),tissue_code=codes[d[i]])
    a,b=model._last_prior_mu,model._last_prior_logvar
    u,w=out['vae_mu'],out['vae_logvar']
    kl=.5*(b-w+(w.exp()+(u-a).square())/b.exp()-1).sum((1,2)).mean()
    rec=nll(out['zinb_mu'],out['zinb_theta'],out['zinb_pi'],x[i])
    loss=rec+.004*min(1,step/500)*kl
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
    opt.step()
    if step%300==299:
        print(step,rec.item(),kl.item(),torch.corrcoef(torch.stack([p[i].flatten(),out['zinb_mu'].flatten()/x[i].sum(1).repeat_interleave(72)]))[0,1].item(),flush=True)
        np.savez(ROOT/'weights.npz',**{k:t.numpy() for k,t in model.state_dict().items()})
