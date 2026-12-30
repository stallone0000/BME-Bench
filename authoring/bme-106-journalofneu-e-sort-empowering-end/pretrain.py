"""Offline source task. Different units, draws and recording from every target."""
import json, torch, numpy as np
from dataset import WindowDataset
from model import backbone, classifier
from phantom import sites, morphology, field, background
torch.manual_seed(619)
torch.set_num_threads(1)
rng=np.random.default_rng(41097)
model=torch.nn.Sequential(backbone(),classifier(1))
optimizer=torch.optim.Adam(model.parameters(),lr=.005)
loss_fn=torch.nn.BCELoss()
grid=sites(1)
for epoch in range(24):
    n=132000
    rec=background(rng,n,rng.uniform(16,26),rng.uniform(.15,.45),rng.uniform(.4,.72))
    spikes=rng.integers(60,n-60,550)
    for a in spikes:
        tmp=field(grid,rng.uniform(-.85,.85),rng.uniform(-.2,7.2),morphology(rng))
        rec[a-48:a+48]+=tmp*rng.uniform(56,168)/(-tmp.min())
    ds=WindowDataset(torch.tensor(rec,dtype=torch.float32),[spikes])
    loader=torch.utils.data.DataLoader(ds,batch_size=512,shuffle=True)
    for x,y in loader:
        optimizer.zero_grad()
        loss=loss_fn(model(x),y.float())
        loss.backward()
        optimizer.step()
    print(epoch,loss.item(),flush=True)
with open('source.json','w') as f:
    json.dump({k:v.tolist() for k,v in model.state_dict().items()},f,separators=(',',':'))
