import torch
import numpy as np
from decoder import Monitor
from phantom import geometry, brain

torch.manual_seed(1004)
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
rng = np.random.default_rng(64123)
data, labels = [], []
for j in range(104):
    L=geometry(rng,rng.uniform(.1,.3))
    R=0
    for i in range(8):
        label = int(rng.integers(2))
        x = L@brain(rng,label,rng.uniform(.8,1.14))
        R = (R*i+np.cov(x))/(i+1)
        d,q=np.linalg.eigh(R+np.eye(20))
        data.append((q*d**-.5)@q.T@x)
        labels.append(label)
X=torch.tensor(np.array(data),dtype=torch.float32).unsqueeze(1)
Y=torch.tensor(labels)
model=Monitor()
with torch.no_grad():
    model.pos_embedding_spatial.mul_(.08)
    model.pos_embedding_temporal.mul_(.08)
    model.embedding.stem.sconv.conv.weight.mul_(10)
    model.embedding.stem.tconv[0].conv.weight.mul_(8)
opt=torch.optim.AdamW(model.parameters(),lr=.002)
for epoch in range(8):
    model.train()
    for ids in torch.randperm(768).split(32):
        opt.zero_grad()
        z=model(X[ids])[1]
        loss=torch.nn.functional.cross_entropy(z,Y[ids])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        _,z=model(X[768:])
        print(epoch, (z.argmax(1)==Y[768:]).float().mean().item(), z.std().item(),flush=True)
    if epoch == 7:
        with open('/out/dual7.bin','wb') as fp:
            for v in model.state_dict().values():
                v.numpy().astype('<f4').tofile(fp)
