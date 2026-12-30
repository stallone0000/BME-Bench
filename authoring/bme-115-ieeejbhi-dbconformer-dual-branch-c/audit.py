"""Check both frozen branches and the confident-margin invariant on clean signals."""
import torch
import numpy as np
from grade import align, root
from phantom import session, families
from blocks import Backbone

torch.set_num_threads(1)
torch.manual_seed(17)
net=Backbone().load_calibration(root/'calibration.bin')
clean, labels=[],[]
for j in range(len(families)):
    cov=np.zeros((20,20))
    for i,(_,x,_,label) in enumerate(session(j),1):
        clean.append(align(x,cov,i))
        labels.append(label)
with torch.inference_mode():
    x=torch.tensor(np.array(clean),dtype=torch.float32)
    t=net.temporal_transformer(net.embedding(x)+net.pos_embedding_temporal).mean(1)
    s=net.spatial_transformer(net.channel_embedding(x)+net.pos_embedding_spatial)
    a=net.spatial_attn_pool(s).softmax(1)
    h=(s*a).sum(1)
    def margin(t,h):
        o=net.classifier(torch.cat([t,h],dim=1))[1]
        return o[:,1]-o[:,0]
    m=margin(t,h)
    print('correct',int(((m>0)==torch.tensor(labels)).sum()),'confident',int((m.abs()>=3).sum()),'total',len(m))
    for op, ablation in [('no temporal',margin(t*0,h)),('no spatial',margin(t,h*0)),('uniform weights',margin(t,s.mean(1)))]:
        print(op, 'RMS margin change', (ablation-m).square().mean().sqrt().item())
