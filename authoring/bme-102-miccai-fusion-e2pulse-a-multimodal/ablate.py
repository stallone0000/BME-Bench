import numpy as np
from train_utils.model_handler import FusionGenerator
from train_utils.data_loader import FusionDataset
from decode import load,decode
from acquire import acquire as generate
from copy import deepcopy
net = load()
null = deepcopy(net)
null.attention.gamma.data.zero_()
results = []
for i in range(12):
    for j in range(5):
        obs,y,d = generate(i,j)
        e,r,v = FusionGenerator.condition(FusionDataset.demix(obs))
        p = decode(net,e,r)
        q = decode(net,e,np.zeros_like(r))
        z = decode(net,np.zeros_like(e),r)
        w = decode(null,e,r)
        results.append([np.sqrt(np.mean((a-y)**2)) for a in [p,q,z,w]]+
                       [np.sqrt(np.mean((w-p)**2))])
print('parameters',sum(x.numel() for x in net.parameters()))
print('attention gamma',net.attention.gamma.item())
print('waveform RMS (full, event only, color only, attention zero), RMS impact', np.mean(results,0))
