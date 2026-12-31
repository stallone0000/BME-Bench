from phantom import *
import torch, sys, time
from EEG_forward_model import EEGforward
torch.set_num_threads(2)
scores = []
with torch.no_grad():
    for case in range(int(sys.argv[1])):
        start=time.monotonic()
        d,key=phantom(276303,case)
        model=EEGforward(d['fields'],d['xyz'],d['ijk'])
        out=model(torch.from_numpy(d['sensors']),d['noise']).numpy()
        print(case,score(out,d['xyz'],*key).round(6),round(time.monotonic()-start,2),flush=True)
        scores.append(score(out,d['xyz'],*key))
print(np.mean(scores,axis=0))
