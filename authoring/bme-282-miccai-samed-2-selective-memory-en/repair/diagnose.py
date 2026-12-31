import numpy as np
import torch
from stream import track
from legacy import study
from phantom import generate_study
torch.set_num_threads(1)
for i in (1,9,3,11,2,0,7):
    for j in (0,1):
        frames, gt = study(372401,i,j)
        seq = ((float(x[0]), x[1:-96].reshape(48,48), x[-96:].reshape(2,48)) for x in frames)
        for name in ['A','B']:
            if name=='B':
                st=generate_study(i,j)
                seq=zip(map(float,st['phases']), st['images'], st['hints'])
                gt=st['gt']
            e = np.stack(list(track(seq)))-gt
            bias=e[1:].mean(-1)
            print(name,i,j,'mean err',bias.mean(0).round(3),'mean abs',abs(bias).mean(0).round(3),'t',bias[::6].T.round(2).tolist(),flush=True)
