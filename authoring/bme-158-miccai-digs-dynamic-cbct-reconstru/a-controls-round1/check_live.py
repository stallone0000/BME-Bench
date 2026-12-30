import torch
import numpy as np
from phantom_gen import generate_regime_data,REGIME_SPECS
from stream_eval import stream_scan
scores=[]
for spec in REGIME_SPECS:
    data=generate_regime_data(spec,torch.device("cuda"))
    mono,shift,err=stream_scan(data["scan_input"],data["gt"])
    print(spec.name, err, mono.min(),mono.max(),np.mean(np.abs(shift-data['gt']['shift'])),flush=True)
    scores.append(err)
print('mean',np.mean(scores),'max',max(scores))
