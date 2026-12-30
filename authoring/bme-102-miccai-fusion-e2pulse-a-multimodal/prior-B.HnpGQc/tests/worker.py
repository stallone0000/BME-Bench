import sys,os
import numpy as np
sys.path.insert(0,'/workspace')
from train_utils.data_loader import FusionDataset
from train_utils.model_handler import FusionGenerator

with np.load(sys.stdin.buffer,allow_pickle=False) as data:
    for index in range(61):
        record={k:data[k][index].copy() for k in data.files}
        output=FusionGenerator.condition(FusionDataset.demix(record))
        event,rgb,offsets=output
        for a,n in zip((event,rgb,offsets),(960,960,5)):
            if np.iscomplexobj(a):
                raise ValueError('complex')
            v=np.asarray(a,dtype='<f8')
            if v.shape!=(n,) or not np.isfinite(v).all() or (n==5 and max(abs(v))>5):
                raise ValueError('invalid vector')
            sys.stdout.buffer.write(v.tobytes())
        sys.stdout.buffer.flush()
