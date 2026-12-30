import sys
import numpy as np
sys.path.insert(0,'/workspace')
from train_utils.data_loader import FusionDataset
from train_utils.model_handler import FusionGenerator

stream=sys.stdin.buffer
for _ in range(61):
    record={key:np.load(stream,allow_pickle=False) for key in
            (tag+'_'+field for tag in ('e','r') for field in ('value','basis','sd','valid'))}
    event,rgb,offsets=FusionGenerator.condition(FusionDataset.demix(record))
    for x,n in zip((event,rgb,offsets),(960,960,5)):
        x=np.asarray(x)
        if x.shape!=(n,) or np.iscomplexobj(x):
            raise ValueError("Expected real vector")
        sys.stdout.buffer.write(x.astype('<f8').tobytes())
    sys.stdout.buffer.flush()
