import sys
import numpy as np
import torch
torch.set_num_threads(1)
torch.manual_seed(131)
sys.path.insert(0,'/workspace')
from models import Encoder
from patch_embed import windows

def check(value):
    if not isinstance(value,torch.Tensor) or value.dtype!=torch.float64 or value.device.type!='cpu':
        raise ValueError('tensor format')
    if not torch.isfinite(value).all():
        raise ValueError('nonfinite')
    return value.detach().clone()

def preserved(values,saved):
    if values.keys()!=saved.keys():
        raise ValueError('keys')
    for key,x in saved.items():
        y=values[key]
        if isinstance(x,torch.Tensor):
            torch.testing.assert_close(x,y,rtol=0,atol=0,equal_nan=True)
        elif type(x)!=type(y) or x!=y:
            raise ValueError('changed scalar')

with np.load(sys.argv[1],allow_pickle=False) as data:
    record={k:torch.from_numpy(v) if v.ndim else v.item() for k,v in data.items()}
saved={k:v.clone() if torch.is_tensor(v) else v for k,v in record.items()}
blocks,power=Encoder().eval().reconstruct(record)
preserved(record,saved)
outputs=[check(blocks),check(power)]
for width in (2,record['width']):
    outputs.append(check(windows(blocks,record['mean'],record['sd'],width)))
    preserved(dict(record,blocks=blocks),dict(saved,blocks=outputs[0]))
if torch.get_num_threads()!=1:
    raise ValueError('threads')
with open(sys.argv[2],'wb') as out:
    for value,shape in zip(outputs,[(len(saved['mean']),16,16),(len(saved['fine']),),
                                    (len(saved['mean'])-1,16,16),saved['fine'].shape]):
        if value.shape!=shape:
            raise ValueError('shape')
        value.numpy().tofile(out)
